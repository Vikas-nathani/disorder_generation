"""
12_validate_snomed_codes.py — LLM verification for not_in_snomed unique terms.

For each unique (term, snomed):
  Step 1: GET http://94.136.190.149:8090/disorder/snomed/{snomed}
          → get disorder_name + disease_synonyms from custom KB
  Step 2: If 404 → fallback GET Snowstorm /browser/MAIN/concepts/{snomed}
          → get PT as reference name
  Step 3: If both fail → snomed_fabricated (skip LLM)
  Step 4: Send term + reference to DeepSeek V4 Flash via DeepInfra
          → YES: snomed_code_valid   (our term is valid variant)
          → NO:  snomed_code_wrong   (wrong concept)

Flags written: snomed_code_valid | snomed_code_wrong | snomed_fabricated | snomed_deprecated

Usage:
    python 12_validate_snomed_codes.py
    python 12_validate_snomed_codes.py --dry-run
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import aiohttp
import asyncpg
from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env", override=True)

KB_API      = "http://94.136.190.149:8090"
SNOWSTORM   = "http://94.136.190.149:8086"
BRANCH      = "MAIN"
MODEL       = "deepseek-ai/DeepSeek-V3-0324"
DEEPINFRA_BASE = "https://api.deepinfra.com/v1/openai"
CONCURRENCY = 10
LOG_DIR     = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST       = timezone(timedelta(hours=5, minutes=30))
TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
LOG_FILE  = LOG_DIR / f"validate_snomed_codes_{TIMESTAMP}.log"


# ── Logging ───────────────────────────────────────────────────────────────────
class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        import datetime as dt
        ct = dt.datetime.fromtimestamp(record.created, tz=IST)
        return ct.strftime("%Y-%m-%d %H:%M:%S IST")

def _configure_logging():
    fmt  = "%(asctime)s [%(levelname)s] %(message)s"
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(ISTFormatter(fmt))
    root.addHandler(sh)
    fh = logging.FileHandler(LOG_FILE)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(ISTFormatter(fmt))
    root.addHandler(fh)

_configure_logging()
logger = logging.getLogger(__name__)


def _get_db_url() -> str:
    url = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
    if "://" in url:
        scheme, rest = url.split("://", 1)
        url = f"{scheme.split('+')[0]}://{rest}"
    return url


# ── Reference lookup ──────────────────────────────────────────────────────────
async def fetch_kb(session: aiohttp.ClientSession, snomed: str) -> dict | None:
    """Try port 8090 custom KB first."""
    try:
        async with session.get(
            f"{KB_API}/disorder/snomed/{snomed}",
            timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            if resp.status != 200:
                return None
            data = await resp.json(content_type=None)
            result = data.get("result", [])
            if isinstance(result, list) and result:
                r = result[0]
                return {
                    "source"        : "kb_api",
                    "canonical_name": r.get("disorder_name", ""),
                    "synonyms"      : r.get("disease_synonyms", []),
                }
    except Exception as exc:
        logger.debug("KB fetch error %s: %s", snomed, exc)
    return None


async def fetch_snowstorm(session: aiohttp.ClientSession, snomed: str) -> dict | None:
    """Fallback to Snowstorm."""
    try:
        async with session.get(
            f"{SNOWSTORM}/browser/{BRANCH}/concepts/{snomed}",
            timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            if resp.status != 200:
                return None
            data = await resp.json(content_type=None)
            if "error" in data:
                return None
            active   = data.get("active", False)
            pt       = data.get("pt", {}).get("term", "")
            synonyms = [
                d["term"] for d in data.get("descriptions", [])
                if d.get("active") and d.get("type") == "SYNONYM"
            ]
            return {
                "source"        : "snowstorm",
                "canonical_name": pt,
                "synonyms"      : synonyms[:5],
                "active"        : active,
            }
    except Exception as exc:
        logger.debug("Snowstorm fetch error %s: %s", snomed, exc)
    return None


async def get_reference(session: aiohttp.ClientSession, snomed: str) -> dict | None:
    """KB API first, Snowstorm fallback. Returns None if both fail."""
    ref = await fetch_kb(session, snomed)
    if ref:
        return ref
    ref = await fetch_snowstorm(session, snomed)
    if ref:
        if not ref.get("active", True):
            ref["deprecated"] = True
        return ref
    return None


# ── LLM verification via DeepSeek ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are a clinical terminology expert. Verify whether a drug disorder term in a medical database is a clinically valid representation of a disorder identified by its SNOMED code.

A term is VALID (YES) if it refers to the same disease/condition as the canonical name — even if it is a subtype, more specific phrasing, abbreviation, alternate clinical name, or eponym.
A term is INVALID (NO) if it refers to a clearly different disease, wrong organ system, or is a symptom/procedure rather than a disorder.

Respond ONLY with valid JSON:
{"verdict": "YES", "reason": "brief explanation", "canonical_name": "correct canonical name from the reference"}"""


def call_deepseek(client: OpenAI, term: str, snomed: str, ref: dict) -> dict:
    """Call DeepSeek V4 Flash and return parsed verdict dict."""
    synonyms_str = ", ".join(ref.get("synonyms", [])[:5]) if ref.get("synonyms") else "none"
    user_msg = (
        f"Drug disorder term in our system: \"{term}\"\n"
        f"SNOMED code: {snomed}\n"
        f"Reference canonical name: \"{ref['canonical_name']}\"\n"
        f"Reference synonyms: {synonyms_str}\n\n"
        f"Is our term a clinically valid representation of this disorder?"
    )
    attempt = 0
    while attempt < 4:
        attempt += 1
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_msg},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=200,
            )
            raw    = (response.choices[0].message.content or "").strip()
            parsed = json.loads(raw)
            verdict = parsed.get("verdict", "").upper()
            if verdict not in ("YES", "NO"):
                verdict = "NO"
            return {
                "verdict"       : verdict,
                "reason"        : parsed.get("reason", ""),
                "canonical_name": parsed.get("canonical_name", ref["canonical_name"]),
            }
        except (json.JSONDecodeError, AttributeError, TypeError, KeyError):
            return {"verdict": "NO", "reason": "parse error", "canonical_name": ref["canonical_name"]}
        except Exception as exc:
            wait = min(5 * 2 ** (attempt - 1), 60)
            logger.debug("DeepSeek attempt %d failed: %s — retry in %ds", attempt, exc, wait)
            time.sleep(wait)
    return {"verdict": "NO", "reason": "all retries failed", "canonical_name": ref["canonical_name"]}


# ── Main ──────────────────────────────────────────────────────────────────────
async def run(dry_run: bool):
    db_url = _get_db_url()
    pool   = await asyncpg.create_pool(db_url, min_size=5, max_size=15)

    async with pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT DISTINCT term, snomed
            FROM drugdb.drug_disorders
            WHERE api_flag = 'not_in_snomed'
              AND snomed IS NOT NULL AND snomed != ''
            ORDER BY term
        """)

    pairs = [(r["term"], r["snomed"]) for r in rows]
    logger.info("Unique (term, snomed) to verify : %d", len(pairs))

    if dry_run or not pairs:
        await pool.close()
        return

    api_key = os.environ.get("DEEPINFRA_API_KEY", "")
    if not api_key:
        logger.error("DEEPINFRA_API_KEY not set")
        sys.exit(1)

    client  = OpenAI(api_key=api_key, base_url=DEEPINFRA_BASE)
    sem     = asyncio.Semaphore(CONCURRENCY)
    lock    = asyncio.Lock()
    done    = 0
    counts  = {
        "snomed_code_valid" : 0,
        "snomed_code_wrong" : 0,
        "snomed_fabricated" : 0,
        "snomed_deprecated" : 0,
    }
    t_start = time.monotonic()

    async def process(session: aiohttp.ClientSession, term: str, snomed: str):
        nonlocal done
        async with sem:
            ref = await get_reference(session, snomed)

            if ref is None:
                flag = "snomed_fabricated"
                logger.debug("FABRICATED  snomed=%s  term='%s'", snomed, term[:40])

            elif ref.get("deprecated"):
                flag = "snomed_deprecated"
                logger.debug("DEPRECATED  snomed=%s  term='%s'", snomed, term[:40])

            else:
                loop    = asyncio.get_event_loop()
                verdict = await loop.run_in_executor(
                    None, call_deepseek, client, term, snomed, ref
                )
                flag = "snomed_code_valid" if verdict["verdict"] == "YES" else "snomed_code_wrong"
                logger.debug(
                    "LLM %s  snomed=%s  src=%s  term='%s'  canonical='%s'",
                    verdict["verdict"], snomed, ref.get("source","?"),
                    term[:35], verdict["canonical_name"][:35],
                )

            async with pool.acquire() as conn:
                await conn.execute("""
                    UPDATE drugdb.drug_disorders
                    SET api_flag = $1
                    WHERE api_flag = 'not_in_snomed'
                      AND term   = $2
                      AND snomed = $3
                """, flag, term, snomed)

            async with lock:
                done += 1
                counts[flag] = counts.get(flag, 0) + 1
                _done = done

            if _done % 25 == 0 or _done == len(pairs):
                elapsed = time.monotonic() - t_start
                rate    = _done / elapsed if elapsed > 0 else 0
                eta     = (len(pairs) - _done) / rate if rate > 0 else 0
                logger.info(
                    "Progress %d/%d | valid=%d  wrong=%d  fabricated=%d  deprecated=%d | ETA %.0fs",
                    _done, len(pairs),
                    counts["snomed_code_valid"], counts["snomed_code_wrong"],
                    counts["snomed_fabricated"], counts["snomed_deprecated"],
                    eta,
                )

    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 5)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [asyncio.create_task(process(session, t, s)) for t, s in pairs]
        await asyncio.gather(*tasks)

    await pool.close()
    elapsed = time.monotonic() - t_start
    total   = len(pairs)

    logger.info("=" * 65)
    logger.info("SNOMED CODE VALIDATION COMPLETE")
    logger.info("  Model               : %s", MODEL)
    logger.info("  Total pairs verified: %d", total)
    logger.info("  snomed_code_valid   : %d  (%.1f%%)  code correct, term is valid variant", counts["snomed_code_valid"],  counts["snomed_code_valid"] /total*100)
    logger.info("  snomed_code_wrong   : %d  (%.1f%%)  code exists but wrong concept",       counts["snomed_code_wrong"],  counts["snomed_code_wrong"] /total*100)
    logger.info("  snomed_fabricated   : %d  (%.1f%%)  code not in any KB",                  counts["snomed_fabricated"],  counts["snomed_fabricated"]/total*100)
    logger.info("  snomed_deprecated   : %d  (%.1f%%)  code inactive in Snowstorm",          counts["snomed_deprecated"],  counts["snomed_deprecated"]/total*100)
    logger.info("  Time                : %.1fs", elapsed)
    logger.info("  Log                 : %s", LOG_FILE)
    logger.info("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="LLM verification for not_in_snomed rows via DeepSeek")
    parser.add_argument("--dry-run", action="store_true", help="Count only, no API calls")
    args = parser.parse_args()
    asyncio.run(run(args.dry_run))


if __name__ == "__main__":
    main()
