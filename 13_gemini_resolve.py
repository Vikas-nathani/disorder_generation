"""
13_gemini_resolve.py — Final resolution pass using Gemini 2.5 Flash.

Targets 401 unique terms from:
  snomed_fabricated, snomed_code_wrong, not_in_snomed, snomed_deprecated

For each unique term:
  Step A: Ask Gemini 2.5 Flash — is this a real clinical disorder? what is the canonical name?
  Step B: If YES → search Snowstorm for canonical name → get verified SNOMED code
  Step C: Update all DB rows sharing that term

Flags written:
  gemini_resolved       — Gemini confirmed disorder + Snowstorm found verified SNOMED
  gemini_unresolvable   — Gemini confirmed disorder but Snowstorm couldn't find it
  not_a_disorder        — Gemini says this is NOT a clinical disorder/condition

Usage:
    python 13_gemini_resolve.py
    python 13_gemini_resolve.py --dry-run
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

import aiohttp
import asyncpg
from dotenv import load_dotenv
from google import genai as google_genai
from google.genai import types as genai_types

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env", override=True)

# ── Config ─────────────────────────────────────────────────────────────────────
SNOWSTORM     = "http://94.136.190.149:8086"
BRANCH        = "MAIN"
GEMINI_MODEL  = "gemini-2.5-flash"
CONCURRENCY   = 15
LOG_DIR       = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST       = timezone(timedelta(hours=5, minutes=30))
TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
LOG_FILE  = LOG_DIR / f"gemini_resolve_{TIMESTAMP}.log"

VALID_TAGS   = {"(disorder)", "(finding)"}
TARGET_FLAGS = ["snomed_fabricated", "snomed_code_wrong", "not_in_snomed", "snomed_deprecated"]

# ── Logging ────────────────────────────────────────────────────────────────────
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

# ── DB ─────────────────────────────────────────────────────────────────────────
def _get_db_url():
    url = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
    if "://" in url:
        scheme, rest = url.split("://", 1)
        url = f"{scheme.split('+')[0]}://{rest}"
    return url

# ── Term matching ───────────────────────────────────────────────────────────────
_STRIP_PUNCT = re.compile(r"[^a-z0-9\s]")
_STOP_WORDS  = {"and", "or", "of", "the", "a", "an", "in", "with", "by",
                "due", "to", "for", "on", "at", "from", "as", "is", "are"}

def _norm(text):
    return _STRIP_PUNCT.sub("", text.lower()).strip()

def _words(text):
    return set(_norm(text).split()) - _STOP_WORDS

def is_good_match(search_term, matched_term, threshold=0.55):
    s = _words(search_term)
    m = _words(matched_term)
    if not s:
        return False
    return len(s & m) / len(s) >= threshold

# ── Snowstorm search ────────────────────────────────────────────────────────────
async def search_snowstorm(session, term):
    """Search Snowstorm for term. Returns (snomed_code, matched_desc) or (None, None)."""
    url    = f"{SNOWSTORM}/browser/{BRANCH}/descriptions"
    params = {"term": term, "active": "true", "limit": 5}
    try:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status != 200:
                return None, None
            data = await resp.json(content_type=None)
    except Exception as exc:
        logger.debug("Snowstorm error for '%s': %s", term, exc)
        return None, None

    for item in data.get("items", []):
        concept      = item.get("concept", {})
        fsn          = concept.get("fsn", {}).get("term", "")
        tag          = "(" + fsn.rsplit("(", 1)[-1] if "(" in fsn else ""
        if not any(t in tag for t in VALID_TAGS):
            continue
        matched_desc = item.get("term", "")
        if is_good_match(term, matched_desc):
            return str(concept.get("conceptId")), matched_desc

    return None, None

# ── Gemini ──────────────────────────────────────────────────────────────────────
_GEMINI_PROMPT = """\
You are a clinical medical terminology expert specializing in SNOMED CT and ICD-11.

Determine whether the following term is a genuine clinical disorder, disease, or condition \
(i.e., something that would appear in SNOMED CT with a "(disorder)" or "(finding)" semantic tag).

Term: "{term}"

A term IS a disorder/condition if it refers to: diseases, syndromes, infections, injuries, \
deficiencies, poisonings, structural abnormalities, or other specific pathological states.

A term is NOT a disorder if it is: a laboratory test or result, a drug mechanism of action, \
a physiological process, a procedure, an administrative category, or too vague to identify \
a specific clinical entity (e.g. "General Disorders", "Application Site Conditions").

If it IS a disorder, provide the single most standard canonical clinical name \
as used in SNOMED CT or ICD-11 (e.g. "Type 2 diabetes mellitus" not "adult-onset diabetes", \
"Myocardial infarction" not "heart attack").

Respond ONLY with valid JSON (no markdown fences, no extra text):
{{"is_disorder": "YES" or "NO", "canonical_name": "string or null", "reason": "one sentence"}}
"""

_gemini_client = None

def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        api_key = os.environ.get("GEMINI_API_KEY", "")
        _gemini_client = google_genai.Client(api_key=api_key)
    return _gemini_client

_JSON_BLOCK_RE  = re.compile(r'\{.*?\}', re.DOTALL)
_IS_DISORDER_RE = re.compile(r'"is_disorder"\s*:\s*"(YES|NO)"')
_CANONICAL_RE   = re.compile(r'"canonical_name"\s*:\s*"([^"]+)"')

def _parse_gemini_raw(raw: str):
    """Try JSON parse, fall back to regex extraction from truncated responses."""
    # Strip markdown fences
    clean = re.sub(r"^```(?:json)?\s*", "", raw)
    clean = re.sub(r"\s*```$", "", clean).strip()

    # Full JSON parse
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass

    # Try first complete JSON object in text
    for m in _JSON_BLOCK_RE.finditer(clean):
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    # Regex field extraction from truncated JSON
    is_d = _IS_DISORDER_RE.search(clean)
    can  = _CANONICAL_RE.search(clean)
    if is_d:
        return {
            "is_disorder":   is_d.group(1),
            "canonical_name": can.group(1) if can else None,
            "reason":        "extracted_from_truncated_response",
        }

    return None


def call_gemini(term):
    """Sync Gemini call — runs in ThreadPoolExecutor. Returns dict."""
    prompt = _GEMINI_PROMPT.format(term=term)
    client = _get_gemini_client()
    raw    = ""
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=1024,
                    automatic_function_calling=genai_types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                ),
            )
            raw    = (resp.text or "").strip()
            result = _parse_gemini_raw(raw)
            if result:
                return result
            logger.debug("Gemini parse attempt %d failed for '%s' | raw=%s", attempt + 1, term, raw[:200])
        except Exception as e:
            logger.warning("Gemini call error for '%s' attempt %d: %s", term, attempt + 1, e)

    logger.warning("Gemini failed after 3 attempts for '%s' | raw=%s", term, raw[:300])
    return {"is_disorder": "ERROR", "canonical_name": None, "reason": "max_retries"}

# ── Process one unique term ──────────────────────────────────────────────────────
async def process_term(sem, executor, session, pool, term):
    async with sem:
        loop = asyncio.get_event_loop()

        # Step A — Gemini classification
        gemini      = await loop.run_in_executor(executor, call_gemini, term)
        is_disorder = gemini.get("is_disorder", "ERROR")
        canonical   = (gemini.get("canonical_name") or "").strip()
        reason      = gemini.get("reason", "")

        if is_disorder == "NO":
            flag   = "not_a_disorder"
            snomed = None
            logger.debug("NOT_DISORDER  '%s'  | %s", term, reason)

        elif is_disorder == "YES" and canonical:
            # Step B — Snowstorm search on canonical name
            snomed, matched = await search_snowstorm(session, canonical)
            if snomed:
                flag = "gemini_resolved"
                logger.debug(
                    "RESOLVED      '%s' → canonical='%s' → %s [%s]",
                    term, canonical, snomed, matched,
                )
            else:
                flag   = "gemini_unresolvable"
                snomed = None
                logger.debug(
                    "UNRESOLVABLE  '%s' → canonical='%s' not found in Snowstorm",
                    term, canonical,
                )
        else:
            flag   = "gemini_unresolvable"
            snomed = None
            logger.debug(
                "ERROR/NO_CANONICAL '%s' | is_disorder=%s | %s",
                term, is_disorder, reason,
            )

        # Step C — Update all DB rows sharing this term
        async with pool.acquire() as conn:
            updated = await conn.fetchval("""
                WITH upd AS (
                    UPDATE drugdb.drug_disorders
                    SET api_flag       = $1,
                        correct_snomed = COALESCE($2, correct_snomed)
                    WHERE term     = $3
                      AND api_flag = ANY($4::text[])
                    RETURNING 1
                )
                SELECT COUNT(*) FROM upd
            """, flag, snomed, term, TARGET_FLAGS)

        return flag, canonical, updated or 0

# ── Main ─────────────────────────────────────────────────────────────────────────
async def run(dry_run):
    db_url = _get_db_url()
    pool   = await asyncpg.create_pool(db_url, min_size=5, max_size=CONCURRENCY + 5)

    async with pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT DISTINCT term
            FROM drugdb.drug_disorders
            WHERE api_flag = ANY($1::text[])
            ORDER BY term
        """, TARGET_FLAGS)

    unique_terms = [r["term"] for r in rows]
    total        = len(unique_terms)
    logger.info("Unique terms to resolve : %d", total)
    logger.info("Model                   : %s", GEMINI_MODEL)
    logger.info("Concurrency             : %d", CONCURRENCY)

    if dry_run:
        logger.info("Dry-run — exiting without API calls.")
        await pool.close()
        return

    if total == 0:
        logger.info("Nothing to resolve.")
        await pool.close()
        return

    sem     = asyncio.Semaphore(CONCURRENCY)
    lock    = asyncio.Lock()
    done    = 0
    counts  = {}
    t_start = time.monotonic()

    async def process_and_track(executor, session, term):
        nonlocal done
        flag, canonical, rows_updated = await process_term(sem, executor, session, pool, term)

        async with lock:
            done += 1
            counts[flag] = counts.get(flag, 0) + 1
            _done = done

        elapsed = time.monotonic() - t_start
        eta     = int((elapsed / _done) * (total - _done)) if _done > 0 else 0

        logger.info(
            "[%d/%d] %-50s → %-22s  rows=%d",
            _done, total, term[:50], flag, rows_updated,
        )

        if _done % 25 == 0 or _done == total:
            logger.info(
                "Progress %d/%d | resolved=%d  unresolvable=%d  not_disorder=%d | ETA %ds",
                _done, total,
                counts.get("gemini_resolved", 0),
                counts.get("gemini_unresolvable", 0),
                counts.get("not_a_disorder", 0),
                eta,
            )

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        connector = aiohttp.TCPConnector(limit=CONCURRENCY)
        async with aiohttp.ClientSession(connector=connector) as session:
            tasks = [
                asyncio.create_task(process_and_track(executor, session, term))
                for term in unique_terms
            ]
            await asyncio.gather(*tasks)

    elapsed = time.monotonic() - t_start
    logger.info("=" * 65)
    logger.info("GEMINI RESOLUTION COMPLETE")
    logger.info("  Model              : %s", GEMINI_MODEL)
    logger.info("  Total terms        : %d", total)
    logger.info("  gemini_resolved    : %d  (%.1f%%)",
                counts.get("gemini_resolved", 0),
                counts.get("gemini_resolved", 0) / total * 100)
    logger.info("  gemini_unresolvable: %d  (%.1f%%)",
                counts.get("gemini_unresolvable", 0),
                counts.get("gemini_unresolvable", 0) / total * 100)
    logger.info("  not_a_disorder     : %d  (%.1f%%)",
                counts.get("not_a_disorder", 0),
                counts.get("not_a_disorder", 0) / total * 100)
    logger.info("  Time               : %.1fs", elapsed)
    logger.info("  Log                : %s", LOG_FILE)
    logger.info("=" * 65)

    await pool.close()


def main():
    parser = argparse.ArgumentParser(
        description="Resolve unresolved disorders via Gemini 2.5 Flash + Snowstorm"
    )
    parser.add_argument("--dry-run", action="store_true", help="Count terms only, no API calls")
    parser.add_argument("--reprocess", action="store_true",
                        help="Also re-process gemini_unresolvable rows (cleanup pass)")
    args = parser.parse_args()
    if args.reprocess:
        TARGET_FLAGS.append("gemini_unresolvable")
    asyncio.run(run(args.dry_run))


if __name__ == "__main__":
    main()
