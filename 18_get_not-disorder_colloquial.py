"""
18_get_not-disorder_colloquial.py

Reads:
    drugdb.drug_disorders WHERE api_flag = 'not_a_disorder'

Writes:
    logs/not_disorder_colloquial_<timestamp>.csv
        Columns: original_term, canonical_disorder_name, reason

Purpose:
    Terms flagged not_a_disorder may still contain colloquial or informal
    references to a real clinical disorder (e.g. "heart attack" → "Myocardial
    infarction"). This script uses Gemini 2.5 Pro to identify those embedded
    disorder names and reports only the hits to CSV. No DB writes.

Usage:
    python3 18_get_not-disorder_colloquial.py
    python3 18_get_not-disorder_colloquial.py --dry-run
"""

import argparse
import asyncio
import csv
import json
import logging
import os
import re
import sys
import time
from urllib.parse import urlsplit, unquote
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

import asyncpg
from dotenv import load_dotenv
from google import genai as google_genai
from google.genai import types as genai_types

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env", override=True)

# ── Config ─────────────────────────────────────────────────────────────────────
GEMINI_MODEL = "gemini-2.5-pro"
CONCURRENCY  = 10
LOG_DIR      = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST       = timezone(timedelta(hours=5, minutes=30))
TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
LOG_FILE  = LOG_DIR / f"not_disorder_colloquial_{TIMESTAMP}.log"
OUT_CSV   = LOG_DIR / f"not_disorder_colloquial_{TIMESTAMP}.csv"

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
def _get_db_kwargs() -> dict:
    """Parse DATABASE_URL from .env into asyncpg kwargs.

    urlsplit splits on the LAST '@', so passwords containing '@' are handled
    correctly — asyncpg's own URL parser splits on the first '@' and breaks.
    """
    raw = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
    # Strip driver suffix (e.g. postgresql+asyncpg → postgresql)
    if "://" in raw:
        scheme, rest = raw.split("://", 1)
        raw = f"postgresql://{rest}"
    u = urlsplit(raw)
    return {
        "host":     u.hostname or "localhost",
        "port":     u.port or 5432,
        "user":     unquote(u.username or "postgres"),
        "password": unquote(u.password or ""),
        "database": (u.path or "/postgres").lstrip("/") or "postgres",
    }

# ── Gemini ──────────────────────────────────────────────────────────────────────
_GEMINI_PROMPT = """\
You are a clinical medical terminology expert.

The term below was flagged as "not a clinical disorder" during automated \
processing — it did not match a standard SNOMED CT or ICD-11 entry directly. \
However, some such terms are colloquial, abbreviated, or informal expressions \
that DO refer to a real clinical disorder (e.g. "heart attack" → \
"Myocardial infarction", "sugar disease" → "Type 2 diabetes mellitus", \
"water on the brain" → "Hydrocephalus").

Term: "{term}"

Your task:
1. Determine whether this term contains or informally refers to a real, \
   specific clinical disorder, disease, syndrome, or condition.
2. If YES, provide the single canonical clinical name as used in SNOMED CT \
   or ICD-11 (formal, precise, not colloquial).
3. If NO (e.g. it is a lab value, physiological process, vague category, \
   drug side-effect descriptor, or administrative term), set has_disorder to false.

Respond ONLY with valid JSON — no markdown fences, no extra text:
{{"has_disorder": true or false, "canonical_disorder_name": "string or null", "reason": "one sentence"}}
"""

_gemini_client = None


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        api_key = os.environ.get("GEMINI_API_KEY", "")
        _gemini_client = google_genai.Client(api_key=api_key)
    return _gemini_client


_JSON_BLOCK_RE  = re.compile(r'\{.*?\}', re.DOTALL)
_HAS_DIS_RE     = re.compile(r'"has_disorder"\s*:\s*(true|false)', re.IGNORECASE)
_CANONICAL_RE   = re.compile(r'"canonical_disorder_name"\s*:\s*"([^"]+)"')
_REASON_RE      = re.compile(r'"reason"\s*:\s*"([^"]+)"')


def _parse_gemini_raw(raw: str):
    clean = re.sub(r"^```(?:json)?\s*", "", raw)
    clean = re.sub(r"\s*```$", "", clean).strip()

    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass

    for m in _JSON_BLOCK_RE.finditer(clean):
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    has_d = _HAS_DIS_RE.search(clean)
    can   = _CANONICAL_RE.search(clean)
    rea   = _REASON_RE.search(clean)
    if has_d:
        return {
            "has_disorder":            has_d.group(1).lower() == "true",
            "canonical_disorder_name": can.group(1) if can else None,
            "reason":                  rea.group(1) if rea else "extracted_from_truncated_response",
        }

    return None


def call_gemini(term: str) -> dict:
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
                    max_output_tokens=8192,
                    automatic_function_calling=genai_types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                ),
            )
            raw    = (resp.text or "").strip()
            result = _parse_gemini_raw(raw)
            if result is not None:
                return result
            logger.debug("Parse attempt %d failed for '%s' | raw=%s", attempt + 1, term, raw[:200])
        except Exception as e:
            logger.warning("Gemini error for '%s' attempt %d: %s", term, attempt + 1, e)

    logger.warning("Gemini failed after 3 attempts for '%s' | raw=%s", term, raw[:300])
    return {"has_disorder": None, "canonical_disorder_name": None, "reason": "max_retries"}


# ── Process one term ───────────────────────────────────────────────────────────
async def process_term(sem, executor, term: str):
    async with sem:
        loop   = asyncio.get_event_loop()
        result = await loop.run_in_executor(executor, call_gemini, term)

    has_disorder = result.get("has_disorder")
    canonical    = (result.get("canonical_disorder_name") or "").strip()
    reason       = result.get("reason", "")

    if has_disorder is True and canonical:
        logger.debug("HIT   %-50s → %s", term[:50], canonical)
        return {"original_term": term, "canonical_disorder_name": canonical, "reason": reason}

    logger.debug("MISS  %-50s | has_disorder=%s | %s", term[:50], has_disorder, reason)
    return None


# ── Main ───────────────────────────────────────────────────────────────────────
async def run(dry_run: bool):
    pool   = await asyncpg.create_pool(**_get_db_kwargs(), min_size=3, max_size=CONCURRENCY + 3)

    async with pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT DISTINCT term
            FROM drugdb.drug_disorders
            WHERE api_flag = 'not_a_disorder'
            ORDER BY term
        """)

    await pool.close()

    terms = [r["term"] for r in rows]
    total = len(terms)
    logger.info("not_a_disorder terms found : %d", total)
    logger.info("Model                      : %s", GEMINI_MODEL)
    logger.info("Concurrency                : %d", CONCURRENCY)

    if dry_run:
        logger.info("Dry-run — exiting without API calls.")
        return

    if total == 0:
        logger.info("Nothing to process.")
        return

    sem     = asyncio.Semaphore(CONCURRENCY)
    lock    = asyncio.Lock()
    done    = 0
    hits    = 0
    t_start = time.monotonic()
    results = []

    async def process_and_track(executor, term):
        nonlocal done, hits
        row = await process_term(sem, executor, term)

        async with lock:
            done += 1
            if row:
                hits += 1
                results.append(row)
            _done = done
            _hits = hits

        elapsed = time.monotonic() - t_start
        eta     = int((elapsed / _done) * (total - _done)) if _done > 0 else 0
        logger.info(
            "[%d/%d] %-55s %s  hits=%d  ETA %ds",
            _done, total,
            term[:55],
            "HIT " if row else "miss",
            _hits,
            eta,
        )

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        tasks = [
            asyncio.create_task(process_and_track(executor, term))
            for term in terms
        ]
        await asyncio.gather(*tasks)

    # Write CSV
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["original_term", "canonical_disorder_name", "reason"],
        )
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda r: r["original_term"].lower()))

    elapsed = time.monotonic() - t_start
    logger.info("=" * 65)
    logger.info("COMPLETE")
    logger.info("  Total terms processed : %d", total)
    logger.info("  Disorders found       : %d  (%.1f%%)", hits, hits / total * 100 if total else 0)
    logger.info("  Output CSV            : %s", OUT_CSV)
    logger.info("  Log                   : %s", LOG_FILE)
    logger.info("=" * 65)


def main():
    parser = argparse.ArgumentParser(
        description="Extract colloquial disorder names from not_a_disorder terms via Gemini 2.5 Pro"
    )
    parser.add_argument("--dry-run", action="store_true", help="Count terms only, no API calls")
    args = parser.parse_args()
    asyncio.run(run(args.dry_run))


if __name__ == "__main__":
    main()
