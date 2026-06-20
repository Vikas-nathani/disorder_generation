"""
15_csv_snomed_verify.py — Resolve gemini_unresolvable using manually curated CSV + KB + Snowstorm.

For each row in the CSV:
  - If no SNOMED code → re-flag DB rows as 'not_a_disorder'
  - If SNOMED code present:
      Step 1: GET /disorder/snomed/{snomed} on port 8090
              Check if term matches disorder_name or disease_synonyms (60% word overlap)
              → flag 'csv_kb_verified', correct_snomed = csv_snomed
      Step 2 (fallback): Search Snowstorm by term (same as script 10)
              → flag 'csv_snowstorm', correct_snomed = snowstorm_snomed
      Step 3: If neither found → flag 'csv_accepted' (trust the CSV mapping)

CSV: data/snomed_codes_211terms.csv
"""

import asyncio
import csv
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import quote

import aiohttp
import asyncpg
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env", override=True)

# ── Config ─────────────────────────────────────────────────────────────────────
KB_API      = "http://94.136.190.149:8090"
SNOWSTORM   = "http://94.136.190.149:8086"
BRANCH      = "MAIN"
CSV_PATH    = BASE_DIR / "data" / "snomed_codes_211terms.csv"
CONCURRENCY = 20
LOG_DIR     = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST       = timezone(timedelta(hours=5, minutes=30))
TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
LOG_FILE  = LOG_DIR / f"csv_snomed_verify_{TIMESTAMP}.log"

VALID_TAGS = {"(disorder)", "(finding)"}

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

def is_good_match(search_term, candidate, threshold=0.60):
    s = _words(search_term)
    m = _words(candidate)
    if not s:
        return False
    return len(s & m) / len(s) >= threshold

# ── Load CSV ───────────────────────────────────────────────────────────────────
def load_csv(path: Path) -> dict:
    """
    Returns {term_lower: {"snomed": str|None, "fsn": str, "match_type": str}}
    Deduplicates: last row for a given term wins (later rows = more specific).
    """
    mapping = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            term   = row["term"].strip()
            snomed = row["snomed_code"].strip() or None
            mapping[term.lower()] = {
                "term":       term,
                "snomed":     snomed,
                "fsn":        row["snomed_fsn"].strip(),
                "match_type": row["match_type"].strip(),
            }
    return mapping

# ── KB API — lookup by SNOMED code ─────────────────────────────────────────────
async def kb_snomed_lookup(session, snomed):
    """GET /disorder/snomed/{snomed}. Returns data dict or None."""
    url = f"{KB_API}/disorder/snomed/{quote(snomed, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 404:
                return None
            if resp.status != 200:
                return None
            return await resp.json(content_type=None)
    except Exception as exc:
        logger.debug("KB error for snomed=%s: %s", snomed, exc)
        return None

# ── Snowstorm term search ──────────────────────────────────────────────────────
async def snowstorm_search(session, term):
    """Search Snowstorm by term. Returns (snomed, matched_desc) or (None, None)."""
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

# ── Update DB for all rows matching a term ─────────────────────────────────────
async def update_db(pool, term, flag, snomed):
    async with pool.acquire() as conn:
        updated = await conn.fetchval("""
            WITH upd AS (
                UPDATE drugdb.drug_disorders
                SET api_flag       = $1,
                    correct_snomed = COALESCE($2, correct_snomed)
                WHERE LOWER(term) = LOWER($3)
                  AND api_flag    = 'gemini_unresolvable'
                RETURNING 1
            )
            SELECT COUNT(*) FROM upd
        """, flag, snomed, term)
    return updated or 0

# ── Process one CSV entry ──────────────────────────────────────────────────────
async def process_entry(sem, session, pool, term, entry, idx, total):
    async with sem:
        csv_snomed = entry["snomed"]

        # ── No SNOMED → not a disorder ──────────────────────────────────────
        if not csv_snomed:
            rows = await update_db(pool, term, "not_a_disorder", None)
            logger.info(
                "[%d/%d] NOT_DISORDER  %-52s rows=%d",
                idx, total, term[:52], rows,
            )
            return "not_a_disorder"

        # ── Step 1: KB lookup by SNOMED code ────────────────────────────────
        kb_data = await kb_snomed_lookup(session, csv_snomed)
        if kb_data:
            kb_name     = kb_data.get("disorder_name") or ""
            kb_synonyms = kb_data.get("disease_synonyms") or []
            candidates  = [kb_name] + kb_synonyms

            matched = next(
                (c for c in candidates if c and is_good_match(term, c)), None
            )
            if matched:
                rows = await update_db(pool, term, "csv_kb_verified", csv_snomed)
                logger.info(
                    "[%d/%d] KB_VERIFIED   %-50s → %s  [kb: '%s']  rows=%d",
                    idx, total, term[:50], csv_snomed, matched[:50], rows,
                )
                return "csv_kb_verified"
            else:
                logger.debug(
                    "KB has snomed=%s but term '%s' didn't match kb_name='%s'",
                    csv_snomed, term, kb_name,
                )

        # ── Step 2: Snowstorm fallback ───────────────────────────────────────
        storm_snomed, matched_desc = await snowstorm_search(session, term)
        if storm_snomed:
            rows = await update_db(pool, term, "csv_snowstorm", storm_snomed)
            logger.info(
                "[%d/%d] SNOWSTORM     %-50s → %s  [%s]  rows=%d",
                idx, total, term[:50], storm_snomed, (matched_desc or "")[:40], rows,
            )
            return "csv_snowstorm"

        # ── Step 3: Trust CSV mapping (verified by clinical expert) ──────────
        rows = await update_db(pool, term, "csv_accepted", csv_snomed)
        logger.info(
            "[%d/%d] CSV_ACCEPTED  %-50s → %s  rows=%d",
            idx, total, term[:50], csv_snomed, rows,
        )
        return "csv_accepted"

# ── Main ─────────────────────────────────────────────────────────────────────
async def run():
    db_url = _get_db_url()
    pool   = await asyncpg.create_pool(db_url, min_size=5, max_size=CONCURRENCY + 5)

    # Load CSV
    csv_map = load_csv(CSV_PATH)
    logger.info("CSV rows loaded: %d", len(csv_map))

    # Get all gemini_unresolvable unique terms from DB
    async with pool.acquire() as conn:
        db_rows = await conn.fetch("""
            SELECT DISTINCT term
            FROM drugdb.drug_disorders
            WHERE api_flag = 'gemini_unresolvable'
            ORDER BY term
        """)
    db_terms = [r["term"] for r in db_rows]
    logger.info("gemini_unresolvable unique terms in DB: %d", len(db_terms))

    # Match DB terms to CSV entries (case-insensitive)
    pairs      = []   # (term, entry)
    not_in_csv = []
    for term in db_terms:
        entry = csv_map.get(term.lower())
        if entry:
            pairs.append((term, entry))
        else:
            not_in_csv.append(term)

    logger.info("Matched to CSV  : %d", len(pairs))
    logger.info("Not in CSV      : %d", len(not_in_csv))
    for t in not_in_csv:
        logger.debug("No CSV entry for: '%s'", t)

    if not pairs:
        logger.info("Nothing to process.")
        await pool.close()
        return

    sem     = asyncio.Semaphore(CONCURRENCY)
    lock    = asyncio.Lock()
    counts  = {}
    t_start = time.monotonic()

    async def track(idx, term, entry):
        result = await process_entry(sem, session, pool, term, entry, idx, len(pairs))
        async with lock:
            counts[result] = counts.get(result, 0) + 1

    connector = aiohttp.TCPConnector(limit=CONCURRENCY)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            asyncio.create_task(track(i + 1, term, entry))
            for i, (term, entry) in enumerate(pairs)
        ]
        await asyncio.gather(*tasks)

    elapsed = time.monotonic() - t_start
    logger.info("=" * 65)
    logger.info("CSV SNOMED VERIFICATION COMPLETE")
    logger.info("  CSV rows matched to DB  : %d", len(pairs))
    logger.info("  csv_kb_verified         : %d", counts.get("csv_kb_verified", 0))
    logger.info("  csv_snowstorm           : %d", counts.get("csv_snowstorm", 0))
    logger.info("  csv_accepted            : %d", counts.get("csv_accepted", 0))
    logger.info("  not_a_disorder          : %d", counts.get("not_a_disorder", 0))
    logger.info("  Not matched to CSV      : %d (left as gemini_unresolvable)", len(not_in_csv))
    logger.info("  Time                    : %.1fs", elapsed)
    logger.info("  Log                     : %s", LOG_FILE)
    logger.info("=" * 65)

    await pool.close()


if __name__ == "__main__":
    asyncio.run(run())
