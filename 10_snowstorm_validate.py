"""
10_snowstorm_validate.py — Resolve not_correct + not_present disorders via Snowstorm SNOMED CT.

Works on 2,429 unique terms only. For each unique term:
  Pass 1: Search Snowstorm by exact term
  Pass 2: Search by simplified term (strip qualifiers, parentheticals, "caused by" etc.)
  Result: one lookup fixes ALL rows sharing that term

Flags written:
  snowstorm_found       — exact term matched in Snowstorm
  snowstorm_simplified  — matched after simplifying the term
  not_in_snomed         — not found in Snowstorm CT at all

Writes correct SNOMED code into existing correct_snomed column.

Usage:
    python 10_snowstorm_validate.py
    python 10_snowstorm_validate.py --dry-run
"""

import argparse
import asyncio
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

# ── Config ────────────────────────────────────────────────────────────────────
SNOWSTORM    = "http://94.136.190.149:8086"
BRANCH       = "MAIN"
CONCURRENCY  = 30
LOG_DIR      = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST       = timezone(timedelta(hours=5, minutes=30))
TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
LOG_FILE  = LOG_DIR / f"snowstorm_validate_{TIMESTAMP}.log"

# Semantic tags that represent clinical conditions
VALID_TAGS = {"(disorder)", "(finding)"}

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


# ── DB ────────────────────────────────────────────────────────────────────────
def _get_db_url() -> str:
    url = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
    if "://" in url:
        scheme, rest = url.split("://", 1)
        url = f"{scheme.split('+')[0]}://{rest}"
    return url


# ── Term normalisation & matching ─────────────────────────────────────────────
_STRIP_PUNCT = re.compile(r"[^a-z0-9\s]")
_STOP_WORDS  = {"and", "or", "of", "the", "a", "an", "in", "with", "by",
                "due", "to", "for", "on", "at", "from", "as", "is", "are"}

def _norm(text: str) -> str:
    return _STRIP_PUNCT.sub("", text.lower()).strip()

def _words(text: str) -> set:
    return set(_norm(text).split()) - _STOP_WORDS

def is_good_match(search_term: str, matched_term: str) -> bool:
    """True if matched_term covers ≥60% of the meaningful words in search_term."""
    s = _words(search_term)
    m = _words(matched_term)
    if not s:
        return False
    overlap = s & m
    return len(overlap) / len(s) >= 0.60


# ── Term simplification ───────────────────────────────────────────────────────
_LEAD_QUALIFIERS = re.compile(
    r"^(Active|Advanced|Severe|Mild|Moderate|Acute|Chronic|Residual|Recurrent|"
    r"Refractory|Relapsing|Progressive|Persistent|Complicated|Uncomplicated|"
    r"Primary|Secondary|Tertiary|Early|Late|Symptomatic|Asymptomatic|"
    r"Idiopathic|Congenital|Hereditary|Inherited|Familial|Aberrant|Benign|"
    r"Malignant|Sporadic|Isolated|Generalized|Localized|Disseminated)\s+",
    re.IGNORECASE,
)
_CAUSED_BY = re.compile(
    r"\s+(caused\s+by|due\s+to|associated\s+with|secondary\s+to|related\s+to"
    r"|of\s+the\s+|resulting\s+from)\s+.+$",
    re.IGNORECASE,
)
_PARENS = re.compile(r"\s*\([^)]*\)")

def simplify_term(term: str) -> str | None:
    """Return a simplified variant of the term, or None if unchanged/too short."""
    s = term
    s = _PARENS.sub("", s).strip()          # remove (parenthetical notes)
    s = _CAUSED_BY.sub("", s).strip()        # remove "caused by X", "due to Y"
    s = _LEAD_QUALIFIERS.sub("", s).strip()  # strip leading qualifier word
    if s == term or len(s) < 4:
        return None
    return s


# ── Snowstorm search ──────────────────────────────────────────────────────────
async def search_term(session: aiohttp.ClientSession, term: str) -> tuple[str | None, str | None]:
    """
    Search Snowstorm descriptions for term.
    Returns (snomed_code, matched_description) or (None, None).
    """
    url = f"{SNOWSTORM}/browser/{BRANCH}/descriptions"
    params = {"term": term, "active": "true", "limit": 5}
    try:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status != 200:
                return None, None
            data = await resp.json(content_type=None)
    except Exception as exc:
        logger.debug("Search error for '%s': %s", term, exc)
        return None, None

    items = data.get("items", [])
    for item in items:
        concept = item.get("concept", {})
        fsn     = concept.get("fsn", {}).get("term", "")
        # Only accept clinical condition types
        tag = "(" + fsn.rsplit("(", 1)[-1] if "(" in fsn else ""
        if not any(t in tag for t in VALID_TAGS):
            continue
        matched_desc = item.get("term", "")
        if is_good_match(term, matched_desc):
            snomed = concept.get("conceptId")
            return str(snomed), matched_desc

    return None, None


# ── Core: resolve one unique term ─────────────────────────────────────────────
async def resolve_term(session: aiohttp.ClientSession, term: str) -> tuple[str, str | None, str | None]:
    """
    Returns (flag, correct_snomed, matched_desc).
    flag: snowstorm_found | snowstorm_simplified | not_in_snomed
    """
    # Pass 1 — exact term
    snomed, matched = await search_term(session, term)
    if snomed:
        logger.debug("FOUND (exact) '%s' → %s [%s]", term, snomed, matched)
        return "snowstorm_found", snomed, matched

    # Pass 2 — simplified term
    simplified = simplify_term(term)
    if simplified:
        snomed, matched = await search_term(session, simplified)
        if snomed:
            logger.debug("FOUND (simplified) '%s' → '%s' → %s [%s]", term, simplified, snomed, matched)
            return "snowstorm_simplified", snomed, matched

    logger.debug("NOT FOUND '%s'", term)
    return "not_in_snomed", None, None


# ── Main ──────────────────────────────────────────────────────────────────────
async def run(dry_run: bool):
    db_url = _get_db_url()
    pool   = await asyncpg.create_pool(db_url, min_size=5, max_size=20)

    async with pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT DISTINCT term
            FROM drugdb.drug_disorders
            WHERE api_flag IN ('not_correct', 'not_present')
            ORDER BY term
        """)

    unique_terms = [r["term"] for r in rows]
    total = len(unique_terms)
    logger.info("Unique terms to resolve: %d", total)

    if dry_run or total == 0:
        if total == 0:
            logger.info("Nothing to resolve.")
        await pool.close()
        return

    sem   = asyncio.Semaphore(CONCURRENCY)
    lock  = asyncio.Lock()
    done  = 0
    counts = {"snowstorm_found": 0, "snowstorm_simplified": 0, "not_in_snomed": 0}
    t_start = time.monotonic()

    async def process(session: aiohttp.ClientSession, term: str):
        nonlocal done
        async with sem:
            flag, correct_snomed, matched = await resolve_term(session, term)

            # Update ALL rows sharing this term in one statement
            async with pool.acquire() as conn:
                updated = await conn.fetchval("""
                    WITH upd AS (
                        UPDATE drugdb.drug_disorders
                        SET api_flag      = $1,
                            correct_snomed = $2
                        WHERE api_flag IN ('not_correct', 'not_present')
                          AND term = $3
                        RETURNING 1
                    )
                    SELECT COUNT(*) FROM upd
                """, flag, correct_snomed, term)

            async with lock:
                done += 1
                counts[flag] += 1
                _done = done

            logger.debug(
                "[%d/%d] %-50s → %-22s  snomed=%-12s  rows_updated=%d",
                _done, total, term[:50], flag, correct_snomed or "NULL", updated or 0,
            )

            if _done % 100 == 0 or _done == total:
                elapsed = time.monotonic() - t_start
                rate    = _done / elapsed if elapsed > 0 else 0
                eta     = (total - _done) / rate if rate > 0 else 0
                logger.info(
                    "Progress %d/%d | found=%d  simplified=%d  not_in_snomed=%d | ETA %.0fs",
                    _done, total,
                    counts["snowstorm_found"],
                    counts["snowstorm_simplified"],
                    counts["not_in_snomed"],
                    eta,
                )

    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 10)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [asyncio.create_task(process(session, t)) for t in unique_terms]
        await asyncio.gather(*tasks)

    await pool.close()
    elapsed = time.monotonic() - t_start

    total_rows_affected = sum(counts.values())  # approximate

    logger.info("=" * 65)
    logger.info("SNOWSTORM VALIDATION COMPLETE")
    logger.info("  Unique terms resolved : %d", total)
    logger.info("  snowstorm_found       : %d  (%.1f%%)", counts["snowstorm_found"],       counts["snowstorm_found"]      / total * 100)
    logger.info("  snowstorm_simplified  : %d  (%.1f%%)", counts["snowstorm_simplified"],   counts["snowstorm_simplified"]  / total * 100)
    logger.info("  not_in_snomed         : %d  (%.1f%%)", counts["not_in_snomed"],           counts["not_in_snomed"]         / total * 100)
    logger.info("  Time                  : %.1fs", elapsed)
    logger.info("  Log                   : %s", LOG_FILE)
    logger.info("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Resolve not_correct/not_present via Snowstorm SNOMED CT")
    parser.add_argument("--dry-run", action="store_true", help="Count unique terms only, no API calls")
    args = parser.parse_args()
    asyncio.run(run(args.dry_run))


if __name__ == "__main__":
    main()
