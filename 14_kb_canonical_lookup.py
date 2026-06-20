"""
14_kb_canonical_lookup.py — Search port 8090 KB using Gemini canonical names.

For each gemini_unresolvable term:
  - Parse canonical name from the Gemini debug log
  - Hit GET /disorder/name/{canonical_name} on port 8090
  - Accept ONLY exact case-insensitive match (disorder_name or disease_synonyms)
  - If matched → update DB: api_flag='kb_canonical', correct_snomed=<code>

Usage:
    python 14_kb_canonical_lookup.py
    python 14_kb_canonical_lookup.py --dry-run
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

# ── Config ─────────────────────────────────────────────────────────────────────
KB_API      = "http://94.136.190.149:8090"
CONCURRENCY = 30
LOG_DIR     = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST       = timezone(timedelta(hours=5, minutes=30))
TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
LOG_FILE  = LOG_DIR / f"kb_canonical_{TIMESTAMP}.log"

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

# ── Parse canonical names from Gemini debug logs ────────────────────────────────
_UNRESOLVABLE_RE = re.compile(
    r"UNRESOLVABLE\s+'(.+?)'\s+→\s+canonical='(.+?)'\s+not found"
)

def parse_canonical_names(log_dir: Path) -> dict:
    """Return {original_term: canonical_name} from all gemini_resolve_*.log files."""
    mapping = {}
    logs = sorted(log_dir.glob("gemini_resolve_*.log"))
    if not logs:
        logger.warning("No gemini_resolve_*.log files found in %s", log_dir)
        return mapping

    for log_path in logs:
        logger.debug("Parsing log: %s", log_path.name)
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        for m in _UNRESOLVABLE_RE.finditer(text):
            term, canonical = m.group(1).strip(), m.group(2).strip()
            # Later logs (reprocess) take priority — overwrite earlier entries
            mapping[term] = canonical

    logger.info("Canonical names parsed: %d entries from %d log file(s)", len(mapping), len(logs))
    return mapping

# ── KB API lookup ───────────────────────────────────────────────────────────────
async def kb_name_lookup(session: aiohttp.ClientSession, canonical: str):
    """
    GET /disorder/name/{canonical}
    Returns (snomed_code, matched_name) if exact match, else (None, None).
    Exact = case-insensitive match of canonical against disorder_name or disease_synonyms.
    """
    url = f"{KB_API}/disorder/name/{quote(canonical, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 404:
                return None, None
            if resp.status != 200:
                logger.debug("KB returned %d for '%s'", resp.status, canonical)
                return None, None
            data = await resp.json(content_type=None)
    except Exception as exc:
        logger.debug("KB error for '%s': %s", canonical, exc)
        return None, None

    canonical_lc  = canonical.lower().strip()
    disorder_name = (data.get("disorder_name") or "").lower().strip()
    synonyms      = [s.lower().strip() for s in (data.get("disease_synonyms") or [])]
    snomed        = str(data.get("snomed_code") or "").strip()

    if not snomed:
        return None, None

    # Exact match only
    if canonical_lc == disorder_name:
        return snomed, data.get("disorder_name")
    for syn in synonyms:
        if canonical_lc == syn:
            return snomed, syn

    logger.debug(
        "KB found '%s' but no exact match — returned: '%s'",
        canonical, data.get("disorder_name"),
    )
    return None, None

# ── Process one unique term ──────────────────────────────────────────────────────
async def process_term(sem, session, pool, term, canonical, idx, total):
    async with sem:
        snomed, matched = await kb_name_lookup(session, canonical)

        if snomed:
            async with pool.acquire() as conn:
                updated = await conn.fetchval("""
                    WITH upd AS (
                        UPDATE drugdb.drug_disorders
                        SET api_flag       = 'kb_canonical',
                            correct_snomed = $1
                        WHERE term     = $2
                          AND api_flag = 'gemini_unresolvable'
                        RETURNING 1
                    )
                    SELECT COUNT(*) FROM upd
                """, snomed, term)
            logger.info(
                "[%d/%d] HIT   %-50s → %s  [matched: '%s']  rows=%d",
                idx, total, term[:50], snomed, matched, updated or 0,
            )
            return "hit"
        else:
            logger.debug("[%d/%d] MISS  '%s'  canonical='%s'", idx, total, term, canonical)
            return "miss"

# ── Main ─────────────────────────────────────────────────────────────────────────
async def run(dry_run: bool):
    db_url = _get_db_url()
    pool   = await asyncpg.create_pool(db_url, min_size=5, max_size=CONCURRENCY + 5)

    # 1. Get unique gemini_unresolvable terms from DB
    async with pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT DISTINCT term
            FROM drugdb.drug_disorders
            WHERE api_flag = 'gemini_unresolvable'
            ORDER BY term
        """)
    unique_terms = [r["term"] for r in rows]
    total        = len(unique_terms)
    logger.info("gemini_unresolvable unique terms: %d", total)

    # 2. Parse canonical names from Gemini debug logs
    canonical_map = parse_canonical_names(LOG_DIR)

    # Match terms to canonical names
    pairs         = []  # (term, canonical)
    no_canonical  = []
    for term in unique_terms:
        canonical = canonical_map.get(term)
        if canonical:
            pairs.append((term, canonical))
        else:
            no_canonical.append(term)

    logger.info("Terms with canonical name : %d", len(pairs))
    logger.info("Terms without canonical   : %d (will skip)", len(no_canonical))
    if no_canonical:
        for t in no_canonical[:5]:
            logger.debug("No canonical for: '%s'", t)

    if dry_run:
        logger.info("Dry-run — exiting without API calls.")
        await pool.close()
        return

    if not pairs:
        logger.info("Nothing to process.")
        await pool.close()
        return

    sem     = asyncio.Semaphore(CONCURRENCY)
    lock    = asyncio.Lock()
    hits    = 0
    misses  = 0
    t_start = time.monotonic()

    async def track(idx, term, canonical):
        nonlocal hits, misses
        result = await process_term(sem, session, pool, term, canonical, idx, len(pairs))
        async with lock:
            if result == "hit":
                hits += 1
            else:
                misses += 1

    connector = aiohttp.TCPConnector(limit=CONCURRENCY)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            asyncio.create_task(track(i + 1, term, canonical))
            for i, (term, canonical) in enumerate(pairs)
        ]
        await asyncio.gather(*tasks)

    elapsed = time.monotonic() - t_start
    logger.info("=" * 60)
    logger.info("KB CANONICAL LOOKUP COMPLETE")
    logger.info("  Terms searched     : %d", len(pairs))
    logger.info("  kb_canonical (HIT) : %d  (%.1f%%)", hits,   hits   / len(pairs) * 100)
    logger.info("  Still unresolvable : %d  (%.1f%%)", misses, misses / len(pairs) * 100)
    logger.info("  Time               : %.1fs", elapsed)
    logger.info("  Log                : %s", LOG_FILE)
    logger.info("=" * 60)

    await pool.close()


def main():
    parser = argparse.ArgumentParser(
        description="Search port 8090 KB with Gemini canonical names (exact match only)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Show counts, no API calls")
    args = parser.parse_args()
    asyncio.run(run(args.dry_run))


if __name__ == "__main__":
    main()
