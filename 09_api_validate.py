"""
09_api_validate.py — Validate drug_disorders against the Disorder Knowledge Base API.

For each row:
  - Has SNOMED → GET /disorder/snomed/{code}
      Found + term matches name/synonym  → api_flag='correct',    correct_snomed=NULL
      Found + term does NOT match        → api_flag='not_correct', correct_snomed=<code from API>
      Not found → try GET /disorder/name/{term}
          Found by name  → api_flag='new_snomed',  correct_snomed=<snomed from name API>
          Not found      → api_flag='not_present', correct_snomed=NULL
  - No SNOMED → try GET /disorder/name/{term} directly
          Found by name  → api_flag='new_snomed',  correct_snomed=<snomed from name API>
          Not found      → api_flag='not_present', correct_snomed=NULL

Resumes: skips rows where api_flag IS NOT NULL.

Usage:
    python 09_api_validate.py            # full run
    python 09_api_validate.py --dry-run  # count pending rows, no API calls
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
API_BASE     = "http://94.136.190.149:8090/disorder"
CONCURRENCY  = 30
LOG_DIR      = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST = timezone(timedelta(hours=5, minutes=30))
TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
LOG_FILE  = LOG_DIR / f"api_validate_{TIMESTAMP}.log"

# ── Logging ───────────────────────────────────────────────────────────────────
class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        import datetime as dt
        ct = dt.datetime.fromtimestamp(record.created, tz=IST)
        return ct.strftime("%Y-%m-%d %H:%M:%S IST")

def _configure_logging():
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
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


# ── DB URL ────────────────────────────────────────────────────────────────────
def _get_db_url() -> str:
    url = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
    if "://" in url:
        scheme, rest = url.split("://", 1)
        url = f"{scheme.split('+')[0]}://{rest}"
    return url


# ── Term matching ─────────────────────────────────────────────────────────────
_STRIP_RE = re.compile(r'[^a-z0-9\s]')

def _normalize(text: str) -> str:
    return _STRIP_RE.sub('', text.lower()).strip()

def term_matches(our_term: str, disorder_name: str, synonyms: list[str]) -> bool:
    n = _normalize(our_term)
    candidates = [disorder_name] + (synonyms or [])
    for c in candidates:
        nc = _normalize(c)
        if n == nc:
            return True
        # also accept if one contains the other (handles "Allergic Rhinitis" vs "Allergic Rhinitis (disorder)")
        if n and nc and (n in nc or nc in n):
            return True
    return False


# ── API helpers ───────────────────────────────────────────────────────────────
def _extract_record(data: dict) -> dict | None:
    """Pull the first result object from API response."""
    result = data.get("result")
    if not result:
        return None
    if isinstance(result, list):
        return result[0] if result else None
    return result


async def fetch_by_snomed(session: aiohttp.ClientSession, code: str) -> dict | None:
    url = f"{API_BASE}/snomed/{quote(str(code), safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status == 404:
                return None
            if resp.status != 200:
                logger.debug("SNOMED %s → HTTP %d", code, resp.status)
                return None
            return _extract_record(await resp.json(content_type=None))
    except Exception as exc:
        logger.debug("SNOMED %s fetch error: %s", code, exc)
        return None


async def fetch_by_name(session: aiohttp.ClientSession, term: str) -> dict | None:
    url = f"{API_BASE}/name/{quote(term, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status == 404:
                return None
            if resp.status != 200:
                logger.debug("Name '%s' → HTTP %d", term, resp.status)
                return None
            return _extract_record(await resp.json(content_type=None))
    except Exception as exc:
        logger.debug("Name '%s' fetch error: %s", term, exc)
        return None


# ── Core validator ────────────────────────────────────────────────────────────
async def validate_row(
    session: aiohttp.ClientSession,
    row_id: int,
    term: str,
    snomed: str | None,
) -> tuple[str, str | None]:
    """Returns (api_flag, correct_snomed_or_None)."""

    if snomed:
        record = await fetch_by_snomed(session, snomed)
        if record:
            disorder_name = record.get("disorder_name", "")
            synonyms      = record.get("disease_synonyms", [])
            if term_matches(term, disorder_name, synonyms):
                return "correct", None
            else:
                # Code exists but term doesn't match canonical name/synonyms
                api_snomed = record.get("snomed_code") or snomed
                return "not_correct", str(api_snomed)
        # SNOMED not found — fall through to name lookup

    # Name lookup (fallback for not-found SNOMED, or rows with no SNOMED)
    name_record = await fetch_by_name(session, term)
    if name_record:
        api_snomed = name_record.get("snomed_code")
        return "new_snomed", str(api_snomed) if api_snomed else None

    return "not_present", None


# ── Main ──────────────────────────────────────────────────────────────────────
async def run(dry_run: bool):
    db_url = _get_db_url()

    # Use a pool so 30 concurrent tasks each get their own connection slot
    pool = await asyncpg.create_pool(db_url, min_size=5, max_size=CONCURRENCY + 5)

    # Fetch pending rows using one connection from the pool
    async with pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT id, term, snomed
            FROM drugdb.drug_disorders
            WHERE api_flag IS NULL
            ORDER BY id
        """)
    total = len(rows)
    logger.info("Pending rows to validate: %d", total)

    if dry_run or total == 0:
        if total == 0:
            logger.info("All rows already validated.")
        await pool.close()
        return

    sem = asyncio.Semaphore(CONCURRENCY)
    done = 0
    counts = {"correct": 0, "not_correct": 0, "new_snomed": 0, "not_present": 0}
    t_start = time.monotonic()
    lock = asyncio.Lock()

    async def process(session: aiohttp.ClientSession, row):
        nonlocal done
        async with sem:
            row_id = row["id"]
            term   = row["term"] or ""
            snomed = row["snomed"] or None

            flag, correct_snomed = await validate_row(session, row_id, term, snomed)

            # Each task acquires its own connection from the pool
            async with pool.acquire() as conn:
                await conn.execute("""
                    UPDATE drugdb.drug_disorders
                    SET api_flag = $1, correct_snomed = $2
                    WHERE id = $3
                """, flag, correct_snomed, row_id)

            async with lock:
                done += 1
                counts[flag] = counts.get(flag, 0) + 1
                _done = done

            logger.debug("[%d] id=%d  term=%-40s  snomed=%-12s  → %s  correct_snomed=%s",
                         _done, row_id, term[:40], snomed or "None", flag, correct_snomed or "")

            if _done % 200 == 0 or _done == total:
                elapsed = time.monotonic() - t_start
                rate = _done / elapsed if elapsed > 0 else 0
                eta  = (total - _done) / rate if rate > 0 else 0
                logger.info(
                    "Progress %d/%d | correct=%d  not_correct=%d  new_snomed=%d  not_present=%d | ETA %.0fs",
                    _done, total,
                    counts["correct"], counts["not_correct"],
                    counts["new_snomed"], counts["not_present"],
                    eta,
                )

    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 10)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [asyncio.create_task(process(session, row)) for row in rows]
        await asyncio.gather(*tasks)

    await pool.close()
    elapsed = time.monotonic() - t_start

    logger.info("=" * 65)
    logger.info("VALIDATION COMPLETE")
    logger.info("  Total processed : %d", total)
    logger.info("  correct         : %d  (%.1f%%)", counts['correct'],     counts['correct']    /total*100)
    logger.info("  not_correct     : %d  (%.1f%%)", counts['not_correct'],  counts['not_correct'] /total*100)
    logger.info("  new_snomed      : %d  (%.1f%%)", counts['new_snomed'],   counts['new_snomed']  /total*100)
    logger.info("  not_present     : %d  (%.1f%%)", counts['not_present'],  counts['not_present'] /total*100)
    logger.info("  Time            : %.1fs", elapsed)
    logger.info("  Log             : %s", LOG_FILE)
    logger.info("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Validate drug_disorders against disorder KB API")
    parser.add_argument("--dry-run", action="store_true", help="Count pending rows only, no API calls")
    args = parser.parse_args()
    asyncio.run(run(args.dry_run))


if __name__ == "__main__":
    main()
