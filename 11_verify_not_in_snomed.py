"""
11_verify_not_in_snomed.py — Verify 1,132 not_in_snomed unique terms via ICD-10 → SNOMED map.

For each unique ICD-10 code (636 unique codes):
  GET /MAIN/members?referenceSet=447562003&mapTarget={icd10}&active=true
  → official SNOMED concept for that ICD-10 code
  → GET /browser/MAIN/concepts/{snomed} → canonical name (PT)

Output:
  logs/not_in_snomed_verification.csv  — full verification report
  DB update: api_flag='icd10_verified', correct_snomed=mapped_snomed

Usage:
    python 11_verify_not_in_snomed.py
    python 11_verify_not_in_snomed.py --dry-run
    python 11_verify_not_in_snomed.py --report-only   # only write CSV, no DB update
"""

import argparse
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

SNOWSTORM  = "http://94.136.190.149:8086"
BRANCH     = "MAIN"
ICD10_MAP  = "447562003"   # SNOMED CT to ICD-10 complex map reference set
CONCURRENCY = 20
LOG_DIR    = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST       = timezone(timedelta(hours=5, minutes=30))
TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
LOG_FILE  = LOG_DIR / f"verify_not_in_snomed_{TIMESTAMP}.log"
CSV_FILE  = LOG_DIR / "not_in_snomed_verification.csv"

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


# ── Snowstorm calls ───────────────────────────────────────────────────────────
async def icd10_to_snomed(session: aiohttp.ClientSession, icd10: str) -> list[str]:
    """Return list of SNOMED codes mapped to this ICD-10 code."""
    url    = f"{SNOWSTORM}/{BRANCH}/members"
    params = {"referenceSet": ICD10_MAP, "mapTarget": icd10, "active": "true", "limit": 5}
    try:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status != 200:
                return []
            data = await resp.json(content_type=None)
            return [item["referencedComponentId"] for item in data.get("items", [])]
    except Exception as exc:
        logger.debug("ICD-10 map error for %s: %s", icd10, exc)
        return []


async def get_concept(session: aiohttp.ClientSession, snomed: str) -> dict | None:
    """Fetch concept PT, FSN, active status from Snowstorm."""
    url = f"{SNOWSTORM}/browser/{BRANCH}/concepts/{snomed}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status != 200:
                return None
            data = await resp.json(content_type=None)
            if "error" in data:
                return None
            return {
                "snomed"    : snomed,
                "pt"        : data.get("pt", {}).get("term", ""),
                "fsn"       : data.get("fsn", {}).get("term", ""),
                "active"    : data.get("active", False),
            }
    except Exception as exc:
        logger.debug("Concept fetch error for %s: %s", snomed, exc)
        return None


async def resolve_icd10(session: aiohttp.ClientSession, icd10: str) -> dict | None:
    """
    Full resolution: ICD-10 → SNOMED map → concept details.
    Returns best matching concept dict or None.
    """
    snomed_codes = await icd10_to_snomed(session, icd10)
    for code in snomed_codes:
        concept = await get_concept(session, code)
        if concept and concept["active"]:
            # Only accept disorder or finding semantic tags
            fsn = concept["fsn"]
            if any(tag in fsn for tag in ["(disorder)", "(finding)", "(disease)"]):
                return concept
    # If no disorder/finding match, accept first active concept
    for code in snomed_codes:
        concept = await get_concept(session, code)
        if concept and concept["active"]:
            return concept
    return None


# ── Main ──────────────────────────────────────────────────────────────────────
async def run(dry_run: bool, report_only: bool):
    db_url = _get_db_url()
    pool   = await asyncpg.create_pool(db_url, min_size=5, max_size=15)

    # Fetch all unique (term, icd10) from not_in_snomed
    async with pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT DISTINCT term, icd10
            FROM drugdb.drug_disorders
            WHERE api_flag = 'not_in_snomed'
            ORDER BY term
        """)

    pairs      = [(r["term"], r["icd10"]) for r in rows]
    total_pairs = len(pairs)

    # Build unique ICD-10 → terms mapping
    icd10_to_terms: dict[str, list[str]] = {}
    no_icd10_terms: list[str] = []
    for term, icd10 in pairs:
        if icd10:
            icd10_to_terms.setdefault(icd10, []).append(term)
        else:
            no_icd10_terms.append(term)

    unique_icd10s = list(icd10_to_terms.keys())
    logger.info("Unique (term, icd10) pairs  : %d", total_pairs)
    logger.info("Unique ICD-10 codes to map  : %d", len(unique_icd10s))
    logger.info("Terms with no ICD-10        : %d", len(no_icd10_terms))

    if dry_run:
        await pool.close()
        return

    sem    = asyncio.Semaphore(CONCURRENCY)
    lock   = asyncio.Lock()
    done   = 0
    counts = {"icd10_verified": 0, "no_map": 0}
    t_start = time.monotonic()

    # icd10 → resolved concept
    icd10_result: dict[str, dict | None] = {}

    async def resolve_one(session: aiohttp.ClientSession, icd10: str):
        nonlocal done
        async with sem:
            concept = await resolve_icd10(session, icd10)
            async with lock:
                icd10_result[icd10] = concept
                done += 1
                _done = done
                if concept:
                    counts["icd10_verified"] += 1
                else:
                    counts["no_map"] += 1

            logger.debug(
                "[%d/%d] icd10=%-10s → %s  pt='%s'",
                _done, len(unique_icd10s), icd10,
                concept["snomed"] if concept else "NOT_MAPPED",
                concept["pt"][:50] if concept else "",
            )
            if _done % 50 == 0 or _done == len(unique_icd10s):
                elapsed = time.monotonic() - t_start
                rate    = _done / elapsed if elapsed > 0 else 0
                eta     = (len(unique_icd10s) - _done) / rate if rate > 0 else 0
                logger.info(
                    "Progress %d/%d ICD-10 codes | mapped=%d  no_map=%d | ETA %.0fs",
                    _done, len(unique_icd10s),
                    counts["icd10_verified"], counts["no_map"], eta,
                )

    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 5)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [asyncio.create_task(resolve_one(session, icd10)) for icd10 in unique_icd10s]
        await asyncio.gather(*tasks)

    # ── Build verification records ────────────────────────────────────────────
    records = []
    for term, icd10 in pairs:
        concept = icd10_result.get(icd10) if icd10 else None
        if concept:
            records.append({
                "our_term"       : term,
                "icd10"          : icd10 or "",
                "is_real_disorder": "YES",
                "canonical_name" : concept["pt"],
                "correct_snomed" : concept["snomed"],
                "fsn"            : concept["fsn"],
                "resolution"     : "icd10_verified",
            })
        else:
            records.append({
                "our_term"       : term,
                "icd10"          : icd10 or "",
                "is_real_disorder": "UNVERIFIED",
                "canonical_name" : "",
                "correct_snomed" : "",
                "fsn"            : "",
                "resolution"     : "no_icd10_map",
            })

    # Terms with no ICD-10 at all
    for term in no_icd10_terms:
        records.append({
            "our_term"       : term,
            "icd10"          : "",
            "is_real_disorder": "UNVERIFIED",
            "canonical_name" : "",
            "correct_snomed" : "",
            "fsn"            : "",
            "resolution"     : "no_icd10_code",
        })

    # ── Write CSV ─────────────────────────────────────────────────────────────
    fields = ["our_term", "icd10", "is_real_disorder", "canonical_name", "correct_snomed", "fsn", "resolution"]
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    logger.info("Verification CSV written: %s", CSV_FILE)

    # ── Update DB ─────────────────────────────────────────────────────────────
    if not report_only:
        verified = [(r["correct_snomed"], r["our_term"]) for r in records if r["resolution"] == "icd10_verified"]
        async with pool.acquire() as conn:
            await conn.executemany("""
                UPDATE drugdb.drug_disorders
                SET api_flag       = 'icd10_verified',
                    correct_snomed = $1
                WHERE api_flag = 'not_in_snomed'
                  AND term = $2
            """, verified)
        logger.info("DB updated: %d terms flagged as icd10_verified", len(verified))

    await pool.close()
    elapsed = time.monotonic() - t_start

    verified_count   = sum(1 for r in records if r["resolution"] == "icd10_verified")
    unverified_count = sum(1 for r in records if r["resolution"] != "icd10_verified")

    logger.info("=" * 65)
    logger.info("VERIFICATION COMPLETE")
    logger.info("  Total (term, icd10) pairs : %d", total_pairs)
    logger.info("  Unique ICD-10 codes mapped: %d / %d", counts["icd10_verified"], len(unique_icd10s))
    logger.info("  Records verified (YES)    : %d  (%.1f%%)", verified_count,   verified_count/total_pairs*100)
    logger.info("  Records unverified        : %d  (%.1f%%)", unverified_count, unverified_count/total_pairs*100)
    logger.info("  Time                      : %.1fs", elapsed)
    logger.info("  Report CSV                : %s", CSV_FILE)
    logger.info("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Verify not_in_snomed terms via ICD-10 → SNOMED map")
    parser.add_argument("--dry-run",     action="store_true", help="Show counts only, no API calls")
    parser.add_argument("--report-only", action="store_true", help="Write CSV but do not update DB")
    args = parser.parse_args()
    asyncio.run(run(args.dry_run, args.report_only))


if __name__ == "__main__":
    main()
