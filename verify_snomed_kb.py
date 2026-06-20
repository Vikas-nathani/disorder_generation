"""
verify_snomed_kb.py — Read-only stats: check each unique SNOMED against port 8090 KB.

No DB writes. Just prints a breakdown of:
  - found in KB (200)
  - not found in KB (404)
  - error (other status / timeout)

SNOMED source: COALESCE(correct_snomed, snomed) from all rows where api_flag != 'not_a_disorder'
"""

import asyncio
import os
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import aiohttp
import asyncpg
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env", override=True)

KB_API      = "http://94.136.190.149:8090"
CONCURRENCY = 40


def _get_db_url():
    url = os.environ["DATABASE_URL"]
    if "://" in url:
        scheme, rest = url.split("://", 1)
        url = f"{scheme.split('+')[0]}://{rest}"
    return url


async def check_snomed(sem, session, snomed):
    """Returns 'found', 'not_found', or 'error'."""
    url = f"{KB_API}/disorder/snomed/{quote(str(snomed), safe='')}"
    async with sem:
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status == 200:
                    return "found"
                elif resp.status == 404:
                    return "not_found"
                else:
                    return "error"
        except Exception:
            return "error"


async def main():
    pool = await asyncpg.create_pool(_get_db_url())

    # Fetch all unique SNOMEDs with their flags
    rows = await pool.fetch("""
        SELECT
            COALESCE(correct_snomed, snomed) AS snomed,
            api_flag
        FROM drugdb.drug_disorders
        WHERE api_flag != 'not_a_disorder'
          AND COALESCE(correct_snomed, snomed) IS NOT NULL
        GROUP BY COALESCE(correct_snomed, snomed), api_flag
    """)
    await pool.close()

    # Deduplicate: each unique snomed code once
    # (same SNOMED may appear under multiple flags — count it per flag for breakdown)
    unique_sномeds = {}  # snomed -> set of flags
    for r in rows:
        s = r["snomed"]
        if s not in unique_sномeds:
            unique_sномeds[s] = set()
        unique_sномeds[s].add(r["api_flag"])

    all_snomeds = list(unique_sномeds.keys())
    total = len(all_snomeds)
    print(f"Unique SNOMEDs to verify: {total}")
    print(f"Concurrency             : {CONCURRENCY}")
    print()

    sem     = asyncio.Semaphore(CONCURRENCY)
    t_start = time.monotonic()

    connector = aiohttp.TCPConnector(limit=CONCURRENCY)
    async with aiohttp.ClientSession(connector=connector) as session:
        statuses = await asyncio.gather(
            *[check_snomed(sem, session, s) for s in all_snomeds]
        )

    results = dict(zip(all_snomeds, statuses))
    done    = total
    elapsed = time.monotonic() - t_start
    found_so_far = sum(1 for v in results.values() if v == "found")
    print(f"  {done}/{total}  found={found_so_far}  ({elapsed:.1f}s)")

    elapsed = time.monotonic() - t_start

    # ── Aggregate stats ─────────────────────────────────────────────────────────
    found_set     = {s for s, v in results.items() if v == "found"}
    not_found_set = {s for s, v in results.items() if v == "not_found"}
    error_set     = {s for s, v in results.items() if v == "error"}

    print()
    print("=" * 60)
    print(f"  Total unique SNOMEDs checked : {total}")
    print(f"  Found in KB (200)            : {len(found_set)} ({len(found_set)/total*100:.1f}%)")
    print(f"  Not in KB (404)              : {len(not_found_set)} ({len(not_found_set)/total*100:.1f}%)")
    print(f"  Errors (timeout/other)       : {len(error_set)} ({len(error_set)/total*100:.1f}%)")
    print(f"  Time                         : {elapsed:.1f}s")
    print("=" * 60)

    # ── Breakdown: by api_flag, how many SNOMEDs are found vs not ──────────────
    print()
    print("By api_flag:")
    flag_counts = defaultdict(lambda: {"total": 0, "found": 0, "not_found": 0, "error": 0})
    for snomed, flags in unique_sномeds.items():
        status = results[snomed]
        for flag in flags:
            flag_counts[flag]["total"] += 1
            flag_counts[flag][status] += 1

    for flag in sorted(flag_counts, key=lambda f: -flag_counts[f]["total"]):
        fc = flag_counts[flag]
        pct = fc["found"] / fc["total"] * 100
        print(f"  {flag:<25} total={fc['total']:<4}  found={fc['found']:<4}  "
              f"not_found={fc['not_found']:<4}  error={fc['error']:<3}  ({pct:.1f}% found)")

    # ── List not-found SNOMEDs ─────────────────────────────────────────────────
    if not_found_set:
        print()
        print(f"Not-found SNOMEDs ({len(not_found_set)}) — sample (first 30):")
        for s in sorted(not_found_set)[:30]:
            flags = ", ".join(sorted(unique_sномeds[s]))
            print(f"  {s:<15} [{flags}]")
        if len(not_found_set) > 30:
            print(f"  ... and {len(not_found_set) - 30} more")


if __name__ == "__main__":
    asyncio.run(main())
