"""
20_snowstorm_text_kb_match.py — Map remaining not-in-KB terms using:

  Option 1: Search KB by Snowstorm PT of the current (possibly wrong) SNOMED
  Option 4: Search Snowstorm by term text → get correct SNOMED → check KB

  Both use exact normalized matching only (no partial).

Output: logs/snowstorm_text_kb_results.csv
DB update: api_flag='kb_verified', correct_snomed=<kb_snomed> for matches
"""

import asyncio
import csv
import os
import re
import unicodedata
from pathlib import Path
from urllib.parse import quote

import aiohttp
import asyncpg
from dotenv import load_dotenv

load_dotenv(Path(".env"), override=True)

KB_API        = "http://94.136.190.149:8090"
SNOWSTORM_API = "http://94.136.190.149:8086"
CONCURRENCY   = 15
OUTPUT_CSV    = Path("logs/snowstorm_text_kb_results.csv")


def get_db_kwargs():
    return dict(host="178.236.185.230", port=5432,
                user="postgres", password="Blumax@123",
                database="postgres")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text.rstrip(".,;:")


def exact_match_concept(term_norm: str, concept: dict) -> str:
    if normalize(concept.get("disorder_name", "")) == term_norm:
        return "disorder_name"
    for syn in concept.get("disease_synonyms") or []:
        if normalize(syn) == term_norm:
            return "disease_synonyms"
    for kw in (concept.get("search_optimization") or {}).get("keywords") or []:
        if normalize(kw) == term_norm:
            return "search_optimization.keywords"
    return ""


# ── API helpers ────────────────────────────────────────────────────────────────

async def snowstorm_pt(session, snomed):
    """Get Snowstorm PT for a SNOMED code."""
    url = f"{SNOWSTORM_API}/browser/MAIN/concepts/{quote(snomed, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=12)) as r:
            if r.status != 200:
                return None
            data = await r.json(content_type=None)
            if "error" in data:
                return None
            return (data.get("pt") or {}).get("term", "") or None
    except Exception:
        return None


async def snowstorm_search(session, term):
    """Search Snowstorm by term text, return list of (snomed, pt) for disorder/finding."""
    url = f"{SNOWSTORM_API}/browser/MAIN/concepts"
    params = {"term": term, "activeFilter": "true", "limit": 10,
              "conceptRefset": "900000000000003001"}
    try:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=12)) as r:
            if r.status != 200:
                return []
            data = await r.json(content_type=None)
            items = data.get("items", [])
            results = []
            for item in items:
                fsn = (item.get("fsn") or {}).get("term", "")
                pt  = (item.get("pt")  or {}).get("term", "")
                cid = item.get("conceptId", "")
                # prefer disorder/finding semantic tags
                if any(tag in fsn for tag in ["(disorder)", "(finding)", "(disease)"]):
                    results.append((cid, pt))
            # if no disorder/finding, fall back to all
            if not results:
                for item in items:
                    pt  = (item.get("pt")  or {}).get("term", "")
                    cid = item.get("conceptId", "")
                    results.append((cid, pt))
            return results
    except Exception:
        return []


async def kb_snomed_lookup(session, snomed):
    """Check KB by SNOMED code, return concept dict or None."""
    url = f"{KB_API}/disorder/snomed/{quote(snomed, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status != 200:
                return None
            data = await r.json(content_type=None)
            results = data.get("result", [])
            return results[0] if results else None
    except Exception:
        return None


async def kb_autocomplete(session, term):
    url = f"{KB_API}/disorder/autocomplete?q={quote(term, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=12)) as r:
            if r.status != 200:
                return []
            data = await r.json(content_type=None)
            return data.get("results", [])
    except Exception:
        return []


async def kb_name(session, term):
    url = f"{KB_API}/disorder/name/{quote(term, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=12)) as r:
            if r.status != 200:
                return None
            data = await r.json(content_type=None)
            results = data.get("result", [])
            return results[0] if results else None
    except Exception:
        return None


async def search_kb_by_term(session, search_term):
    """Try autocomplete then name API with exact normalized matching."""
    norm = normalize(search_term)

    # autocomplete
    for ac in await kb_autocomplete(session, search_term):
        ac_disorder  = normalize(ac.get("disorder_name", ""))
        ac_canonical = normalize(ac.get("canonical_name", ""))
        ac_matched   = normalize(ac.get("matched_term", ""))
        if norm in (ac_disorder, ac_canonical, ac_matched):
            field = (
                "disorder_name"  if norm == ac_disorder  else
                "canonical_name" if norm == ac_canonical else
                "matched_term"
            )
            return ac.get("snomed_code", ""), ac.get("disorder_name", ""), field

    # name API
    concept = await kb_name(session, search_term)
    if concept:
        field = exact_match_concept(norm, concept)
        if field:
            return concept.get("snomed_code", ""), concept.get("disorder_name", ""), field

    return None, None, None


# ── Per-row resolution ─────────────────────────────────────────────────────────

async def resolve(session, sem, term, snomed, api_flag):
    result = {
        "term": term, "original_snomed": snomed, "api_flag": api_flag,
        "matched": "NO", "strategy": "", "search_term_used": "",
        "matched_field": "", "kb_snomed": "", "kb_name": "",
        "snowstorm_pt": "", "snowstorm_search_snomed": "",
    }

    async with sem:
        # ── Option 1: KB search by Snowstorm PT of current SNOMED ─────────────
        pt = await snowstorm_pt(session, snomed)
        result["snowstorm_pt"] = pt or "not_in_snowstorm"

        if pt:
            kb_snomed, kb_name, field = await search_kb_by_term(session, pt)
            if kb_snomed:
                result.update({"matched": "YES", "strategy": "opt1_snowstorm_pt",
                               "search_term_used": pt, "matched_field": field,
                               "kb_snomed": kb_snomed, "kb_name": kb_name})
                return result

        # ── Option 4: Snowstorm text search by term name → KB lookup ──────────
        sw_results = await snowstorm_search(session, term)
        for sw_snomed, sw_pt in sw_results:
            result["snowstorm_search_snomed"] = sw_snomed
            # first check if this SNOMED is directly in KB
            concept = await kb_snomed_lookup(session, sw_snomed)
            if concept:
                # verify term matches something in KB concept
                norm = normalize(term)
                field = exact_match_concept(norm, concept)
                # also try with the Snowstorm PT
                if not field:
                    pt_norm = normalize(sw_pt)
                    if normalize(concept.get("disorder_name", "")) == pt_norm:
                        field = "disorder_name_via_snowstorm_pt"
                    elif any(normalize(s) == pt_norm for s in concept.get("disease_synonyms") or []):
                        field = "synonym_via_snowstorm_pt"
                if field:
                    result.update({"matched": "YES", "strategy": "opt4_snowstorm_search_snomed",
                                   "search_term_used": sw_pt, "matched_field": field,
                                   "kb_snomed": concept.get("snomed_code", sw_snomed),
                                   "kb_name": concept.get("disorder_name", "")})
                    return result

            # try KB search by Snowstorm PT of the search result
            if sw_pt and sw_pt != pt:
                kb_snomed, kb_name, field = await search_kb_by_term(session, sw_pt)
                if kb_snomed:
                    result.update({"matched": "YES", "strategy": "opt4_snowstorm_pt_kb_search",
                                   "search_term_used": sw_pt, "matched_field": field,
                                   "kb_snomed": kb_snomed, "kb_name": kb_name})
                    return result

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    pool = await asyncpg.create_pool(**get_db_kwargs())
    rows = await pool.fetch("""
        SELECT DISTINCT term, COALESCE(correct_snomed, snomed) AS snomed, api_flag
        FROM drugdb.drug_disorders
        WHERE api_flag NOT IN ('not_a_disorder')
          AND COALESCE(correct_snomed, snomed) IS NOT NULL
        ORDER BY api_flag, term
    """)

    # Filter to only not-in-KB
    sem = asyncio.Semaphore(40)
    connector = aiohttp.TCPConnector(limit=50)
    async with aiohttp.ClientSession(connector=connector) as session:
        kb_checks = await asyncio.gather(*[
            kb_snomed_lookup(session, r["snomed"]) for r in rows
        ])

    not_in_kb = [(r["term"], r["snomed"], r["api_flag"])
                 for r, found in zip(rows, kb_checks) if not found]
    print(f"Not in KB: {len(not_in_kb)} — running Option 1 + Option 4...")

    sem = asyncio.Semaphore(CONCURRENCY)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=CONCURRENCY+5)) as session:
        results = await asyncio.gather(*[
            resolve(session, sem, term, snomed, flag)
            for term, snomed, flag in not_in_kb
        ])

    matched   = [r for r in results if r["matched"] == "YES"]
    unmatched = [r for r in results if r["matched"] == "NO"]

    print()
    print("=" * 65)
    print(f"  Total processed  : {len(results)}")
    print(f"  Matched          : {len(matched)}  ({len(matched)/len(results)*100:.1f}%)")
    print(f"  Still unmatched  : {len(unmatched)}  ({len(unmatched)/len(results)*100:.1f}%)")
    print("=" * 65)

    by_strategy = {}
    for r in matched:
        by_strategy.setdefault(r["strategy"], 0)
        by_strategy[r["strategy"]] += 1
    print("\nMatched by strategy:")
    for s, c in sorted(by_strategy.items(), key=lambda x: -x[1]):
        print(f"  {s:<40} {c}")

    if matched:
        print()
        print("%-50s %-25s %-15s %-15s %s" % ("term", "api_flag", "orig_snomed", "kb_snomed", "kb_name"))
        print("-"*130)
        for r in matched:
            print("%-50s %-25s %-15s %-15s %s" % (
                r["term"][:50], r["api_flag"], r["original_snomed"],
                r["kb_snomed"], r["kb_name"][:40]))

    if unmatched:
        print(f"\nStill unmatched ({len(unmatched)}):")
        for r in unmatched:
            print(f"  [{r['api_flag']}] {r['term']}  sw_pt='{r['snowstorm_pt']}'")

    # Write CSV
    fields = ["term", "original_snomed", "api_flag", "matched", "strategy",
              "search_term_used", "matched_field", "kb_snomed", "kb_name",
              "snowstorm_pt", "snowstorm_search_snomed"]
    OUTPUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)
    print(f"\nResults written to: {OUTPUT_CSV}")

    # DB update
    if matched:
        for flag in ["snowstorm_found", "csv_accepted", "icd10_verified",
                     "snowstorm_simplified", "gemini_resolved", "snomed_code_valid"]:
            flag_matched = [
                (r["kb_snomed"], r["term"])
                for r in matched if r["api_flag"] == flag and r["kb_snomed"]
            ]
            if flag_matched:
                async with pool.acquire() as conn:
                    await conn.executemany("""
                        UPDATE drugdb.drug_disorders
                        SET api_flag       = 'kb_verified',
                            correct_snomed = $1
                        WHERE term     = $2
                          AND api_flag = $3
                    """, [(snomed, term, flag) for snomed, term in flag_matched])
                print(f"DB: {len(flag_matched)} {flag} → kb_verified")

    await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
