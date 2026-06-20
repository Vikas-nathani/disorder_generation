"""
19_colloquial_name_snowstorm.py — Extended match for unmatched csv_accepted terms.

For each unmatched row from logs/colloquial_autocomplete_results.csv:
  Strategy A: try each colloquial term against /disorder/name/{term}
              accept only exact normalized match on disorder_name or disease_synonyms
  Strategy B: look up original SNOMED in Snowstorm → get PT/FSN
              then try that PT against /disorder/autocomplete and /disorder/name/
  Stop at first match across all strategies.

Output: logs/colloquial_name_snowstorm_results.csv
"""

import asyncio
import csv
import re
import unicodedata
from pathlib import Path
from urllib.parse import quote

import aiohttp

KB_API        = "http://94.136.190.149:8090"
SNOWSTORM_API = "http://94.136.190.149:8086"
CONCURRENCY   = 15
INPUT_CSV     = Path("logs/colloquial_autocomplete_results.csv")
OUTPUT_CSV    = Path("logs/colloquial_name_snowstorm_results.csv")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".,;:")
    return text


def exact_match(term_norm: str, concept: dict) -> str:
    """Return matched field name or empty string."""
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


async def snowstorm_pt(session, snomed):
    """Return (pt, fsn) strings from Snowstorm, or (None, None)."""
    url = f"{SNOWSTORM_API}/browser/MAIN/concepts/{quote(snomed, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=12)) as r:
            if r.status != 200:
                return None, None
            data = await r.json(content_type=None)
            if "error" in data:
                return None, None
            pt  = (data.get("pt")  or {}).get("term", "")
            fsn = (data.get("fsn") or {}).get("term", "")
            return pt, fsn
    except Exception:
        return None, None


# ── Per-row resolution ─────────────────────────────────────────────────────────

async def resolve_row(session, sem, row):
    term           = row["term"]
    original_snomed = row["original_snomed"]
    colloquial_raw = row["colloquial_terms"]
    colloquial_terms = [t.strip() for t in colloquial_raw.split("|") if t.strip()]

    result = {
        "term"              : term,
        "original_snomed"   : original_snomed,
        "matched"           : "NO",
        "matched_term_used" : "",
        "strategy"          : "",
        "matched_field"     : "",
        "kb_snomed"         : "",
        "kb_name"           : "",
    }

    async with sem:
        # ── Strategy A: /disorder/name/ for each colloquial term ──────────────
        for col_term in colloquial_terms:
            col_norm = normalize(col_term)
            concept = await kb_name(session, col_term)
            if concept:
                field = exact_match(col_norm, concept)
                if field:
                    result.update({
                        "matched"           : "YES",
                        "matched_term_used" : col_term,
                        "strategy"          : "A_name_api",
                        "matched_field"     : field,
                        "kb_snomed"         : concept.get("snomed_code", ""),
                        "kb_name"           : concept.get("disorder_name", ""),
                    })
                    return result

        # ── Strategy B: Snowstorm PT → autocomplete + name ────────────────────
        pt, fsn = await snowstorm_pt(session, original_snomed)

        for sw_term in filter(None, [pt, fsn]):
            sw_norm = normalize(sw_term)

            # B1: autocomplete with Snowstorm PT
            ac_results = await kb_autocomplete(session, sw_term)
            for ac in ac_results:
                ac_disorder  = normalize(ac.get("disorder_name", ""))
                ac_canonical = normalize(ac.get("canonical_name", ""))
                ac_matched   = normalize(ac.get("matched_term", ""))
                if sw_norm in (ac_disorder, ac_canonical, ac_matched):
                    matched_field = (
                        "disorder_name"  if sw_norm == ac_disorder  else
                        "canonical_name" if sw_norm == ac_canonical else
                        "matched_term"
                    )
                    result.update({
                        "matched"           : "YES",
                        "matched_term_used" : sw_term,
                        "strategy"          : "B_snowstorm_pt_autocomplete",
                        "matched_field"     : matched_field,
                        "kb_snomed"         : ac.get("snomed_code", ""),
                        "kb_name"           : ac.get("canonical_name", "") or ac.get("disorder_name", ""),
                    })
                    return result

            # B2: /disorder/name/ with Snowstorm PT
            concept = await kb_name(session, sw_term)
            if concept:
                field = exact_match(sw_norm, concept)
                if field:
                    result.update({
                        "matched"           : "YES",
                        "matched_term_used" : sw_term,
                        "strategy"          : "B_snowstorm_pt_name_api",
                        "matched_field"     : field,
                        "kb_snomed"         : concept.get("snomed_code", ""),
                        "kb_name"           : concept.get("disorder_name", ""),
                    })
                    return result

    return result


async def main():
    all_rows = list(csv.DictReader(open(INPUT_CSV)))
    unmatched = [r for r in all_rows if r["matched"] == "NO"]
    print(f"Loaded {len(unmatched)} unmatched rows from {INPUT_CSV}")

    sem       = asyncio.Semaphore(CONCURRENCY)
    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 5)

    async with aiohttp.ClientSession(connector=connector) as session:
        results = await asyncio.gather(*[
            resolve_row(session, sem, r) for r in unmatched
        ])

    matched   = [r for r in results if r["matched"] == "YES"]
    still_no  = [r for r in results if r["matched"] == "NO"]

    print()
    print("=" * 65)
    print(f"  Total unmatched processed : {len(results)}")
    print(f"  Newly matched             : {len(matched)}")
    print(f"  Still unmatched           : {len(still_no)}")
    print("=" * 65)

    if matched:
        print()
        print("Matched:")
        print("%-52s %-28s %-15s %s" % ("term", "matched_term_used", "kb_snomed", "strategy"))
        print("-" * 120)
        by_strategy = {}
        for r in matched:
            by_strategy.setdefault(r["strategy"], []).append(r)
        for strat, group in by_strategy.items():
            print(f"  [{strat}]")
            for r in group:
                print("  %-50s %-28s %-15s" % (
                    r["term"][:50], r["matched_term_used"][:27], r["kb_snomed"]
                ))

    if still_no:
        print()
        print("Still unmatched:")
        for r in still_no:
            print(f"  {r['term']}")

    fields = [
        "term", "original_snomed",
        "matched", "matched_term_used", "strategy", "matched_field",
        "kb_snomed", "kb_name",
    ]
    OUTPUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    print(f"\nResults written to: {OUTPUT_CSV}")


if __name__ == "__main__":
    asyncio.run(main())
