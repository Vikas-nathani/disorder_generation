"""
18_colloquial_autocomplete.py — Search colloquial disorder terms via KB autocomplete.

For each row in logs/snomed_colloquial_disorders.csv:
  - Parse Colloquial_Disorder_Terms (pipe-separated)
  - For each colloquial term, GET /disorder/autocomplete?q={term}
  - Accept ONLY exact normalized match against disorder_name, canonical_name, matched_term
    in the autocomplete results (no partial matching)
  - If any colloquial term matches → record kb_snomed from that result
  - Stop at first match per row

Output: logs/colloquial_autocomplete_results.csv
"""

import asyncio
import csv
import re
import unicodedata
from pathlib import Path
from urllib.parse import quote

import aiohttp

KB_API      = "http://94.136.190.149:8090"
CONCURRENCY = 20
INPUT_CSV   = Path("logs/snomed_colloquial_disorders.csv")
OUTPUT_CSV  = Path("logs/colloquial_autocomplete_results.csv")


def normalize(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace, remove trailing punctuation."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".,;:")
    return text


async def autocomplete(session: aiohttp.ClientSession, term: str) -> list[dict]:
    url = f"{KB_API}/disorder/autocomplete?q={quote(term, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=12)) as r:
            if r.status != 200:
                return []
            data = await r.json(content_type=None)
            return data.get("results", [])
    except Exception:
        return []


async def resolve_row(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    term: str,
    snomed: str,
    colloquial_raw: str,
) -> dict:
    colloquial_terms = [t.strip() for t in colloquial_raw.split("|") if t.strip()]

    result = {
        "term"              : term,
        "original_snomed"   : snomed,
        "colloquial_terms"  : colloquial_raw,
        "matched"           : "NO",
        "matched_colloquial": "",
        "matched_field"     : "",
        "kb_snomed"         : "",
        "kb_name"           : "",
    }

    async with sem:
        for col_term in colloquial_terms:
            col_norm = normalize(col_term)
            ac_results = await autocomplete(session, col_term)

            for ac in ac_results:
                ac_disorder  = normalize(ac.get("disorder_name", ""))
                ac_canonical = normalize(ac.get("canonical_name", ""))
                ac_matched   = normalize(ac.get("matched_term", ""))

                if col_norm in (ac_disorder, ac_canonical, ac_matched):
                    matched_field = (
                        "disorder_name"  if col_norm == ac_disorder  else
                        "canonical_name" if col_norm == ac_canonical else
                        "matched_term"
                    )
                    result["matched"]            = "YES"
                    result["matched_colloquial"] = col_term
                    result["matched_field"]      = matched_field
                    result["kb_snomed"]          = ac.get("snomed_code", "")
                    result["kb_name"]            = ac.get("canonical_name", "") or ac.get("disorder_name", "")
                    return result  # stop at first match

    return result


async def main():
    rows = list(csv.DictReader(open(INPUT_CSV)))
    print(f"Loaded {len(rows)} rows from {INPUT_CSV}")

    sem       = asyncio.Semaphore(CONCURRENCY)
    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 5)

    async with aiohttp.ClientSession(connector=connector) as session:
        results = await asyncio.gather(*[
            resolve_row(
                session, sem,
                r["Term"], r["SNOMED_Code"], r["Colloquial_Disorder_Terms"]
            )
            for r in rows
        ])

    matched   = [r for r in results if r["matched"] == "YES"]
    unmatched = [r for r in results if r["matched"] == "NO"]

    print()
    print("=" * 60)
    print(f"  Total rows        : {len(results)}")
    print(f"  Matched           : {len(matched)}  ({len(matched)/len(results)*100:.1f}%)")
    print(f"  Not matched       : {len(unmatched)}  ({len(unmatched)/len(results)*100:.1f}%)")
    print("=" * 60)

    if matched:
        print()
        print("Matched terms:")
        print("%-50s %-15s %-15s %s" % ("term", "orig_snomed", "kb_snomed", "matched_colloquial"))
        print("-" * 110)
        for r in matched:
            print("%-50s %-15s %-15s %s" % (
                r["term"][:50], r["original_snomed"], r["kb_snomed"], r["matched_colloquial"]
            ))

    fields = [
        "term", "original_snomed", "colloquial_terms",
        "matched", "matched_colloquial", "matched_field",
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
