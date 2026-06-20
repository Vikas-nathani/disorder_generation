"""
17_verify_disorders_3api.py — Verify 317 disorders from logs/disorders_only.csv
against 3 KB endpoints, with normalization and synonym matching.

Strategy per row (term + snomed):
  API 1: GET /disorder/snomed/{snomed}
         - If found (200): check term against disorder_name, disease_synonyms,
           search_optimization.keywords
         - If not found (404): check Snowstorm for active status + associationTargets
           then re-verify those target SNOMEDs against KB

  API 2: GET /disorder/autocomplete?q={normalized_term}
         - Accept if matched_term or disorder_name or canonical_name matches
           normalized term (case-insensitive exact)

  API 3: GET /disorder/name/{normalized_term}
         - Accept if disorder_name or disease_synonyms matches (case-insensitive)

Output: logs/disorders_3api_results.csv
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
CONCURRENCY   = 20
INPUT_CSV     = Path("logs/disorders_only.csv")
OUTPUT_CSV    = Path("logs/disorders_3api_results.csv")


# ── Normalization ──────────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace, remove trailing punctuation."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".,;:")
    return text


def term_in_fields(term_norm: str, *fields) -> bool:
    """True if normalized term matches any value in the given field lists/strings."""
    for field in fields:
        if isinstance(field, str):
            if normalize(field) == term_norm:
                return True
        elif isinstance(field, list):
            for val in field:
                if normalize(str(val)) == term_norm:
                    return True
    return False


# ── API helpers ────────────────────────────────────────────────────────────────

async def kb_snomed(session: aiohttp.ClientSession, snomed: str) -> dict | None:
    """GET /disorder/snomed/{snomed} -> result dict or None."""
    url = f"{KB_API}/disorder/snomed/{quote(snomed, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=12)) as r:
            if r.status != 200:
                return None
            data = await r.json(content_type=None)
            results = data.get("result", [])
            return results[0] if results else None
    except Exception:
        return None


async def snowstorm_concept(session: aiohttp.ClientSession, snomed: str) -> dict | None:
    """GET Snowstorm browser concept -> {active, associationTargets}."""
    url = f"{SNOWSTORM_API}/browser/MAIN/concepts/{quote(snomed, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=12)) as r:
            if r.status != 200:
                return None
            data = await r.json(content_type=None)
            if "error" in data:
                return None
            return {
                "active"            : data.get("active", False),
                "associationTargets": data.get("associationTargets", {}),
            }
    except Exception:
        return None


async def kb_autocomplete(session: aiohttp.ClientSession, term: str) -> list[dict]:
    """GET /disorder/autocomplete?q={term} -> list of result dicts."""
    url = f"{KB_API}/disorder/autocomplete?q={quote(term, safe='')}"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=12)) as r:
            if r.status != 200:
                return []
            data = await r.json(content_type=None)
            return data.get("results", [])
    except Exception:
        return []


async def kb_name(session: aiohttp.ClientSession, term: str) -> dict | None:
    """GET /disorder/name/{term} -> first result dict or None."""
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


# ── Per-row resolution ─────────────────────────────────────────────────────────

async def resolve_row(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    term: str,
    snomed: str,
    api_flag: str,
) -> dict:
    term_norm = normalize(term)

    result = {
        "term"              : term,
        "original_snomed"   : snomed,
        "api_flag"          : api_flag,
        # API 1
        "api1_status"       : "not_found",
        "api1_matched_field": "",
        "api1_snomed"       : "",
        "api1_kb_name"      : "",
        "api1_note"         : "",
        # API 2
        "api2_status"       : "not_found",
        "api2_matched_field": "",
        "api2_snomed"       : "",
        "api2_kb_name"      : "",
        # API 3
        "api3_status"       : "not_found",
        "api3_matched_field": "",
        "api3_snomed"       : "",
        "api3_kb_name"      : "",
        # Summary
        "any_match"         : "NO",
        "best_snomed"       : "",
        "best_source"       : "",
    }

    async with sem:
        # ── API 1: /disorder/snomed/{snomed} ──────────────────────────────────
        concept = await kb_snomed(session, snomed)
        if concept:
            kw       = concept.get("search_optimization", {}).get("keywords", [])
            synonyms = concept.get("disease_synonyms", [])
            dname    = concept.get("disorder_name", "")
            kb_code  = concept.get("snomed_code", snomed)

            matched_field = ""
            if term_in_fields(term_norm, dname):
                matched_field = "disorder_name"
            elif term_in_fields(term_norm, synonyms):
                matched_field = "disease_synonyms"
            elif term_in_fields(term_norm, kw):
                matched_field = "search_optimization.keywords"

            result["api1_status"]        = "matched" if matched_field else "found_no_match"
            result["api1_matched_field"] = matched_field
            result["api1_snomed"]        = kb_code
            result["api1_kb_name"]       = dname
        else:
            # Not in KB — check Snowstorm for active status + associationTargets
            sw = await snowstorm_concept(session, snomed)
            if sw:
                if sw["active"]:
                    result["api1_note"] = "active_in_snowstorm_not_in_kb"
                else:
                    assoc_snomeds = []
                    for codes in sw["associationTargets"].values():
                        assoc_snomeds.extend(codes)
                    result["api1_note"] = f"inactive;assoc={','.join(assoc_snomeds)}"

                    for assoc in assoc_snomeds:
                        assoc_concept = await kb_snomed(session, assoc)
                        if assoc_concept:
                            kw       = assoc_concept.get("search_optimization", {}).get("keywords", [])
                            synonyms = assoc_concept.get("disease_synonyms", [])
                            dname    = assoc_concept.get("disorder_name", "")
                            kb_code  = assoc_concept.get("snomed_code", assoc)

                            matched_field = ""
                            if term_in_fields(term_norm, dname):
                                matched_field = "disorder_name"
                            elif term_in_fields(term_norm, synonyms):
                                matched_field = "disease_synonyms"
                            elif term_in_fields(term_norm, kw):
                                matched_field = "search_optimization.keywords"

                            if matched_field:
                                result["api1_status"]        = "matched_via_assoc"
                                result["api1_matched_field"] = matched_field
                                result["api1_snomed"]        = kb_code
                                result["api1_kb_name"]       = dname
                                break
                            elif result["api1_status"] == "not_found":
                                result["api1_status"]  = "found_via_assoc_no_match"
                                result["api1_snomed"]  = kb_code
                                result["api1_kb_name"] = dname
            else:
                result["api1_note"] = "not_in_snowstorm"

        # ── API 2: /disorder/autocomplete?q={term} ────────────────────────────
        ac_results = await kb_autocomplete(session, term)
        for ac in ac_results:
            ac_disorder  = normalize(ac.get("disorder_name", ""))
            ac_canonical = normalize(ac.get("canonical_name", ""))
            ac_matched   = normalize(ac.get("matched_term", ""))
            if term_norm in (ac_disorder, ac_canonical, ac_matched):
                matched_field = (
                    "disorder_name"  if term_norm == ac_disorder  else
                    "canonical_name" if term_norm == ac_canonical else
                    "matched_term"
                )
                result["api2_status"]        = "matched"
                result["api2_matched_field"] = matched_field
                result["api2_snomed"]        = ac.get("snomed_code", "")
                result["api2_kb_name"]       = ac.get("canonical_name", "")
                break
        if result["api2_status"] == "not_found" and ac_results:
            result["api2_status"] = "found_no_match"

        # ── API 3: /disorder/name/{term} ──────────────────────────────────────
        name_res = await kb_name(session, term)
        if name_res:
            dname    = name_res.get("disorder_name", "")
            synonyms = name_res.get("disease_synonyms", [])
            kw       = name_res.get("search_optimization", {}).get("keywords", [])
            kb_code  = name_res.get("snomed_code", "")

            matched_field = ""
            if term_in_fields(term_norm, dname):
                matched_field = "disorder_name"
            elif term_in_fields(term_norm, synonyms):
                matched_field = "disease_synonyms"
            elif term_in_fields(term_norm, kw):
                matched_field = "search_optimization.keywords"

            result["api3_status"]        = "matched" if matched_field else "found_no_match"
            result["api3_matched_field"] = matched_field
            result["api3_snomed"]        = kb_code
            result["api3_kb_name"]       = dname

    # ── Best match summary ─────────────────────────────────────────────────────
    for status_key, snomed_key, source_label in [
        ("api1_status", "api1_snomed", "api1_snomed"),
        ("api2_status", "api2_snomed", "api2_autocomplete"),
        ("api3_status", "api3_snomed", "api3_name"),
    ]:
        if result[status_key] in ("matched", "matched_via_assoc"):
            result["any_match"]   = "YES"
            result["best_snomed"] = result[snomed_key]
            result["best_source"] = source_label
            break

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    rows = list(csv.DictReader(open(INPUT_CSV)))
    print(f"Loaded {len(rows)} rows from {INPUT_CSV}")

    sem = asyncio.Semaphore(CONCURRENCY)
    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 5)

    async with aiohttp.ClientSession(connector=connector) as session:
        results = await asyncio.gather(*[
            resolve_row(session, sem, r["term"], r["snomed"], r["api_flag"])
            for r in rows
        ])

    total     = len(results)
    a1_match  = sum(1 for r in results if r["api1_status"] in ("matched", "matched_via_assoc"))
    a2_match  = sum(1 for r in results if r["api2_status"] == "matched")
    a3_match  = sum(1 for r in results if r["api3_status"] == "matched")
    any_match = sum(1 for r in results if r["any_match"] == "YES")

    print()
    print("=" * 60)
    print(f"  Total records             : {total}")
    print(f"  API1 /snomed/    matched  : {a1_match}  ({a1_match/total*100:.1f}%)")
    print(f"  API2 /autocomplete matched: {a2_match}  ({a2_match/total*100:.1f}%)")
    print(f"  API3 /name/      matched  : {a3_match}  ({a3_match/total*100:.1f}%)")
    print(f"  Any match (union)         : {any_match}  ({any_match/total*100:.1f}%)")
    print(f"  Still unmatched           : {total - any_match}  ({(total-any_match)/total*100:.1f}%)")
    print("=" * 60)

    fields = [
        "term", "original_snomed", "api_flag",
        "api1_status", "api1_matched_field", "api1_snomed", "api1_kb_name", "api1_note",
        "api2_status", "api2_matched_field", "api2_snomed", "api2_kb_name",
        "api3_status", "api3_matched_field", "api3_snomed", "api3_kb_name",
        "any_match", "best_snomed", "best_source",
    ]
    OUTPUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    print(f"  Results written to: {OUTPUT_CSV}")


if __name__ == "__main__":
    asyncio.run(main())
