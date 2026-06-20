"""
05_parse_insert.py — Parse Gemini result JSONL files and insert into PostgreSQL.

Usage:
    python 05_parse_insert.py --dry-run              # parse dry_run only, print summary
    python 05_parse_insert.py --full-run             # insert all downloaded batches
    python 05_parse_insert.py --full-run --batch=batch_03  # insert specific batch
"""

import argparse
import asyncio
import io
import json
import logging
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

import asyncpg
from datetime import timezone, timedelta

import state_manager as sm

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "data" / "results"
DRY_RUN_RESULTS_DIR = RESULTS_DIR / "dry_run"
LOG_DIR = BASE_DIR / "data" / "logs"
ERRORS_FILE = BASE_DIR / "data" / "errors.jsonl"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST = timezone(timedelta(hours=5, minutes=30))


class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        import datetime
        ct = datetime.datetime.fromtimestamp(record.created, tz=IST)
        if datefmt:
            return ct.strftime(datefmt)
        return ct.strftime('%Y-%m-%d %H:%M:%S IST')


def _fmt_secs(s: float) -> str:
    s = int(s)
    if s < 60: return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60: return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m"


def _configure_logging() -> None:
    if logging.getLogger().handlers:
        return
    fmt = "%(asctime)s [%(name)s] [%(levelname)s] %(message)s"
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(ISTFormatter(fmt))
    root.addHandler(sh)
    fh = logging.FileHandler(LOG_DIR / "pipeline.log")
    fh.setLevel(logging.INFO)
    fh.setFormatter(ISTFormatter(fmt))
    root.addHandler(fh)
    dfh = logging.FileHandler(LOG_DIR / "pipeline_detailed.log")
    dfh.setLevel(logging.DEBUG)
    dfh.setFormatter(ISTFormatter(fmt))
    root.addHandler(dfh)


_configure_logging()
logger = logging.getLogger(__name__)

STAGE_INSERT = "insert"
NUM_BATCHES = 10

_ICD10_RE = re.compile(r'^[A-Za-z]\d[\dA-Za-z]{0,5}(\.[A-Za-z0-9]{1,4})?$')
_SNOMED_RE = re.compile(r'^\d{7,18}$')


def _validate_icd10(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    value = value.strip()
    if re.match(r'^\d{4}-\d{2}-\d{2}$', value):
        logger.warning("Invalid ICD-10 (date format), setting NULL: %r", value)
        return None
    if '-' in value:
        logger.warning("Invalid ICD-10 (contains hyphen, likely a range), setting NULL: %r", value)
        return None
    if len(value) <= 2:
        logger.warning("Invalid ICD-10 (1-2 chars, likely a category), setting NULL: %r", value)
        return None
    if _ICD10_RE.match(value):
        return value
    logger.warning("Invalid ICD-10 format, setting NULL: %r", value)
    return None


def _validate_snomed(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    value = str(value).strip()
    if not value.isdigit():
        logger.warning("Invalid SNOMED format (non-numeric), setting NULL: %r", value)
        return None
    if len(value) <= 6:
        logger.warning("Invalid SNOMED format (%d digits, likely hallucinated), setting NULL: %r", len(value), value)
        return None
    if _SNOMED_RE.match(value):
        return value
    logger.warning("Invalid SNOMED format, setting NULL: %r", value)
    return None


VALID_DISORDER_TYPES = {
    "psychiatric", "cardiovascular", "metabolic", "neurological",
    "renal", "hepatic", "respiratory", "endocrine", "hematologic",
    "gastrointestinal", "musculoskeletal", "immunologic", "infectious",
    "dermatologic", "oncologic", "ophthalmologic", "urologic",
    "dental", "obstetric", "neonatal", "other",
}

DISORDER_TYPE_NORMALIZE = {
    "immunological": "immunologic",
    "neurologic": "neurological",
    "hematological": "hematologic",
    "musculoskeletal disorder": "musculoskeletal",
    "gastrointestinal disorder": "gastrointestinal",
    "cardiovascular disease": "cardiovascular",
    "psychiatric disorder": "psychiatric",
    "respiratory disease": "respiratory",
    "endocrine disorder": "endocrine",
    "renal disease": "renal",
    "hepatic disease": "hepatic",
    "preventive": "prophylactic",
    "prevention": "prophylactic",
    "ophthalmic": "ophthalmologic",
    "urological": "urologic",
    "obstetrical": "obstetric",
}


def _normalize_disorder_type(value: Optional[str]) -> Optional[str]:
    if not value:
        return value
    normalized = DISORDER_TYPE_NORMALIZE.get(value, value)
    if normalized not in VALID_DISORDER_TYPES:
        return "other"
    return normalized
VALID_ORGAN_SYSTEMS = {
    "nervous_system", "cardiovascular", "kidneys", "liver", "lungs",
    "endocrine", "blood", "gastrointestinal", "musculoskeletal",
    "immune_system", "skin", "reproductive", "systemic", "eye",
    "ear", "urinary", "oral", "lymphatic", "bone", "neonatal", "other",
}
VALID_SOURCE_SECTIONS = {
    "indications_and_usage", "contraindications", "warnings", "use_in_pregnancy",
    "drug_description", "geriatric_use", "pediatric_use", "use_in_specific_populations",
    "clinical_studies", "pharmacokinetics", "mechanism_of_action", "clinical_pharmacology",
}

VALID_LINE_OF_THERAPY = {"first-line", "second-line", "third-line", "salvage", "adjunct", "unspecified"}
VALID_TREATMENT_INTENT = {"curative", "symptomatic", "palliative", "prophylactic", "suppressive", "other", "unspecified"}
VALID_TREATMENT_PHASE = {"induction", "consolidation", "maintenance", "acute_rescue", "other", "unspecified"}
VALID_REGIMEN_ROLE = {"monotherapy", "combination", "adjunctive", "bridge", "background", "other", "unspecified"}

_SOURCE_EXCERPT_SQL = """
SELECT DISTINCT ON (master_linkage_id)
    master_linkage_id::text,
    CASE
        WHEN COALESCE(
            unified_json_enriched->'openfda'->'labeling_content'->'indications_and_usage'->>'text',
            combined_clean_jsonb->'openfda'->'labeling_content'->'indications_and_usage'->>'text'
        ) IS NOT NULL
        THEN 'openfda' ELSE 'dailymed'
    END AS source,
    COALESCE(
        unified_json_enriched->'openfda'->'labeling_content'->'indications_and_usage'->>'text',
        combined_clean_jsonb->'openfda'->'labeling_content'->'indications_and_usage'->>'text',
        unified_json_enriched->'dailymed'->'labeling_content'->'indications_and_usage'->>'content',
        combined_clean_jsonb->'dailymed'->'labeling_content'->'indications_and_usage'->>'content'
    ) AS indications_and_usage,
    COALESCE(
        unified_json_enriched->'openfda'->'safety'->'contraindications'->>'text',
        combined_clean_jsonb->'openfda'->'safety'->'contraindications'->>'text',
        unified_json_enriched->'dailymed'->'safety'->'contraindications'->>'content',
        combined_clean_jsonb->'dailymed'->'safety'->'contraindications'->>'content'
    ) AS contraindications,
    COALESCE(
        unified_json_enriched->'openfda'->'safety'->'warnings_and_cautions'->>'text',
        unified_json_enriched->'openfda'->'safety'->'warnings_and_precautions'->>'text',
        unified_json_enriched->'openfda'->'safety'->'warnings'->>'text',
        combined_clean_jsonb->'openfda'->'safety'->'warnings_and_cautions'->>'text',
        combined_clean_jsonb->'openfda'->'safety'->'warnings_and_precautions'->>'text',
        combined_clean_jsonb->'openfda'->'safety'->'warnings'->>'text',
        unified_json_enriched->'dailymed'->'safety'->'warnings_and_precautions'->>'content',
        unified_json_enriched->'dailymed'->'safety'->'warnings_and_cautions'->>'content',
        unified_json_enriched->'dailymed'->'safety'->'warnings'->>'content',
        combined_clean_jsonb->'dailymed'->'safety'->'warnings_and_precautions'->>'content',
        combined_clean_jsonb->'dailymed'->'safety'->'warnings_and_cautions'->>'content',
        combined_clean_jsonb->'dailymed'->'safety'->'warnings'->>'content'
    ) AS warnings,
    COALESCE(
        unified_json_enriched->'openfda'->'population_specific'->'use_in_pregnancy'->>'text',
        combined_clean_jsonb->'openfda'->'population_specific'->'use_in_pregnancy'->>'text',
        unified_json_enriched->'dailymed'->'population_specific'->'use_in_pregnancy'->>'content',
        combined_clean_jsonb->'dailymed'->'population_specific'->'use_in_pregnancy'->>'content'
    ) AS use_in_pregnancy,
    COALESCE(
        unified_json_enriched->'openfda'->'labeling_content'->>'drug_description',
        combined_clean_jsonb->'openfda'->'labeling_content'->>'drug_description'
    ) AS drug_description,
    COALESCE(
        unified_json_enriched->'openfda'->'population_specific'->'geriatric_use'->>'text',
        combined_clean_jsonb->'openfda'->'population_specific'->'geriatric_use'->>'text',
        unified_json_enriched->'dailymed'->'population_specific'->'geriatric_use'->>'content',
        combined_clean_jsonb->'dailymed'->'population_specific'->'geriatric_use'->>'content'
    ) AS geriatric_use,
    COALESCE(
        unified_json_enriched->'openfda'->'population_specific'->'pediatric_use'->>'text',
        combined_clean_jsonb->'openfda'->'population_specific'->'pediatric_use'->>'text',
        unified_json_enriched->'dailymed'->'population_specific'->'pediatric_use'->>'content',
        combined_clean_jsonb->'dailymed'->'population_specific'->'pediatric_use'->>'content'
    ) AS pediatric_use,
    COALESCE(
        unified_json_enriched->'openfda'->'population_specific'->'use_in_specific_populations'->>'text',
        combined_clean_jsonb->'openfda'->'population_specific'->'use_in_specific_populations'->>'text'
    ) AS use_in_specific_populations,
    COALESCE(
        unified_json_enriched->'openfda'->'clinical'->'clinical_studies'->>'text',
        combined_clean_jsonb->'openfda'->'clinical'->'clinical_studies'->>'text',
        unified_json_enriched->'dailymed'->'clinical'->'clinical_studies'->>'content',
        combined_clean_jsonb->'dailymed'->'clinical'->'clinical_studies'->>'content'
    ) AS clinical_studies,
    COALESCE(
        unified_json_enriched->'openfda'->'clinical'->'pharmacokinetics'->>'text',
        combined_clean_jsonb->'openfda'->'clinical'->'pharmacokinetics'->>'text',
        unified_json_enriched->'dailymed'->'clinical'->'pharmacokinetics'->>'content',
        combined_clean_jsonb->'dailymed'->'clinical'->'pharmacokinetics'->>'content'
    ) AS pharmacokinetics,
    COALESCE(
        unified_json_enriched->'openfda'->'clinical'->'mechanism_of_action'->>'text',
        combined_clean_jsonb->'openfda'->'clinical'->'mechanism_of_action'->>'text',
        unified_json_enriched->'dailymed'->'clinical'->'mechanism_of_action'->>'content',
        combined_clean_jsonb->'dailymed'->'clinical'->'mechanism_of_action'->>'content'
    ) AS mechanism_of_action,
    COALESCE(
        unified_json_enriched->'openfda'->'clinical'->'clinical_pharmacology'->>'text',
        combined_clean_jsonb->'openfda'->'clinical'->'clinical_pharmacology'->>'text',
        unified_json_enriched->'dailymed'->'clinical'->'clinical_pharmacology'->>'content',
        combined_clean_jsonb->'dailymed'->'clinical'->'clinical_pharmacology'->>'content'
    ) AS clinical_pharmacology
FROM drugdb.drug_master_linkage_unique
WHERE master_linkage_id::text = ANY($1::text[])
ORDER BY master_linkage_id, (unified_json_enriched IS NOT NULL) DESC, LENGTH(combined_clean_jsonb::text) DESC
"""


def _validate_text_array(values, valid_set: set) -> list:
    if not values or not isinstance(values, list):
        return ["unspecified"]
    filtered = [v for v in values if isinstance(v, str) and v in valid_set]
    return filtered if filtered else ["unspecified"]



def _strip_markdown(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        start = 1 if lines[0].startswith("```") else 0
        end = -1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[start:end]).strip()
    return text


def parse_result_line(line: str) -> Optional[dict]:
    """Parse a single result JSONL line from Gemini batch output."""
    line = line.strip()
    if not line:
        return None
    try:
        obj = json.loads(line)
        custom_id = obj.get("custom_id")
        drug_name = obj.get("drug_name", "unknown")
        response_text = (
            obj.get("response", {})
            .get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        response_text = _strip_markdown(response_text)
        parsed = json.loads(response_text)
        # Handle both old object format and new array format
        if isinstance(parsed, list):
            return {
                "master_linkage_id": custom_id,
                "drug_name": drug_name,
                "disorders": parsed,
            }
        # Old format: {"master_linkage_id": ..., "drug_name": ..., "disorders": [...]}
        return parsed
    except Exception as exc:
        with open(ERRORS_FILE, "a") as ef:
            ef.write(json.dumps({"error": str(exc), "line": line[:200]}) + "\n")
        return None


def parse_result_file(path: Path) -> list[dict]:
    """Parse all lines in a result JSONL file. Returns list of valid parsed records."""
    results = []
    with path.open("r", encoding="utf-8") as fh:
        lines = fh.readlines()

    with multiprocessing.Pool() as pool:
        parsed_list = pool.map(parse_result_line, lines)

    for parsed in parsed_list:
        if parsed is None:
            continue
        master_linkage_id = parsed.get("master_linkage_id")
        drug_name = parsed.get("drug_name", "unknown")
        disorders = parsed.get("disorders", [])
        if not master_linkage_id or not isinstance(disorders, list):
            continue

        validated_disorders = []
        for d in disorders:
            if not isinstance(d, dict):
                continue
            term = d.get("term", "").strip()
            if not term:
                continue
            disorder_type = _normalize_disorder_type(d.get("disorder_type"))
            organ_system = d.get("organ_system")
            source_section = d.get("source_section") or (
                d.get("source_sections", [None])[0] if d.get("source_sections") else None
            )
            icd10 = _validate_icd10(d.get("icd10"))
            icd11 = d.get("icd11") or None
            snomed = _validate_snomed(d.get("snomed"))

            if organ_system not in VALID_ORGAN_SYSTEMS:
                organ_system = None
            if source_section not in VALID_SOURCE_SECTIONS:
                source_section = None

            line_of_therapy = _validate_text_array(d.get("line_of_therapy"), VALID_LINE_OF_THERAPY)
            treatment_intent = _validate_text_array(d.get("treatment_intent"), VALID_TREATMENT_INTENT)
            treatment_phase = _validate_text_array(d.get("treatment_phase"), VALID_TREATMENT_PHASE)
            regimen_role = _validate_text_array(d.get("regimen_role"), VALID_REGIMEN_ROLE)

            validated_disorders.append({
                "term": term,
                "icd10": icd10,
                "icd11": icd11,
                "snomed": snomed,
                "disorder_type": disorder_type,
                "organ_system": organ_system,
                "source_section": source_section,
                "line_of_therapy": line_of_therapy,
                "treatment_intent": treatment_intent,
                "treatment_phase": treatment_phase,
                "regimen_role": regimen_role,
            })

        results.append({
            "master_linkage_id": master_linkage_id,
            "drug_name": drug_name,
            "disorders": validated_disorders,
        })

    return results


async def insert_batch(records: list[dict], db_url: str) -> tuple[int, int, int]:
    """Insert parsed records using asyncpg.

    Returns (disorders_inserted, sources_inserted, sources_with_excerpt).
    """
    conn = await asyncpg.connect(db_url)
    disorders_inserted = 0
    sources_inserted = 0
    sources_with_excerpt = 0

    try:
        async with conn.transaction():
            _sec_pri = {
                "indications_and_usage": 0, "contraindications": 1, "warnings": 2,
                "use_in_pregnancy": 3, "geriatric_use": 4, "pediatric_use": 5,
                "use_in_specific_populations": 6, "drug_description": 7,
                "clinical_studies": 8, "mechanism_of_action": 9,
                "clinical_pharmacology": 10, "pharmacokinetics": 11,
            }
            disorder_rows = []
            disorder_source_map: dict = {}  # (mlid, term) -> source_section
            _seen: dict = {}  # (mlid, term) -> index in disorder_rows
            for rec in records:
                mlid = rec["master_linkage_id"]
                for d in rec["disorders"]:
                    key = (mlid, d["term"])
                    row = (
                        mlid,
                        d["term"],
                        d.get("icd10"),
                        d.get("icd11"),
                        d.get("snomed"),
                        d.get("disorder_type"),
                        d.get("organ_system"),
                        d.get("source_section"),
                        d.get("line_of_therapy", ["unspecified"]),
                        d.get("treatment_intent", ["unspecified"]),
                        d.get("treatment_phase", ["unspecified"]),
                        d.get("regimen_role", ["unspecified"]),
                    )
                    if key not in _seen:
                        _seen[key] = len(disorder_rows)
                        disorder_rows.append(row)
                        disorder_source_map[key] = d.get("source_section")
                    else:
                        idx = _seen[key]
                        existing_pri = _sec_pri.get(disorder_rows[idx][6], 99)
                        new_pri = _sec_pri.get(d.get("source_section"), 99)
                        if new_pri < existing_pri:
                            disorder_rows[idx] = row
                            disorder_source_map[key] = d.get("source_section")

            # Fetch source text from DB for this batch
            mlids = list({rec["master_linkage_id"] for rec in records})
            src_rows_db = await conn.fetch(_SOURCE_EXCERPT_SQL, mlids)
            source_lookup: dict = {}
            for r in src_rows_db:
                source_lookup[r["master_linkage_id"]] = {
                    "source":                    r["source"] or "unknown",
                    "indications_and_usage":     r["indications_and_usage"],
                    "contraindications":         r["contraindications"],
                    "warnings":                  r["warnings"],
                    "use_in_pregnancy":          r["use_in_pregnancy"],
                    "drug_description":          r["drug_description"],
                    "geriatric_use":             r["geriatric_use"],
                    "pediatric_use":             r["pediatric_use"],
                    "use_in_specific_populations": r["use_in_specific_populations"],
                    "clinical_studies":          r["clinical_studies"],
                    "pharmacokinetics":          r["pharmacokinetics"],
                    "mechanism_of_action":       r["mechanism_of_action"],
                    "clinical_pharmacology":     r["clinical_pharmacology"],
                }

            await conn.execute("""
                CREATE TEMP TABLE tmp_disorders (
                    master_linkage_id UUID,
                    term TEXT,
                    icd10 TEXT,
                    icd11 TEXT,
                    snomed TEXT,
                    disorder_type TEXT,
                    organ_system TEXT,
                    source_section TEXT,
                    line_of_therapy TEXT[],
                    treatment_intent TEXT[],
                    treatment_phase TEXT[],
                    regimen_role TEXT[]
                ) ON COMMIT DROP
            """)

            await conn.copy_records_to_table(
                "tmp_disorders",
                records=disorder_rows,
                columns=[
                    "master_linkage_id", "term", "icd10", "icd11", "snomed",
                    "disorder_type", "organ_system", "source_section",
                    "line_of_therapy", "treatment_intent", "treatment_phase", "regimen_role",
                ],
                schema_name=None,
            )

            returned_rows = await conn.fetch("""
                INSERT INTO drugdb.drug_disorders
                    (master_linkage_id, term, icd10, icd11, snomed, disorder_type, organ_system,
                     source_section, line_of_therapy, treatment_intent, treatment_phase, regimen_role)
                SELECT master_linkage_id::uuid, term, icd10, icd11, snomed, disorder_type, organ_system,
                       source_section, line_of_therapy, treatment_intent, treatment_phase, regimen_role
                FROM tmp_disorders
                ON CONFLICT (master_linkage_id, term) DO UPDATE SET
                    icd10            = EXCLUDED.icd10,
                    icd11            = EXCLUDED.icd11,
                    snomed           = EXCLUDED.snomed,
                    disorder_type    = EXCLUDED.disorder_type,
                    organ_system     = EXCLUDED.organ_system,
                    source_section   = EXCLUDED.source_section,
                    line_of_therapy  = EXCLUDED.line_of_therapy,
                    treatment_intent = EXCLUDED.treatment_intent,
                    treatment_phase  = EXCLUDED.treatment_phase,
                    regimen_role     = EXCLUDED.regimen_role
                RETURNING id, master_linkage_id, term
            """)
            disorders_inserted = len(returned_rows)

            # Build source rows using disorder IDs from RETURNING
            source_rows = []
            for row in returned_rows:
                disorder_id = row["id"]
                mlid = str(row["master_linkage_id"])
                term = row["term"]
                source_section = disorder_source_map.get((mlid, term))
                if not source_section:
                    continue
                src_data = source_lookup.get(mlid, {})
                source_text = src_data.get(source_section)
                source_name = src_data.get("source", "unknown")
                source_rows.append((disorder_id, source_section, source_name, source_text))

            sources_with_excerpt = sum(1 for r in source_rows if r[3] is not None)

            if source_rows:
                await conn.execute("""
                    CREATE TEMP TABLE tmp_sources (
                        disorder_id     INTEGER,
                        source_section  TEXT,
                        source          TEXT,
                        source_excerpt  TEXT
                    ) ON COMMIT DROP
                """)
                await conn.copy_records_to_table(
                    "tmp_sources",
                    records=source_rows,
                    columns=["disorder_id", "source_section", "source", "source_excerpt"],
                    schema_name=None,
                )
                src_result = await conn.execute("""
                    INSERT INTO drugdb.drug_disorder_sources
                        (disorder_id, source_section, source, source_excerpt)
                    SELECT disorder_id, source_section, source, source_excerpt
                    FROM tmp_sources
                    ON CONFLICT (disorder_id, source_section) DO UPDATE SET
                        source_excerpt = EXCLUDED.source_excerpt
                    WHERE drug_disorder_sources.source_excerpt IS NULL
                """)
                sources_inserted = int(src_result.split()[-1])

    finally:
        await conn.close()

    return disorders_inserted, sources_inserted, sources_with_excerpt


def print_dry_run_summary(all_records: list[dict]) -> None:
    total_disorders = sum(len(r["disorders"]) for r in all_records)
    print("\n" + "=" * 60)
    print("DRY RUN PARSE SUMMARY")
    print("=" * 60)
    print(f"Total records parsed     : {len(all_records)}")
    print(f"Total disorders extracted : {total_disorders}")
    if all_records:
        print(f"Avg disorders / drug     : {total_disorders / len(all_records):.1f}")

    type_counts: dict = {}
    sample_terms = []
    for rec in all_records:
        for d in rec["disorders"]:
            t = d.get("disorder_type", "unknown")
            type_counts[t] = type_counts.get(t, 0) + 1
            if len(sample_terms) < 10:
                sample_terms.append(f"  [{t}] {d['term']} ({rec['drug_name']})")

    print("\nDisorder type breakdown:")
    for t, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {t:<22} {cnt}")

    print("\nSample 10 extracted disorders:")
    for line in sample_terms:
        print(line)
    print("=" * 60)
    print("\nResults look correct? Run with --full-run to insert into the database.")


async def process_batch_full(record_id: str, result_path: Path) -> None:
    if sm.is_done(STAGE_INSERT, record_id):
        logger.info("Batch %s already inserted — skipping.", record_id)
        return
    if not result_path.exists():
        logger.warning("Result file not found: %s — skipping.", result_path)
        return

    db_url = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
    if "://" in db_url:
        _s, _r = db_url.split("://", 1)
        db_url = f"{_s.split('+')[0]}://{_r}"
    sm.mark_started(STAGE_INSERT, record_id)
    try:
        logger.info("Parsing %s...", result_path)
        t_parse = time.time()
        records = parse_result_file(result_path)
        total_disorders = sum(len(r["disorders"]) for r in records)
        logger.info(
            "[05_insert] Parsed %d records in %s | disorders: %d | errors tracked in data/errors.jsonl",
            len(records), _fmt_secs(time.time() - t_parse), total_disorders,
        )

        t_ins = time.time()
        d_ins, s_ins, s_fill = await insert_batch(records, db_url)
        icd10_valid = sum(1 for r in records for d in r["disorders"] if d.get("icd10"))
        snomed_valid = sum(1 for r in records for d in r["disorders"] if d.get("snomed"))
        SEP = "═" * 44
        logger.info(SEP)
        logger.info("INSERT COMPLETE — %s", record_id)
        logger.info(SEP)
        logger.info("Records processed : %d", len(records))
        logger.info("Disorders inserted: %d", d_ins)
        logger.info("Sources inserted  : %d", s_ins)
        fill_pct = 100 * s_fill / s_ins if s_ins else 0
        logger.info("Excerpt fill rate : %.1f%% (%d/%d with text)", fill_pct, s_fill, s_ins)
        logger.info("ICD-10 valid      : %d/%d (%.1f%%)", icd10_valid, total_disorders, 100 * icd10_valid / total_disorders if total_disorders else 0)
        logger.info("SNOMED valid      : %d/%d (%.1f%%)", snomed_valid, total_disorders, 100 * snomed_valid / total_disorders if total_disorders else 0)
        lot_specified = sum(1 for r in records for d in r["disorders"] if d.get("line_of_therapy", ["unspecified"]) != ["unspecified"])
        ti_specified  = sum(1 for r in records for d in r["disorders"] if d.get("treatment_intent", ["unspecified"]) != ["unspecified"])
        tp_specified  = sum(1 for r in records for d in r["disorders"] if d.get("treatment_phase", ["unspecified"]) != ["unspecified"])
        rr_specified  = sum(1 for r in records for d in r["disorders"] if d.get("regimen_role", ["unspecified"]) != ["unspecified"])
        td = total_disorders or 1
        logger.info("line_of_therapy   : %d/%d non-unspecified (%.1f%%)", lot_specified, td, 100 * lot_specified / td)
        logger.info("treatment_intent  : %d/%d non-unspecified (%.1f%%)", ti_specified, td, 100 * ti_specified / td)
        logger.info("treatment_phase   : %d/%d non-unspecified (%.1f%%)", tp_specified, td, 100 * tp_specified / td)
        logger.info("regimen_role      : %d/%d non-unspecified (%.1f%%)", rr_specified, td, 100 * rr_specified / td)
        logger.info("Insert time       : %s", _fmt_secs(time.time() - t_ins))
        logger.info(SEP)
        sm.mark_done(STAGE_INSERT, record_id, metadata={"disorders_inserted": d_ins, "sources_inserted": s_ins})
    except Exception as exc:
        sm.mark_failed(STAGE_INSERT, record_id, str(exc))
        logger.error("Batch %s insert failed: %s", record_id, exc, exc_info=True)


async def run_full(specific_batch: Optional[str], result_file_override: Optional[str] = None) -> None:
    if specific_batch:
        batch_ids = [specific_batch]
    else:
        batch_ids = [f"batch_{i:02d}" for i in range(1, NUM_BATCHES + 1)]
        batch_ids = [
            rid for rid in batch_ids
            if sm.is_done("download", rid) and not sm.is_done(STAGE_INSERT, rid)
        ]

    if not batch_ids:
        logger.info("No batches ready for insertion.")
        return

    tasks = []
    for record_id in batch_ids:
        if result_file_override:
            result_path = Path(result_file_override)
        elif record_id.startswith("dry_run"):
            result_path = DRY_RUN_RESULTS_DIR / f"results_{record_id}.jsonl"
        else:
            # Support both naming conventions
            candidate_a = RESULTS_DIR / f"{record_id}_results.jsonl"
            candidate_b = RESULTS_DIR / f"results_{record_id}.jsonl"
            result_path = candidate_a if candidate_a.exists() else candidate_b
        tasks.append(process_batch_full(record_id, result_path))

    await asyncio.gather(*tasks)
    logger.info("All inserts complete.")


def run_dry() -> None:
    result_path = DRY_RUN_RESULTS_DIR / "results_dry_run_batch_01.jsonl"
    if not result_path.exists():
        logger.error("Dry run results not found: %s — run 04_download_results.py --dry-run first.", result_path)
        sys.exit(1)
    records = parse_result_file(result_path)
    print_dry_run_summary(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="05_parse_insert — parse Gemini results and insert into DB")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--full-run", action="store_true")
    parser.add_argument("--batch", default=None, help="Process a specific batch record_id only")
    parser.add_argument("--result-file", default=None, help="Override result file path (for orchestrator use)")
    args = parser.parse_args()

    if args.dry_run:
        run_dry()
    else:
        asyncio.run(run_full(args.batch, result_file_override=args.result_file))


if __name__ == "__main__":
    main()
