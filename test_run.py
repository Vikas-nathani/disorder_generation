"""
test_run.py — Test disorder extraction on N records using Gemini standard API.

Results are inserted into the real drug_disorders table
so the full pipeline skips those records automatically.

Usage:
    python test_run.py                        # 100 records
    python test_run.py --records 50           # 50 records
    python test_run.py --records 10 --no-insert  # no DB write
    python test_run.py --reset                # clear state + results file
"""

import argparse
import asyncio
import datetime
import importlib.util
import json
import logging
import os
import sys
import time
from datetime import timezone, timedelta
from pathlib import Path
from typing import Optional

import asyncpg
from google import genai
from google.genai import types
import pandas as pd
import psycopg2
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths + logging (set up BEFORE importing other modules so basicConfig
# calls inside those modules are no-ops)
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent
RESULTS_FILE = BASE_DIR / "data" / "results" / "test_run_results.jsonl"
DRY_VERIFY_RESULTS_FILE = BASE_DIR / "data" / "results" / "dry_run" / "dry_verify_results.jsonl"
ERRORS_FILE = BASE_DIR / "data" / "errors_test_run.jsonl"
LOG_DIR = BASE_DIR / "data" / "logs"
PARQUET_PATH = BASE_DIR / "data" / "records" / "records.parquet"

LOG_DIR.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data" / "results").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data" / "results" / "dry_run").mkdir(parents=True, exist_ok=True)

def _fmt_secs(s: float) -> str:
    s = int(s)
    if s < 60: return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60: return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m"


IST = timezone(timedelta(hours=5, minutes=30))


class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        import datetime
        ct = datetime.datetime.fromtimestamp(record.created, tz=IST)
        if datefmt:
            return ct.strftime(datefmt)
        return ct.strftime('%Y-%m-%d %H:%M:%S IST')


def _configure_logging() -> None:
    fmt = "%(asctime)s [%(name)s] [%(levelname)s] %(message)s"
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()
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

load_dotenv(BASE_DIR / ".env", override=True)

STAGE = "test_run"

# ---------------------------------------------------------------------------
# Import from existing pipeline files (importlib needed for numeric prefixes)
# ---------------------------------------------------------------------------

def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_prepare = _load_module("prepare_batches", BASE_DIR / "02_prepare_batches.py")
SYSTEM_PROMPT = _prepare.SYSTEM_PROMPT

_pi = _load_module("parse_insert", BASE_DIR / "05_parse_insert.py")
_validate_icd10 = _pi._validate_icd10
_validate_snomed = _pi._validate_snomed
_normalize_disorder_type = _pi._normalize_disorder_type
VALID_DISORDER_TYPES = _pi.VALID_DISORDER_TYPES
VALID_ORGAN_SYSTEMS = _pi.VALID_ORGAN_SYSTEMS
VALID_SOURCE_SECTIONS = _pi.VALID_SOURCE_SECTIONS
VALID_LINE_OF_THERAPY = _pi.VALID_LINE_OF_THERAPY
VALID_TREATMENT_INTENT = _pi.VALID_TREATMENT_INTENT
VALID_TREATMENT_PHASE = _pi.VALID_TREATMENT_PHASE
VALID_REGIMEN_ROLE = _pi.VALID_REGIMEN_ROLE
_validate_text_array = _pi._validate_text_array

import re as _re

_NON_DISORDER_PATTERNS = [
    _re.compile(r'^pregnancy$', _re.IGNORECASE),
    _re.compile(r'^pregnant', _re.IGNORECASE),
    _re.compile(r'^lactation$', _re.IGNORECASE),
    _re.compile(r'^breastfeeding', _re.IGNORECASE),
    _re.compile(r'^breast.feeding', _re.IGNORECASE),
    _re.compile(r'^nursing\s+mothers?', _re.IGNORECASE),
    _re.compile(r'^(pediatric|geriatric|elderly|infant|neonatal)\s+(patients?|use|population)', _re.IGNORECASE),
    _re.compile(r'^(infants?|children|adolescents?|neonates?)$', _re.IGNORECASE),
    _re.compile(r'^fetal\s+(harm|toxicity|death)', _re.IGNORECASE),
    _re.compile(r'^embryo.fetal\s+toxicity', _re.IGNORECASE),
    _re.compile(r'^(birth\s+defects?|teratogenicity|embryotoxicity)$', _re.IGNORECASE),
    _re.compile(r'^hypersensitivity$', _re.IGNORECASE),
    _re.compile(r'^allergic\s+reaction$', _re.IGNORECASE),
    _re.compile(r'^drug\s+interactions?$', _re.IGNORECASE),
    _re.compile(r'^cyp\d+', _re.IGNORECASE),
    _re.compile(r'^(surgery|anesthesia)$', _re.IGNORECASE),
]


def _is_non_disorder_term(term: str) -> bool:
    for pat in _NON_DISORDER_PATTERNS:
        if pat.match(term.strip()):
            return True
    return False

import state_manager as sm  # noqa: E402 (imported after sys.path is ready)

# ---------------------------------------------------------------------------
# SQL for reading records when parquet is unavailable
# ---------------------------------------------------------------------------

_READ_SQL = """
SELECT DISTINCT ON (master_linkage_id)
    master_linkage_id::text,
    COALESCE(
        generic_name,
        unified_json_enriched->'openfda'->'drug_info'->>'generic_name',
        combined_clean_jsonb->'openfda'->'drug_info'->>'generic_name',
        unified_json_enriched->'openfda'->'drug_info'->>'brand_name',
        combined_clean_jsonb->'openfda'->'drug_info'->>'brand_name',
        unified_json_enriched->'dailymed'->'drug_info'->'products'->0->>'generic_name',
        combined_clean_jsonb->'dailymed'->'drug_info'->'products'->0->>'generic_name',
        unified_json_enriched->'dailymed'->'drug_info'->'products'->0->>'brand_name',
        combined_clean_jsonb->'dailymed'->'drug_info'->'products'->0->>'brand_name',
        'unknown'
    ) AS drug_name,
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
    ) AS indications,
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
WHERE
    COALESCE(
        unified_json_enriched->'openfda'->'labeling_content'->'indications_and_usage'->>'text',
        combined_clean_jsonb->'openfda'->'labeling_content'->'indications_and_usage'->>'text',
        unified_json_enriched->'dailymed'->'labeling_content'->'indications_and_usage'->>'content',
        combined_clean_jsonb->'dailymed'->'labeling_content'->'indications_and_usage'->>'content'
    ) IS NOT NULL
ORDER BY master_linkage_id, (unified_json_enriched IS NOT NULL) DESC, LENGTH(combined_clean_jsonb::text) DESC
LIMIT %s
"""

# ---------------------------------------------------------------------------
# Record loading
# ---------------------------------------------------------------------------

def _db_url() -> str:
    return os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")


def load_records(num_records: int) -> list[dict]:
    """Load records from parquet (random sample) or DB if parquet is missing."""
    if PARQUET_PATH.exists():
        logger.info("Loading records from %s", PARQUET_PATH)
        df = pd.read_parquet(PARQUET_PATH)
        df = df[df["indications"].notna()]
        n = min(num_records, len(df))
        return df.sample(n=n, random_state=None).to_dict(orient="records")

    logger.info("Parquet not found — reading %d records directly from DB (ORDER BY RANDOM)...", num_records)
    conn = psycopg2.connect(_db_url())
    cur = conn.cursor()
    cur.execute(_READ_SQL, (num_records,))
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, row)) for row in cur.fetchall()]
    cur.close()
    conn.close()
    logger.info("Loaded %d records from DB.", len(rows))
    return rows


def _get_done_ids() -> set[str]:
    """Return set of master_linkage_ids already fully processed (stage=test_run, status=done)."""
    try:
        conn = psycopg2.connect(_db_url())
        cur = conn.cursor()
        cur.execute(
            "SELECT record_id FROM drugdb.pipeline_state WHERE stage=%s AND status='done'",
            (STAGE,),
        )
        ids = {row[0] for row in cur.fetchall()}
        cur.close()
        conn.close()
        return ids
    except Exception as exc:
        logger.warning("Could not load done_ids from pipeline_state: %s", exc)
        return set()


# ---------------------------------------------------------------------------
# Payload builder (same logic as 02_prepare_batches.py)
# ---------------------------------------------------------------------------

def _build_user_payload(row: dict) -> str:
    section_labels = {
        "indications_and_usage":       ("INDICATIONS AND USAGE",          "indications"),
        "contraindications":           ("CONTRAINDICATIONS",               "contraindications"),
        "warnings":                    ("WARNINGS",                        "warnings"),
        "use_in_pregnancy":            ("USE IN PREGNANCY",                "use_in_pregnancy"),
        "drug_description":            ("DESCRIPTION",                     "drug_description"),
        "geriatric_use":               ("GERIATRIC USE",                   "geriatric_use"),
        "pediatric_use":               ("PEDIATRIC USE",                   "pediatric_use"),
        "use_in_specific_populations": ("USE IN SPECIFIC POPULATIONS",     "use_in_specific_populations"),
        "clinical_studies":            ("CLINICAL STUDIES",                "clinical_studies"),
        "pharmacokinetics":            ("PHARMACOKINETICS",                "pharmacokinetics"),
        "mechanism_of_action":         ("MECHANISM OF ACTION",             "mechanism_of_action"),
        "clinical_pharmacology":       ("CLINICAL PHARMACOLOGY",           "clinical_pharmacology"),
    }
    sections_block = ""
    for key, (label, col) in section_labels.items():
        val = row.get(col)
        if val is not None and str(val).strip():
            sections_block += f"{label}:\n{str(val)}\n\n"
    drug_name = row.get("drug_name", "unknown")
    return (
        f"Drug: {drug_name}\n\n{sections_block}"
        "Extract all clinical disorders and diagnoses. Return a JSON array.\n"
        "Remember: exclude pregnancy itself, age groups, vague outcomes, and "
        "non-disorder terms. Only real named clinical conditions."
    )


# ---------------------------------------------------------------------------
# Gemini standard API
# ---------------------------------------------------------------------------

def _build_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("GEMINI_API_KEY not set.")
        sys.exit(1)
    return genai.Client(api_key=api_key)


async def _call_with_retry(
    client: genai.Client,
    payload: str,
    record_id: str,
    semaphore: asyncio.Semaphore,
    drug_name: str = "",
    cache_name: str = "",
) -> Optional[str]:
    """Call Gemini standard API with rate-limit retry. Returns response text or None."""
    async with semaphore:
        for attempt in range(1, 4):
            try:
                if cache_name:
                    gen_config = types.GenerateContentConfig(
                        cached_content=cache_name,
                        response_mime_type="application/json",
                        temperature=0.1,
                    )
                else:
                    gen_config = types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        temperature=0.1,
                    )
                response = await asyncio.to_thread(
                    client.models.generate_content,
                    model="gemini-2.5-flash-lite",
                    contents=payload,
                    config=gen_config,
                )
                logger.debug(
                    "[Gemini cache] drug=%s | cache_active=%s | prompt_tokens=%s | cached_tokens=%s | output_tokens=%s",
                    drug_name,
                    bool(cache_name),
                    getattr(response.usage_metadata, 'prompt_token_count', 'N/A'),
                    getattr(response.usage_metadata, 'cached_content_token_count', None) or 0,
                    getattr(response.usage_metadata, 'candidates_token_count', 'N/A'),
                )
                return response.text
            except Exception as exc:
                err = str(exc)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    logger.warning(
                        "Rate limit for %s (attempt %d/3) — waiting 60s", record_id, attempt
                    )
                    await asyncio.sleep(60)
                elif attempt < 3:
                    wait = 2 ** attempt
                    logger.warning(
                        "Gemini error for %s (attempt %d/3): %s — retry in %ds",
                        record_id, attempt, exc, wait,
                    )
                    await asyncio.sleep(wait)
                else:
                    logger.error("Gemini failed for %s after 3 attempts: %s", record_id, exc)
                    return None
    return None


def _load_saved_results() -> dict[str, dict]:
    """Return {master_linkage_id: raw_result_obj} for all lines in the results file."""
    if not RESULTS_FILE.exists():
        return {}
    saved: dict = {}
    with RESULTS_FILE.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                saved[obj["custom_id"]] = obj
            except Exception:
                pass
    return saved


def _append_to_results_file(custom_id: str, response_text: str, drug_name: str = "unknown") -> None:
    """Append one result line in batch-compatible JSONL format."""
    line = json.dumps(
        {
            "custom_id": custom_id,
            "drug_name": drug_name,
            "response": {
                "candidates": [
                    {"content": {"parts": [{"text": response_text}]}}
                ]
            },
        },
        ensure_ascii=False,
    )
    with RESULTS_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ---------------------------------------------------------------------------
# Phase 1 — call Gemini, save to results file
# ---------------------------------------------------------------------------

async def phase1_call_gemini(
    records: list[dict],
    already_saved: dict,
    done_ids: set,
) -> dict:
    """Call Gemini for records not yet cached. Returns phase stats dict."""
    to_send = [
        r for r in records
        if r["master_linkage_id"] not in done_ids
        and r["master_linkage_id"] not in already_saved
    ]

    phase_stats: dict = {
        "total": len(to_send),
        "completed": 0,
        "failed": 0,
        "rate_limit_hits": 0,
        "record_timings": [],
        "elapsed": 0.0,
    }

    if not to_send:
        logger.info("All records already have Gemini responses — no API calls needed.")
        return phase_stats

    logger.info("Calling Gemini API for %d records (max 10 concurrent)...", len(to_send))
    client = _build_client()
    semaphore = asyncio.Semaphore(10)
    batch_size = 10
    phase_start = time.time()

    for batch_start in range(0, len(to_send), batch_size):
        batch = to_send[batch_start : batch_start + batch_size]

        async def process_one(row: dict) -> None:
            mid = row["master_linkage_id"]
            drug = row.get("drug_name", "unknown")
            payload = _build_user_payload(row)
            t0 = time.time()
            text = await _call_with_retry(client, payload, mid, semaphore, drug_name=drug)
            elapsed = time.time() - t0

            if text is not None:
                logger.debug(
                    "[Phase 1] %s | response_time=%.1fs | status=received | raw_len=%d chars",
                    drug, elapsed, len(text),
                )
                phase_stats["record_timings"].append((drug, elapsed))
                phase_stats["completed"] += 1
                _append_to_results_file(mid, text, drug_name=drug)
            else:
                phase_stats["failed"] += 1
                with ERRORS_FILE.open("a") as ef:
                    ef.write(json.dumps({"error": "gemini_failed", "record_id": mid}) + "\n")

        await asyncio.gather(*[process_one(r) for r in batch])

        done_count = phase_stats["completed"] + phase_stats["failed"]
        overall_elapsed = time.time() - phase_start
        avg_per = overall_elapsed / done_count if done_count else 0
        remaining = len(to_send) - done_count
        eta = avg_per * remaining
        logger.info(
            "[Phase 1] %d/%d (%d%%) | elapsed: %s | ETA: ~%s | avg: %.1fs/record",
            done_count, len(to_send),
            100 * done_count // len(to_send) if to_send else 0,
            _fmt_secs(overall_elapsed), _fmt_secs(eta), avg_per,
        )

        if batch_start + batch_size < len(to_send):
            await asyncio.sleep(0.5)

    phase_stats["elapsed"] = time.time() - phase_start
    timings = phase_stats["record_timings"]
    SEP = "═" * 44
    logger.info(SEP)
    logger.info("PHASE 1 COMPLETE — Gemini API calls")
    logger.info(SEP)
    logger.info("Records processed : %d", phase_stats["completed"])
    logger.info("Failed records    : %d", phase_stats["failed"])
    logger.info("Rate limit hits   : %d", phase_stats["rate_limit_hits"])
    logger.info("Total time        : %s", _fmt_secs(phase_stats["elapsed"]))
    if timings:
        avg_t = sum(t for _, t in timings) / len(timings)
        fastest = min(timings, key=lambda x: x[1])
        slowest = max(timings, key=lambda x: x[1])
        logger.info("Avg time/record   : %.2fs", avg_t)
        logger.info("Fastest record    : %.1fs (%s)", fastest[1], fastest[0])
        logger.info("Slowest record    : %.1fs (%s)", slowest[1], slowest[0])
    logger.info(SEP)

    return phase_stats


# ---------------------------------------------------------------------------
# Phase 2 — parse and validate results
# ---------------------------------------------------------------------------

def _strip_md(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        start = 1 if lines[0].startswith("```") else 0
        end = -1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[start:end]).strip()
    return text


def _parse_result_obj(obj: dict) -> Optional[dict]:
    """Parse a saved result object. Writes parse errors to errors_test_run.jsonl."""
    try:
        text = (
            obj.get("response", {})
            .get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        parsed = json.loads(_strip_md(text))
        custom_id = obj.get("custom_id")
        drug_name = obj.get("drug_name", "unknown")
        if isinstance(parsed, list):
            return {
                "master_linkage_id": custom_id,
                "drug_name": drug_name,
                "disorders": parsed,
            }
        return parsed
    except Exception as exc:
        with ERRORS_FILE.open("a") as ef:
            ef.write(
                json.dumps({"error": str(exc), "custom_id": obj.get("custom_id", "?")}) + "\n"
            )
        return None


def phase2_parse_validate(
    saved: dict,
    target_ids: set,
    done_ids: set,
) -> tuple[list[dict], dict]:
    """Parse and validate saved results for target_ids minus done_ids.

    Returns (records, stats).
    """
    stats = {
        "parse_errors": 0,
        "invalid_icd10": 0,
        "invalid_snomed": 0,
        "invalid_disorder_type": 0,
        "invalid_organ_system": 0,
        "non_disorder_count": 0,
    }
    records: list[dict] = []

    for mid, obj in saved.items():
        if mid not in target_ids or mid in done_ids:
            continue

        parsed = _parse_result_obj(obj)
        if parsed is None:
            stats["parse_errors"] += 1
            continue

        master_linkage_id = parsed.get("master_linkage_id") or mid
        drug_name = parsed.get("drug_name", "unknown")
        disorders_raw = parsed.get("disorders", [])
        if not isinstance(disorders_raw, list):
            stats["parse_errors"] += 1
            continue

        validated: list[dict] = []
        for d in disorders_raw:
            term = (d.get("term") or "").strip()
            if not term:
                continue
            if _is_non_disorder_term(term):
                stats["non_disorder_count"] = stats.get("non_disorder_count", 0) + 1
                master_linkage_id_for_log = parsed.get("master_linkage_id") or mid
                logger.debug("[Phase 2] Skipped non-disorder term: %r (master_linkage_id=%s)", term, master_linkage_id_for_log)
                continue

            raw_icd10 = d.get("icd10")
            raw_snomed = d.get("snomed")
            icd10 = _validate_icd10(raw_icd10)
            snomed = _validate_snomed(raw_snomed)
            if raw_icd10 and not icd10:
                stats["invalid_icd10"] += 1
            if raw_snomed and not snomed:
                stats["invalid_snomed"] += 1

            disorder_type = _normalize_disorder_type(d.get("disorder_type"))
            if disorder_type not in VALID_DISORDER_TYPES:
                if disorder_type:
                    stats["invalid_disorder_type"] += 1
                disorder_type = "other"

            organ_system = d.get("organ_system")
            if organ_system not in VALID_ORGAN_SYSTEMS:
                if organ_system:
                    stats["invalid_organ_system"] += 1
                organ_system = None

            source_section = d.get("source_section") or (
                (d.get("source_sections") or [None])[0]
            )
            if source_section not in VALID_SOURCE_SECTIONS:
                source_section = None

            line_of_therapy = _validate_text_array(d.get("line_of_therapy"), VALID_LINE_OF_THERAPY)
            treatment_intent = _validate_text_array(d.get("treatment_intent"), VALID_TREATMENT_INTENT)
            treatment_phase = _validate_text_array(d.get("treatment_phase"), VALID_TREATMENT_PHASE)
            regimen_role = _validate_text_array(d.get("regimen_role"), VALID_REGIMEN_ROLE)

            validated.append({
                "term": term,
                "icd10": icd10,
                "snomed": snomed,
                "disorder_type": disorder_type,
                "organ_system": organ_system,
                "source_section": source_section,
                "line_of_therapy": line_of_therapy,
                "treatment_intent": treatment_intent,
                "treatment_phase": treatment_phase,
                "regimen_role": regimen_role,
            })

        records.append({
            "master_linkage_id": master_linkage_id,
            "drug_name": drug_name,
            "disorders": validated,
        })

    return records, stats


# ---------------------------------------------------------------------------
# Phase 3 — DB insert (same logic as 05_parse_insert.py)
# ---------------------------------------------------------------------------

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


async def phase3_insert(records: list[dict]) -> tuple[int, int, int]:
    """Insert into drugdb.drug_disorders and drug_disorder_sources.

    Returns (disorders_inserted, sources_inserted, sources_with_excerpt).
    """
    conn = await asyncpg.connect(_db_url())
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
                    "source":                      r["source"] or "unknown",
                    "indications_and_usage":       r["indications_and_usage"],
                    "contraindications":           r["contraindications"],
                    "warnings":                    r["warnings"],
                    "use_in_pregnancy":            r["use_in_pregnancy"],
                    "drug_description":            r["drug_description"],
                    "geriatric_use":               r["geriatric_use"],
                    "pediatric_use":               r["pediatric_use"],
                    "use_in_specific_populations": r["use_in_specific_populations"],
                    "clinical_studies":            r["clinical_studies"],
                    "pharmacokinetics":            r["pharmacokinetics"],
                    "mechanism_of_action":         r["mechanism_of_action"],
                    "clinical_pharmacology":       r["clinical_pharmacology"],
                }

            if disorder_rows:
                await conn.execute("""
                    CREATE TEMP TABLE tmp_disorders (
                        master_linkage_id UUID,
                        term TEXT,
                        icd10 TEXT,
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
                        "master_linkage_id", "term", "icd10", "snomed",
                        "disorder_type", "organ_system", "source_section",
                        "line_of_therapy", "treatment_intent", "treatment_phase", "regimen_role",
                    ],
                    schema_name=None,
                )
                returned_rows = await conn.fetch("""
                    INSERT INTO drugdb.drug_disorders
                        (master_linkage_id, term, icd10, snomed, disorder_type, organ_system,
                         source_section, line_of_therapy, treatment_intent, treatment_phase, regimen_role)
                    SELECT master_linkage_id::uuid, term, icd10, snomed, disorder_type, organ_system,
                           source_section, line_of_therapy, treatment_intent, treatment_phase, regimen_role
                    FROM tmp_disorders
                    ON CONFLICT (master_linkage_id, term) DO UPDATE SET
                        icd10            = EXCLUDED.icd10,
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


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def _pct(n: int, denom: int) -> str:
    return f"{100 * n // denom}%" if denom else "0%"


def print_summary(
    records_sent: int,
    records_valid: int,
    parse_errors: int,
    records_inserted: int,
    all_disorders: list[dict],
    drug_disorder_counts: dict,
    val_stats: dict,
) -> None:
    total = len(all_disorders)
    have_icd10 = sum(1 for d in all_disorders if d.get("icd10"))
    have_snomed = sum(1 for d in all_disorders if d.get("snomed"))
    have_both = sum(1 for d in all_disorders if d.get("icd10") and d.get("snomed"))
    have_neither = sum(1 for d in all_disorders if not d.get("icd10") and not d.get("snomed"))

    max_drug = max(drug_disorder_counts, key=drug_disorder_counts.get, default="N/A")
    min_drug = min(drug_disorder_counts, key=drug_disorder_counts.get, default="N/A")
    max_cnt = drug_disorder_counts.get(max_drug, 0)
    min_cnt = drug_disorder_counts.get(min_drug, 0)

    SEP = "=" * 56

    print(f"\n{SEP}")
    print(f"TEST RUN SUMMARY — {records_sent} records")
    print(SEP)

    print("\nProcessing:")
    print(f"  Records sent to Gemini:      {records_sent}")
    print(f"  Records with valid response: {records_valid}  ({_pct(records_valid, records_sent)})")
    print(f"  Records with parse errors:   {parse_errors}  ({_pct(parse_errors, records_sent)})")
    print(f"  Records inserted to DB:      {records_inserted}")

    print("\nDisorder extraction:")
    print(f"  Total disorders extracted:   {total}")
    avg = total / records_valid if records_valid else 0
    print(f"  Avg disorders per record:    {avg:.1f}")
    print(f"  Max disorders in one record: {max_cnt}  (drug: {max_drug})")
    print(f"  Min disorders in one record: {min_cnt}  (drug: {min_drug})")

    print("\nCode coverage:")
    print(f"  With ICD-10 code:    {have_icd10:>5} / {total}  ({_pct(have_icd10, total)})")
    print(f"  With SNOMED code:    {have_snomed:>5} / {total}  ({_pct(have_snomed, total)})")
    print(f"  With BOTH codes:     {have_both:>5} / {total}  ({_pct(have_both, total)})")
    print(f"  With NEITHER code:   {have_neither:>5} / {total}  ({_pct(have_neither, total)})")

    type_order = [
        "psychiatric", "cardiovascular", "metabolic", "neurological",
        "renal", "hepatic", "respiratory", "endocrine",
        "hematologic", "gastrointestinal", "musculoskeletal", "immunologic",
    ]
    type_counts: dict = {}
    for d in all_disorders:
        t = d.get("disorder_type") or "unknown"
        type_counts[t] = type_counts.get(t, 0) + 1

    print("\nDisorder type breakdown:")
    for t in type_order:
        cnt = type_counts.get(t, 0)
        if cnt:
            print(f"  {t:<20} {cnt}")
    if type_counts.get("unknown"):
        print(f"  {'unknown':<20} {type_counts['unknown']}")

    # Sample table
    c = [24, 28, 8, 11, 15, 15]
    header = (
        f"  {'Drug Name':<{c[0]}} | {'Term':<{c[1]}} | "
        f"{'ICD-10':<{c[2]}} | {'SNOMED':<{c[3]}} | "
        f"{'Type':<{c[4]}} | System"
    )
    print("\nSample disorders (first 15):")
    print(header)
    print("  " + "-" * (sum(c) + 5 * 3 + 2))
    for d in all_disorders[:15]:
        print(
            f"  {str(d.get('drug_name',''))[:c[0]]:<{c[0]}} | "
            f"{str(d.get('term',''))[:c[1]]:<{c[1]}} | "
            f"{str(d.get('icd10') or 'null')[:c[2]]:<{c[2]}} | "
            f"{str(d.get('snomed') or 'null')[:c[3]]:<{c[3]}} | "
            f"{str(d.get('disorder_type') or '?')[:c[4]]:<{c[4]}} | "
            f"{d.get('organ_system') or '?'}"
        )

    print("\nValidation warnings:")
    print(f"  Invalid ICD-10 format:  {val_stats['invalid_icd10']} terms"
          f"  (logged to data/errors_test_run.jsonl)")
    print(f"  Invalid SNOMED format:  {val_stats['invalid_snomed']} terms"
          f"  (logged to data/errors_test_run.jsonl)")
    print(f"  Invalid disorder_type:  {val_stats['invalid_disorder_type']} terms (set to NULL)")
    print("  Symptoms extracted:     check sample above manually")

    print(f"\n{SEP}")
    print("If results look correct run:")
    print("  ./run_pipeline.sh --full-run")
    print("The test records will be skipped automatically.")
    print(SEP + "\n")


# ---------------------------------------------------------------------------
# Test 1 — Schema verification
# ---------------------------------------------------------------------------

def verify_schema() -> bool:
    """Verify drugdb.drug_disorder_sources exists with expected columns and UNIQUE constraint."""
    SEP = "=" * 56
    print(f"\n{SEP}")
    print("TEST 1 — Schema Verification")
    print(SEP)
    try:
        conn = psycopg2.connect(_db_url())
        cur = conn.cursor()

        cur.execute("""
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'drugdb' AND table_name = 'drug_disorder_sources'
        """)
        if not cur.fetchone():
            print("  FAIL — drugdb.drug_disorder_sources does not exist")
            print("         Run: psql $DATABASE_URL -f 00_create_tables.sql")
            cur.close(); conn.close()
            return False
        print("  PASS — drugdb.drug_disorder_sources exists")

        cur.execute("""
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'drugdb' AND table_name = 'drug_disorder_sources'
        """)
        cols = {row[0] for row in cur.fetchall()}
        expected_cols = {"id", "disorder_id", "source_section", "source", "source_excerpt"}
        missing = expected_cols - cols
        if missing:
            print(f"  FAIL — missing columns: {sorted(missing)}")
            cur.close(); conn.close()
            return False
        print(f"  PASS — columns present: {sorted(expected_cols)}")

        cur.execute("""
            SELECT kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
                ON tc.constraint_name = kcu.constraint_name
                AND tc.table_schema = kcu.table_schema
            WHERE tc.table_schema = 'drugdb'
                AND tc.table_name = 'drug_disorder_sources'
                AND tc.constraint_type = 'UNIQUE'
            ORDER BY kcu.ordinal_position
        """)
        unique_cols = [row[0] for row in cur.fetchall()]
        if unique_cols != ["disorder_id", "source_section"]:
            print(f"  FAIL — UNIQUE constraint columns: {unique_cols} (expected [disorder_id, source_section])")
            cur.close(); conn.close()
            return False
        print("  PASS — UNIQUE constraint on (disorder_id, source_section)")

        cur.close(); conn.close()
        print(f"TEST 1 PASSED\n{SEP}\n")
        return True
    except Exception as exc:
        print(f"  ERROR — {exc}")
        return False


# ---------------------------------------------------------------------------
# Test 4 — drug_disorder_sources verification
# ---------------------------------------------------------------------------

async def verify_sources(master_linkage_ids: set) -> None:
    """Test 4: Verify drug_disorder_sources has rows for inserted records."""
    SEP = "=" * 56
    print(f"\n{SEP}")
    print("TEST 4 — drug_disorder_sources Verification")
    print(SEP)
    if not master_linkage_ids:
        print("  SKIP — no records were inserted")
        print(f"{SEP}\n")
        return
    try:
        conn = await asyncpg.connect(_db_url())

        counts = await conn.fetchrow("""
            SELECT COUNT(*) AS total,
                   COUNT(dds.source_excerpt) AS with_excerpt
            FROM drugdb.drug_disorder_sources dds
            JOIN drugdb.drug_disorders dd ON dd.id = dds.disorder_id
            WHERE dd.master_linkage_id::text = ANY($1::text[])
        """, list(master_linkage_ids))

        sample_rows = await conn.fetch("""
            SELECT dd.term, dds.source_section,
                   LEFT(dds.source_excerpt, 200) AS excerpt_preview
            FROM drugdb.drug_disorder_sources dds
            JOIN drugdb.drug_disorders dd ON dd.id = dds.disorder_id
            WHERE dd.master_linkage_id::text = ANY($1::text[])
            ORDER BY dd.id
            LIMIT 10
        """, list(master_linkage_ids))

        await conn.close()

        total = counts["total"]
        with_excerpt = counts["with_excerpt"]
        fill_rate = 100 * with_excerpt / total if total else 0

        if total == 0:
            print(f"  WARN — 0 rows in drug_disorder_sources for {len(master_linkage_ids)} record(s)")
        else:
            print(f"  PASS — {total} rows for {len(master_linkage_ids)} record(s)")
            print(f"         source_excerpt fill rate: {fill_rate:.1f}% ({with_excerpt}/{total})")

        if sample_rows:
            print("\n  Sample rows (term | source_section | excerpt):")
            print("  " + "-" * 70)
            for r in sample_rows:
                term = (r["term"] or "")[:30]
                section = (r["source_section"] or "")[:25]
                excerpt = (r["excerpt_preview"] or "").replace("\n", " ")[:70]
                print(f"  {term:<30} | {section:<25} | {excerpt}")

        print(f"{SEP}\n")
    except Exception as exc:
        print(f"  ERROR in verify_sources: {exc}")


async def run_dry_verify(num_records: int) -> None:
    """Call Gemini, save responses, print verification summary. No DB insert."""
    import datetime
    run_start = time.time()
    run_start_ist = datetime.datetime.fromtimestamp(run_start, tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')

    DRY_VERIFY_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    logger.info("[dry-verify] Reading %d records from DB (ORDER BY RANDOM)...", num_records)
    records = load_records(num_records)
    if not records:
        logger.error("No records loaded.")
        return

    # Phase 1 — call Gemini, save to DRY_VERIFY_RESULTS_FILE
    already_saved: dict = {}
    if DRY_VERIFY_RESULTS_FILE.exists():
        with DRY_VERIFY_RESULTS_FILE.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    already_saved[obj["custom_id"]] = obj
                except Exception:
                    pass
        logger.info("[dry-verify] %d responses already cached in dry_verify_results.jsonl", len(already_saved))

    target_ids = {r["master_linkage_id"] for r in records}
    to_send = [r for r in records if r["master_linkage_id"] not in already_saved]

    if to_send:
        phase1_ist = datetime.datetime.now(tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')
        logger.info("[Phase 1 START] %s — Calling Gemini for %d records", phase1_ist, len(to_send))
        client = _build_client()

        cache = None
        cache_name = ""
        try:
            cache = client.caches.create(
                model="gemini-2.5-flash-lite",
                config=types.CreateCachedContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    ttl="3600s",
                    display_name="drugdb_system_prompt",
                ),
            )
            cache_name = cache.name
            logger.info("[Gemini cache] Context cache created: %s", cache_name)
        except Exception as exc:
            logger.warning("[Gemini cache] Cache creation failed, falling back to inline prompt: %s", exc)

        semaphore = asyncio.Semaphore(10)

        async def _dv_call(row: dict) -> None:
            mid = row["master_linkage_id"]
            drug = row.get("drug_name", "unknown")
            payload = _build_user_payload(row)
            text = await _call_with_retry(client, payload, mid, semaphore, drug_name=drug, cache_name=cache_name)
            if text is not None:
                logger.debug("[Phase 1] %s | status=received | raw_len=%d chars", drug, len(text))
                obj_line = json.dumps({
                    "custom_id": mid,
                    "drug_name": drug,
                    "response": {"candidates": [{"content": {"parts": [{"text": text}]}}]},
                }, ensure_ascii=False)
                with DRY_VERIFY_RESULTS_FILE.open("a", encoding="utf-8") as fh:
                    fh.write(obj_line + "\n")
                already_saved[mid] = json.loads(obj_line)
            else:
                logger.error("[dry-verify] Gemini failed for %s", mid)

        await asyncio.gather(*[_dv_call(r) for r in to_send])

        if cache is not None:
            try:
                client.caches.delete(name=cache.name)
                logger.info("[Gemini cache] Context cache deleted: %s", cache.name)
            except Exception as exc:
                logger.warning("[Gemini cache] Cache deletion failed: %s", exc)

    # Phase 2 — parse and validate
    phase2_ist = datetime.datetime.now(tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')
    logger.info("[Phase 2 START] %s — Parsing and validating responses", phase2_ist)
    parsed_records, val_stats = phase2_parse_validate(already_saved, target_ids, set())
    all_disorders: list[dict] = []
    drug_disorder_counts: dict = {}
    for rec in parsed_records:
        drug = rec["drug_name"]
        drug_disorder_counts[drug] = drug_disorder_counts.get(drug, 0) + len(rec["disorders"])
        for d in rec["disorders"]:
            all_disorders.append({**d, "drug_name": drug})

    total = len(all_disorders)

    # Print verification summary
    print("\n" + "=" * 60)
    print(f"=== DRY-VERIFY SUMMARY — {len(parsed_records)}/{len(records)} records ===")
    print("=" * 60)
    print(f"Total disorders extracted : {total}")
    print(f"Avg per record           : {total / len(parsed_records):.1f}" if parsed_records else "Avg per record: 0")
    print(f"ICD-10 fill rate         : {sum(1 for d in all_disorders if d.get('icd10'))}/{total} ({100*sum(1 for d in all_disorders if d.get('icd10'))/total:.1f}%)" if total else "ICD-10: 0/0")
    print(f"ICD-10 rejected          : {val_stats['invalid_icd10']}")
    print(f"SNOMED fill rate         : {sum(1 for d in all_disorders if d.get('snomed'))}/{total} ({100*sum(1 for d in all_disorders if d.get('snomed'))/total:.1f}%)" if total else "SNOMED: 0/0")
    print(f"SNOMED rejected          : {val_stats['invalid_snomed']}")
    print(f"Non-disorder filtered    : {val_stats.get('non_disorder_count', 0)}")

    # disorder_type breakdown
    dtype_counts: dict = {}
    for d in all_disorders:
        t = d.get("disorder_type") or "unknown"
        dtype_counts[t] = dtype_counts.get(t, 0) + 1
    print("\ndisorder_type breakdown:")
    for t, cnt in sorted(dtype_counts.items(), key=lambda x: -x[1]):
        flag = " ← check" if t == "other" else ""
        print(f"  {t:<22} {cnt}{flag}")
    dtype_other_cnt = dtype_counts.get("other", 0)
    print(f'  disorder_type "other"  : {dtype_other_cnt}/{total} ({100*dtype_other_cnt/total:.1f}%)' if total else '')

    # organ_system breakdown
    osys_counts: dict = {}
    for d in all_disorders:
        s = d.get("organ_system") or "NULL"
        osys_counts[s] = osys_counts.get(s, 0) + 1
    print("\norgan_system breakdown:")
    for s, cnt in sorted(osys_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {s:<22} {cnt}")
    osys_other_cnt = osys_counts.get("other", 0)
    print(f'  organ_system "other"   : {osys_other_cnt}/{total} ({100*osys_other_cnt/total:.1f}%)' if total else '')

    # TEXT[] breakdowns
    for field, label in [
        ("line_of_therapy", "line_of_therapy"),
        ("treatment_intent", "treatment_intent"),
    ]:
        counts: dict = {}
        for d in all_disorders:
            for v in (d.get(field) or []):
                counts[v] = counts.get(v, 0) + 1
        print(f"\n{label} breakdown:")
        for v, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {v:<20} {cnt}")

    # 5 sample disorders with all 10 fields
    import random
    sample = random.sample(all_disorders, min(5, len(all_disorders)))
    print("\n--- 5 Sample disorders (all 10 fields) ---")
    for i, d in enumerate(sample, 1):
        print(f"\n[{i}] {d.get('drug_name', '?')} — {d.get('term', '?')}")
        for fld in ["disorder_type", "organ_system", "icd10", "snomed", "source_section",
                    "line_of_therapy", "treatment_intent", "treatment_phase", "regimen_role"]:
            print(f"    {fld:<22}: {d.get(fld)}")

    run_end_ist = datetime.datetime.now(tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')
    print(f"\nRun started : {run_start_ist}")
    print(f"Run ended   : {run_end_ist}")
    print("\n" + "=" * 60)
    print("=== VERIFICATION COMPLETE ===")
    print("Review the summary above.")
    print("To insert these records into DB run:")
    print("  python3 test_run.py --insert-verified")
    print(f"Raw responses saved to: {DRY_VERIFY_RESULTS_FILE}")
    print("No Gemini API call will be made on --insert-verified.")
    print("=" * 60)


async def run_insert_verified() -> None:
    """Insert the saved dry-verify responses into DB. No Gemini API call."""
    import datetime
    if not DRY_VERIFY_RESULTS_FILE.exists():
        logger.error("dry_verify_results.jsonl not found. Run --dry-verify first.")
        sys.exit(1)

    logger.info("[insert-verified] Reading saved responses from %s", DRY_VERIFY_RESULTS_FILE)
    saved: dict = {}
    with DRY_VERIFY_RESULTS_FILE.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                saved[obj["custom_id"]] = obj
            except Exception:
                pass
    if not saved:
        logger.error("No responses found in dry_verify_results.jsonl.")
        sys.exit(1)
    logger.info("[insert-verified] Loaded %d saved responses.", len(saved))

    target_ids = set(saved.keys())
    done_ids = _get_done_ids()
    parsed_records, val_stats = phase2_parse_validate(saved, target_ids, done_ids)
    if not parsed_records:
        logger.error("No valid records to insert after parsing.")
        sys.exit(1)

    phase3_ist = datetime.datetime.now(tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')
    logger.info("[Phase 3 START] %s — Inserting into database", phase3_ist)
    t3 = time.time()
    d_ins, s_ins, s_fill = await phase3_insert(parsed_records)
    t3_elapsed = time.time() - t3
    fill_pct = 100 * s_fill / s_ins if s_ins else 0
    SEP3 = "═" * 44
    logger.info(SEP3)
    logger.info("PHASE 3 COMPLETE — Database Insert")
    logger.info(SEP3)
    logger.info("Records inserted  : %d", len(parsed_records))
    logger.info("Disorders inserted: %d", d_ins)
    logger.info("Sources inserted  : %d", s_ins)
    logger.info("Excerpt fill rate : %.1f%% (%d/%d with text)", fill_pct, s_fill, s_ins)
    logger.info("Insert time       : %.1fs", t3_elapsed)
    logger.info(SEP3)

    inserted_ids = {rec["master_linkage_id"] for rec in parsed_records}
    for rec in parsed_records:
        sm.mark_done(STAGE, rec["master_linkage_id"])

    await verify_sources(inserted_ids)

    run_end_ist = datetime.datetime.now(tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')
    total_d = sum(len(r["disorders"]) for r in parsed_records)
    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║         INSERT-VERIFIED COMPLETE         ║")
    logger.info("╠══════════════════════════════════════════╣")
    logger.info("║ Records     : %-28d ║", len(parsed_records))
    logger.info("║ Disorders   : %-28d ║", total_d)
    logger.info("║ DB disorders: %-28d ║", d_ins)
    logger.info("║ DB sources  : %-28d ║", s_ins)
    logger.info("║ Run ended   : %-28s ║", run_end_ist)
    logger.info("╚══════════════════════════════════════════╝")


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

def do_reset() -> None:
    count = sm.reset_stage(STAGE)
    logger.info("Deleted %d pipeline_state rows for stage='%s'.", count, STAGE)
    if RESULTS_FILE.exists():
        RESULTS_FILE.unlink()
        logger.info("Deleted %s.", RESULTS_FILE)
    logger.info("Reset complete. Re-run test_run.py to start fresh.")


# ---------------------------------------------------------------------------
# Main async runner
# ---------------------------------------------------------------------------

async def run(num_records: int, no_insert: bool) -> None:
    run_start = time.time()
    run_start_ist = datetime.datetime.fromtimestamp(run_start, tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')

    # Test 1 — Schema verification (non-fatal: warn and continue)
    schema_ok = verify_schema()
    if not schema_ok:
        logger.warning("Schema check failed — drug_disorder_sources may not exist. Sources will not be inserted.")

    done_ids = _get_done_ids()
    logger.info("%d records already done in pipeline_state.", len(done_ids))

    # Load target records and exclude already-done ones
    records = load_records(num_records)
    records = [r for r in records if r["master_linkage_id"] not in done_ids]
    if not records:
        logger.info(
            "All sampled records are already done. Use --reset to start over."
        )
        return

    target_ids = {r["master_linkage_id"] for r in records}

    # Load any Gemini responses already saved from a previous (possibly crashed) run
    already_saved = _load_saved_results()
    cached_count = sum(1 for mid in already_saved if mid in target_ids)
    logger.info(
        "Target: %d records (%d already have cached Gemini responses).",
        len(records),
        cached_count,
    )

    # Phase 1 — call Gemini for records not yet in the results file
    phase1_ist = datetime.datetime.now(tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')
    logger.info("[Phase 1 START] %s — Calling Gemini for %d records", phase1_ist, len(records))
    await phase1_call_gemini(records, already_saved, done_ids)

    # Reload results file (includes anything just fetched)
    all_saved = _load_saved_results()

    # Phase 2 — parse and validate
    phase2_ist = datetime.datetime.now(tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')
    logger.info("[Phase 2 START] %s — Parsing and validating responses", phase2_ist)
    parsed_records, val_stats = phase2_parse_validate(all_saved, target_ids, done_ids)
    logger.info("Parsed %d valid records out of %d.", len(parsed_records), len(records))

    total_d = sum(len(r["disorders"]) for r in parsed_records)
    icd10_valid = sum(1 for r in parsed_records for d in r["disorders"] if d.get("icd10"))
    snomed_valid = sum(1 for r in parsed_records for d in r["disorders"] if d.get("snomed"))
    dtype_null = sum(1 for r in parsed_records for d in r["disorders"] if not d.get("disorder_type"))
    osys_null = sum(1 for r in parsed_records for d in r["disorders"] if not d.get("organ_system"))
    SEP2 = "═" * 44
    logger.info(SEP2)
    logger.info("PHASE 2 COMPLETE — Parse & Validate")
    logger.info(SEP2)
    logger.info("Records parsed    : %d", len(parsed_records))
    logger.info("Parse errors      : %d", val_stats["parse_errors"])
    logger.info("Total disorders   : %d", total_d)
    logger.info("Avg per record    : %.1f", total_d / len(parsed_records) if parsed_records else 0)
    logger.info("ICD-10 valid      : %d/%d (%.1f%%)", icd10_valid, total_d, 100 * icd10_valid / total_d if total_d else 0)
    logger.info("ICD-10 rejected   : %d (bad format)", val_stats["invalid_icd10"])
    logger.info("SNOMED valid      : %d/%d (%.1f%%)", snomed_valid, total_d, 100 * snomed_valid / total_d if total_d else 0)
    logger.info("disorder_type NULL: %d", dtype_null)
    logger.info("organ_system NULL : %d", osys_null)
    dtype_other = sum(1 for r in parsed_records for d in r["disorders"] if d.get("disorder_type") == "other")
    osys_other = sum(1 for r in parsed_records for d in r["disorders"] if not d.get("organ_system"))
    lot_unspec = sum(1 for r in parsed_records for d in r["disorders"] if d.get("line_of_therapy") == ["unspecified"])
    ti_unspec = sum(1 for r in parsed_records for d in r["disorders"] if d.get("treatment_intent") == ["unspecified"])
    tp_unspec = sum(1 for r in parsed_records for d in r["disorders"] if d.get("treatment_phase") == ["unspecified"])
    rr_unspec = sum(1 for r in parsed_records for d in r["disorders"] if d.get("regimen_role") == ["unspecified"])
    logger.info('disorder_type "other"  : %d/%d (%.1f%%)', dtype_other, total_d, 100 * dtype_other / total_d if total_d else 0)
    logger.info('organ_system NULL      : %d/%d (%.1f%%)', osys_other, total_d, 100 * osys_other / total_d if total_d else 0)
    logger.info('line_of_therapy unspec : %d/%d (%.1f%%)', lot_unspec, total_d, 100 * lot_unspec / total_d if total_d else 0)
    logger.info('treatment_intent unspec: %d/%d (%.1f%%)', ti_unspec, total_d, 100 * ti_unspec / total_d if total_d else 0)
    logger.info('treatment_phase unspec : %d/%d (%.1f%%)', tp_unspec, total_d, 100 * tp_unspec / total_d if total_d else 0)
    logger.info('regimen_role unspec    : %d/%d (%.1f%%)', rr_unspec, total_d, 100 * rr_unspec / total_d if total_d else 0)
    logger.info('Non-disorder filtered  : %d terms', val_stats.get("non_disorder_count", 0))
    logger.info(SEP2)

    # Build flat disorder list (with drug_name) for summary
    all_disorders_flat: list[dict] = []
    drug_disorder_counts: dict = {}
    for rec in parsed_records:
        drug = rec["drug_name"]
        drug_disorder_counts[drug] = drug_disorder_counts.get(drug, 0) + len(rec["disorders"])
        for d in rec["disorders"]:
            all_disorders_flat.append({**d, "drug_name": drug})

    records_inserted = 0
    d_ins, s_ins, s_fill = 0, 0, 0
    inserted_ids: set = set()

    if no_insert:
        logger.info("--no-insert flag set — skipping DB write.")
    elif parsed_records:
        logger.info("Inserting %d records into DB...", len(parsed_records))
        phase3_ist = datetime.datetime.now(tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')
        logger.info("[Phase 3 START] %s — Inserting into database", phase3_ist)
        t3 = time.time()
        d_ins, s_ins, s_fill = await phase3_insert(parsed_records)
        t3_elapsed = time.time() - t3
        fill_pct = 100 * s_fill / s_ins if s_ins else 0
        SEP3 = "═" * 44
        logger.info(SEP3)
        logger.info("PHASE 3 COMPLETE — Database Insert")
        logger.info(SEP3)
        logger.info("Records inserted  : %d", len(parsed_records))
        logger.info("Disorders inserted: %d", d_ins)
        logger.info("Sources inserted  : %d", s_ins)
        logger.info("Excerpt fill rate : %.1f%% (%d/%d with text)", fill_pct, s_fill, s_ins)
        logger.info("Insert time       : %.1fs", t3_elapsed)
        logger.info(SEP3)
        records_inserted = len(parsed_records)
        inserted_ids = {rec["master_linkage_id"] for rec in parsed_records}

        # Mark every successfully parsed record as done
        for rec in parsed_records:
            sm.mark_done(STAGE, rec["master_linkage_id"])

        # Test 4 — verify drug_disorder_sources has rows for the inserted records
        await verify_sources(inserted_ids)

    print_summary(
        records_sent=len(records),
        records_valid=len(parsed_records),
        parse_errors=val_stats["parse_errors"],
        records_inserted=records_inserted,
        all_disorders=all_disorders_flat,
        drug_disorder_counts=drug_disorder_counts,
        val_stats=val_stats,
    )

    total_elapsed = time.time() - run_start
    total_d2 = len(all_disorders_flat)
    icd10_c = sum(1 for d in all_disorders_flat if d.get("icd10"))
    snomed_c = sum(1 for d in all_disorders_flat if d.get("snomed"))
    pct_icd = f"{100*icd10_c/total_d2:.1f}%" if total_d2 else "0%"
    pct_sno = f"{100*snomed_c/total_d2:.1f}%" if total_d2 else "0%"
    rec_str = f"{len(parsed_records)}/{len(records)} ({100*len(parsed_records)//len(records) if records else 0}%)"
    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║          TEST RUN COMPLETE               ║")
    logger.info("╠══════════════════════════════════════════╣")
    logger.info("║ Records     : %-28s ║", rec_str)
    logger.info("║ Total time  : %-28s ║", _fmt_secs(total_elapsed))
    logger.info("║ Disorders   : %-28d ║", total_d2)
    logger.info("║ ICD-10      : %-28s ║", pct_icd)
    logger.info("║ SNOMED      : %-28s ║", pct_sno)
    if not no_insert:
        logger.info("║ DB disorders: %-28d ║", d_ins)
        logger.info("║ DB sources  : %-28d ║", s_ins)
    run_end_ist = datetime.datetime.now(tz=IST).strftime('%Y-%m-%d %H:%M:%S IST')
    logger.info("╠══════════════════════════════════════════╣")
    logger.info("║ Run started : %-28s ║", run_start_ist)
    logger.info("║ Run ended   : %-28s ║", run_end_ist)
    logger.info("╚══════════════════════════════════════════╝")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="test_run — test disorder extraction using Gemini standard API"
    )
    parser.add_argument(
        "--records", type=int, default=100,
        help="Number of records to process (default: 100)",
    )
    parser.add_argument(
        "--no-insert", action="store_true",
        help="Parse and print summary but do NOT write to the database",
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Clear pipeline_state for test_run stage and delete results file",
    )
    parser.add_argument(
        "--dry-verify", action="store_true",
        help="Call Gemini, save responses, print verification summary — no DB insert",
    )
    parser.add_argument(
        "--insert-verified", action="store_true",
        help="Insert saved dry-verify responses into DB — no Gemini API call",
    )
    args = parser.parse_args()

    if args.reset:
        do_reset()
        return

    if args.dry_verify:
        asyncio.run(run_dry_verify(args.records))
        return

    if args.insert_verified:
        asyncio.run(run_insert_verified())
        return

    asyncio.run(run(args.records, args.no_insert))


if __name__ == "__main__":
    main()
