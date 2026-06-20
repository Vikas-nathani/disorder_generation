"""
08_recover_missing.py — Recover 207 missing drugs using Gemini 2.5 Pro.

Identifies all drug master_linkage_ids that have zero disorders in the DB
(either DeepSeek returned empty, or Gemini verifier deleted everything),
extracts disorders using Gemini 2.5 Pro directly from label text,
and inserts into DB without a separate verification step.

Usage:
    python 08_recover_missing.py              # full run
    python 08_recover_missing.py --dry-run    # show missing drugs, no API calls
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import psycopg2
import asyncpg
from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env", override=True)

import state_manager as sm

# Extract SYSTEM_PROMPT from 02_prepare_batches.py without importing (module name starts with digit)
def _load_system_prompt() -> str:
    src = (BASE_DIR / "02_prepare_batches.py").read_text()
    start = src.index('SYSTEM_PROMPT = """') + len('SYSTEM_PROMPT = """')
    end = src.index('"""', start)
    return src[start:end]

SYSTEM_PROMPT = _load_system_prompt()


def _build_payload(row: dict) -> dict:
    sections: dict = {}
    mapping = {
        "indications_and_usage":       row.get("indications"),
        "contraindications":           row.get("contraindications"),
        "warnings":                    row.get("warnings"),
        "use_in_pregnancy":            row.get("use_in_pregnancy"),
        "drug_description":            row.get("drug_description"),
        "geriatric_use":               row.get("geriatric_use"),
        "pediatric_use":               row.get("pediatric_use"),
        "use_in_specific_populations": row.get("use_in_specific_populations"),
        "clinical_studies":            row.get("clinical_studies"),
        "pharmacokinetics":            row.get("pharmacokinetics"),
        "mechanism_of_action":         row.get("mechanism_of_action"),
        "clinical_pharmacology":       row.get("clinical_pharmacology"),
    }
    for key, val in mapping.items():
        if val is not None and str(val).strip():
            sections[key] = str(val)
    return {
        "master_linkage_id": row["master_linkage_id"],
        "drug_name": row.get("drug_name", "unknown"),
        "sections": sections,
    }

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST = timezone(timedelta(hours=5, minutes=30))
MODEL = "gemini-2.5-pro"
MAX_WORKERS = 5          # Pro is slower and has tighter rate limits
MAX_RETRIES = 5
MAX_BACKOFF = 120

TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
LOG_FILE = LOG_DIR / f"recover_missing_{TIMESTAMP}.log"


class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        import datetime as dt
        ct = dt.datetime.fromtimestamp(record.created, tz=IST)
        return ct.strftime("%Y-%m-%d %H:%M:%S IST")


def _configure_logging():
    fmt = "%(asctime)s [%(name)s] [%(levelname)s] %(message)s"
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


def _psycopg2_conn():
    return psycopg2.connect(_get_db_url())


def find_missing_drugs() -> list[str]:
    """Return master_linkage_ids present in parquet but absent from DB."""
    parquet = BASE_DIR / "data" / "records" / "records.parquet"
    df = pd.read_parquet(parquet)
    all_ids = set(df["master_linkage_id"].astype(str).tolist())

    conn = _psycopg2_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT master_linkage_id::text FROM drugdb.drug_disorders")
        in_db = set(r[0] for r in cur.fetchall())
    conn.close()

    missing = sorted(all_ids - in_db)
    logger.info("Total drugs in dataset : %d", len(all_ids))
    logger.info("Drugs with disorders   : %d", len(in_db))
    logger.info("Missing (no disorders) : %d", len(missing))
    return missing


def build_user_message(row: dict) -> tuple[str, str]:
    """Returns (drug_name, user_message) for one record row."""
    payload = _build_payload(row)
    section_labels = {
        "indications_and_usage":       "INDICATIONS AND USAGE",
        "clinical_studies":            "CLINICAL STUDIES",
        "drug_description":            "DESCRIPTION",
        "contraindications":           "[CONTEXT ONLY] CONTRAINDICATIONS",
        "warnings":                    "[CONTEXT ONLY] WARNINGS",
        "use_in_pregnancy":            "[CONTEXT ONLY] USE IN PREGNANCY",
        "geriatric_use":               "[CONTEXT ONLY] GERIATRIC USE",
        "pediatric_use":               "[CONTEXT ONLY] PEDIATRIC USE",
        "use_in_specific_populations": "[CONTEXT ONLY] USE IN SPECIFIC POPULATIONS",
        "pharmacokinetics":            "[CONTEXT ONLY] PHARMACOKINETICS",
        "mechanism_of_action":         "[CONTEXT ONLY] MECHANISM OF ACTION",
        "clinical_pharmacology":       "[CONTEXT ONLY] CLINICAL PHARMACOLOGY",
    }
    sections_block = ""
    for key, label in section_labels.items():
        text = payload["sections"].get(key)
        if text:
            sections_block += f"{label}:\n{text}\n\n"

    user_msg = (
        f"Drug: {payload['drug_name']}\n\n{sections_block}"
        "Extract disorders TREATED OR PREVENTED by this drug. "
        "Only extract from sections NOT marked [CONTEXT ONLY]. "
        "Return a JSON array."
    )
    return payload["drug_name"], user_msg


def call_gemini_pro(client: genai.Client, drug_name: str, user_msg: str, master_id: str) -> list[dict]:
    """Call Gemini 2.5 Pro and return parsed disorder list."""
    attempt = 0
    while True:
        attempt += 1
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=user_msg,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw = (response.text or "").strip()
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                for v in parsed.values():
                    if isinstance(v, list):
                        parsed = v
                        break
                else:
                    parsed = []
            if not isinstance(parsed, list):
                parsed = []
            disorders = [d for d in parsed if isinstance(d, dict) and d.get("term", "").strip()]
            logger.info("[%s] %s → %d disorders extracted", master_id[:8], drug_name, len(disorders))
            return disorders
        except (AttributeError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("[%s] Parse error: %s — returning empty", master_id[:8], exc)
            return []
        except Exception as exc:
            wait = min(5 * (2 ** min(attempt - 1, 5)), MAX_BACKOFF)
            logger.warning("[%s] Attempt %d failed: %s — retry in %ds", master_id[:8], attempt, exc, wait)
            if attempt >= MAX_RETRIES:
                logger.error("[%s] All retries exhausted — skipping.", master_id[:8])
                return []
            time.sleep(wait)


# ── DB insertion (reuses logic from 05_parse_insert.py) ──────────────────────

import re as _re

def _validate_icd10(code: str | None) -> str | None:
    if not code:
        return None
    code = str(code).strip().upper()
    if _re.match(r'^[A-Z]\d{2}(\.\d{1,4})?$', code) and '-' not in code:
        return code
    return None

def _validate_snomed(code: str | None) -> str | None:
    if not code:
        return None
    code = str(code).strip()
    if _re.match(r'^\d{7,18}$', code):
        return code
    return None

def _normalize_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val if x and str(x).strip().lower() != "unspecified"]
    if isinstance(val, str) and val.strip().lower() not in ("", "unspecified"):
        return [val.strip()]
    return ["unspecified"]

VALID_SOURCE_SECTIONS = {"indications_and_usage", "clinical_studies", "drug_description"}
VALID_DISORDER_TYPES = {
    "infectious", "oncologic", "neurological", "cardiovascular", "dermatologic",
    "psychiatric", "gastrointestinal", "respiratory", "musculoskeletal", "metabolic",
    "endocrine", "hematologic", "immunologic", "ophthalmologic", "urologic",
    "renal", "obstetric", "hepatic", "dental", "neonatal", "other"
}

async def insert_disorders(master_linkage_id: str, drug_name: str, disorders: list[dict]) -> int:
    if not disorders:
        return 0
    db_url = _get_db_url()
    conn = await asyncpg.connect(db_url)
    inserted = 0
    try:
        for d in disorders:
            term = d.get("term", "").strip()
            if not term:
                continue
            disorder_type = d.get("disorder_type", "other")
            if disorder_type not in VALID_DISORDER_TYPES:
                disorder_type = "other"
            source_section = d.get("source_section", "indications_and_usage")
            if source_section not in VALID_SOURCE_SECTIONS:
                source_section = "indications_and_usage"
            icd10 = _validate_icd10(d.get("icd10"))
            icd11 = d.get("icd11") or None
            snomed = _validate_snomed(d.get("snomed"))
            organ_system = d.get("organ_system") or None
            lot = _normalize_list(d.get("line_of_therapy", ["unspecified"]))
            ti  = _normalize_list(d.get("treatment_intent", ["unspecified"]))
            tp  = _normalize_list(d.get("treatment_phase", ["unspecified"]))
            rr  = _normalize_list(d.get("regimen_role", ["unspecified"]))
            try:
                row = await conn.fetchrow("""
                    INSERT INTO drugdb.drug_disorders
                        (master_linkage_id, term, disorder_type, organ_system,
                         icd10, icd11, snomed, source_section,
                         line_of_therapy, treatment_intent, treatment_phase, regimen_role)
                    VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                    ON CONFLICT (master_linkage_id, term) DO NOTHING
                    RETURNING id
                """, master_linkage_id, term, disorder_type, organ_system,
                     icd10, icd11, snomed, source_section, lot, ti, tp, rr)
                if row:
                    disorder_id = row["id"]
                    excerpt = d.get("source_excerpt", "") or ""
                    await conn.execute("""
                        INSERT INTO drugdb.drug_disorder_sources
                            (disorder_id, source_section, source, source_excerpt)
                        VALUES ($1, $2, $3, $4)
                        ON CONFLICT DO NOTHING
                    """, disorder_id, source_section, drug_name, excerpt[:2000])
                    inserted += 1
            except Exception as exc:
                logger.debug("Insert error for %s / %s: %s", drug_name, term, exc)
    finally:
        await conn.close()
    return inserted


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Recover 207 missing drugs with Gemini 2.5 Pro")
    parser.add_argument("--dry-run", action="store_true", help="Show missing drugs, no API calls")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("GEMINI_API_KEY not set")
        sys.exit(1)

    logger.info("=" * 65)
    logger.info("RECOVERY — Missing Drugs via Gemini 2.5 Pro")
    logger.info("Model: %s | Workers: %d | Direct insert, no verification", MODEL, MAX_WORKERS)
    logger.info("=" * 65)

    # Find missing drug IDs
    missing_ids = find_missing_drugs()
    if not missing_ids:
        logger.info("No missing drugs found — DB is complete.")
        return

    # Load records from parquet
    parquet = BASE_DIR / "data" / "records" / "records.parquet"
    df = pd.read_parquet(parquet)
    df["master_linkage_id"] = df["master_linkage_id"].astype(str)
    missing_df = df[df["master_linkage_id"].isin(set(missing_ids))]
    logger.info("Loaded %d missing drug records from parquet", len(missing_df))

    if args.dry_run:
        logger.info("DRY RUN — missing drugs:")
        for _, row in missing_df.iterrows():
            payload = _build_payload(row.to_dict())
            logger.info("  %s", payload["drug_name"])
        return

    client = genai.Client(api_key=api_key)
    records = missing_df.to_dict(orient="records")
    total = len(records)
    done = 0
    total_inserted = 0
    total_empty = 0
    t_start = time.monotonic()

    logger.info("Starting extraction for %d drugs with Gemini 2.5 Pro...", total)

    def process_one(row: dict) -> tuple[str, str, list[dict]]:
        master_id = str(row.get("master_linkage_id", ""))
        drug_name, user_msg = build_user_message(row)
        disorders = call_gemini_pro(client, drug_name, user_msg, master_id)
        return master_id, drug_name, disorders

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_row = {executor.submit(process_one, row): row for row in records}
        for future in as_completed(future_to_row):
            master_id, drug_name, disorders = future.result()
            done += 1

            if disorders:
                inserted = asyncio.run(insert_disorders(master_id, drug_name, disorders))
                total_inserted += inserted
                if inserted == 0:
                    total_empty += 1
                    logger.info("[%d/%d] %s — 0 inserted (all duplicates/invalid)", done, total, drug_name)
            else:
                total_empty += 1
                logger.info("[%d/%d] %s — Gemini Pro returned 0 disorders", done, total, drug_name)

            if done % 10 == 0 or done == total:
                elapsed = time.monotonic() - t_start
                rate = done / elapsed if elapsed > 0 else 0
                eta = (total - done) / rate if rate > 0 else 0
                logger.info("Progress: %d/%d | Inserted: %d | Empty: %d | ETA: %.0fs",
                            done, total, total_inserted, total_empty, eta)

    elapsed = time.monotonic() - t_start
    logger.info("=" * 65)
    logger.info("RECOVERY COMPLETE")
    logger.info("  Drugs processed   : %d", total)
    logger.info("  Disorders inserted: %d", total_inserted)
    logger.info("  Still empty       : %d", total_empty)
    logger.info("  Time              : %.1fs", elapsed)
    logger.info("  Log               : %s", LOG_FILE)
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
