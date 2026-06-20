"""
02_prepare_batches.py — Stream Parquet records to JSONL batch files for Gemini.

Usage:
    python 02_prepare_batches.py --dry-run    # 1 batch of 50 → data/batches/dry_run/
    python 02_prepare_batches.py --full-run   # 25 batches   → data/batches/
"""

import argparse
import json
import logging
import math
import sys
import time
from datetime import timezone, timedelta
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env", override=True)

import state_manager as sm

BASE_DIR = Path(__file__).parent
BATCHES_DIR = BASE_DIR / "data" / "batches"
DRY_RUN_BATCHES_DIR = BATCHES_DIR / "dry_run"
LOG_DIR = BASE_DIR / "data" / "logs"

for d in (BATCHES_DIR, DRY_RUN_BATCHES_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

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

STAGE = "prepare"
NUM_BATCHES = 10

SYSTEM_PROMPT = """You are a clinical pharmacologist. Given a drug name and its FDA label \
sections, extract ONLY the disorders this drug is prescribed to TREAT or PREVENT.

════════════════════════════════════════════
STEP 1 — KNOW YOUR SOURCES
════════════════════════════════════════════

The input contains sections marked as either extractable or [CONTEXT ONLY].

EXTRACT FROM — these sections state what the drug treats:
  \u2022 INDICATIONS AND USAGE   — the FDA's formal treatment targets. Primary source.
  \u2022 CLINICAL STUDIES        — disorders where the drug showed clinical efficacy.
                              Skip if the disorder is only an enrollment criterion,
                              not a measured efficacy endpoint.
  \u2022 DESCRIPTION             — only if an explicit treatment indication is stated.

[CONTEXT ONLY] — these sections describe adverse effects, forbidden populations,
dosing adjustments, and drug behavior. They are NOT sources of treatment indications.
NEVER extract a disorder that appears only in a [CONTEXT ONLY] section.

════════════════════════════════════════════
STEP 2 — THE ONLY TEST THAT MATTERS
════════════════════════════════════════════

For every disorder you consider extracting, ask:

  "Would a physician write a prescription for [THE DRUG NAMED IN THIS INPUT]
   specifically BECAUSE this patient has [THIS DISORDER]?"

  YES → include it
  NO  → skip it

If the relationship is anything other than "physician prescribes this drug
to treat or prevent this disorder," the answer is NO.

════════════════════════════════════════════
STEP 3 — WHAT TO SKIP (with concrete examples)
════════════════════════════════════════════

ADVERSE EFFECTS — the drug causes or worsens this condition
  \u2717 "Ibrutinib may cause thrombocytopenia"              → skip Thrombocytopenia
  \u2717 "Labetalol can cause bradycardia"                   → skip Bradycardia
  \u2717 "Stevens-Johnson Syndrome has been reported"        → skip SJS (drug causes it)
  \u2717 "Neuroleptic Malignant Syndrome has occurred"       → skip NMS (drug causes it)
  \u2717 "Serotonin Syndrome risk with concomitant use"      → skip (interaction risk)

CONTRAINDICATIONS — the drug is FORBIDDEN in this condition
  \u2717 "Bupropion: contraindicated in seizure disorder"        → skip Seizure Disorder
  \u2717 "Ketorolac: contraindicated in peptic ulcer disease"    → skip Peptic Ulcer Disease
  \u2717 "Labetalol: contraindicated in bronchial asthma"        → skip Bronchial Asthma
  \u2717 Everything in a CONTRAINDICATIONS section               → skip all of it

RISK POPULATIONS — patient group needing caution; drug does not treat the condition
  \u2717 "Use caution in patients with heart failure"             → skip Heart Failure
  \u2717 "Hemophilia patients may experience more bleeding"       → skip Hemophilia
                                                               (unless hemophilia IS the
                                                               formal indication)
  \u2717 "Use caution in patients with renal impairment"          → skip Renal Impairment

DOSING ADJUSTMENTS — condition changes the dose; drug does not treat it
  \u2717 "Reduce dose in renal impairment"        → skip Renal Impairment
  \u2717 "Use lower dose in hepatic disease"      → skip Hepatic Disease

MONITORING — labs and signs to watch during therapy; not treated disorders
  \u2717 "Monitor blood glucose in diabetic patients"   → skip Diabetes Mellitus
  \u2717 "Monitor for QT prolongation"                 → skip QT Prolongation
  \u2717 "Monitor liver enzymes"                        → skip Hepatotoxicity

FETAL / NEONATAL HARM — adverse outcomes in fetus or newborn; not treatment targets
  \u2717 "Neonatal withdrawal syndrome has been reported"       → skip
  \u2717 "Risk of neonatal respiratory depression"              → skip
  \u2717 "Persistent pulmonary hypertension of the newborn"    → skip
  \u2717 "May cause fetal renal dysfunction"                   → skip

WITHDRAWAL / REBOUND — effects of stopping the drug; not treated disorders
  \u2717 "Abrupt discontinuation may cause seizures"    → skip Seizures

IMMUNE RECONSTITUTION — disorders that unmask as immune system recovers on therapy
  \u2717 "IRIS may unmask Graves disease, Polymyositis, Guillain-Barre" → skip all

DOWNSTREAM COMPLICATIONS — complication of the primary disease; extract the root disease
  \u2717 Drug treats TTR Amyloidosis; label mentions "heart failure due to amyloid"
    → extract "TTR Amyloidosis", skip "Heart Failure" (downstream complication)

REVERSAL AGENTS — drug reverses a symptom of overdose; the overdose is the indication
  \u2717 Naloxone reverses respiratory depression caused by opioids
    → extract "Opioid Overdose", skip "Respiratory Depression" and "CNS Depression"

PROPHYLAXIS CONTEXT — extract what the drug prevents, not the comorbid population
  \u2717 "Taurolidine/heparin used in kidney failure patients with central venous catheters"
    → extract "Catheter-Related Bloodstream Infection" (prevented), skip "Kidney Failure"

════════════════════════════════════════════
STEP 4 — WHAT TO EXTRACT (with concrete examples)
════════════════════════════════════════════

  \u2713 "Indicated for postherpetic neuralgia"                      → EXTRACT
  \u2713 "Treatment of HIV-1 infection"                              → EXTRACT
  \u2713 "Prevention of Plasmodium falciparum malaria in travelers"  → EXTRACT (prophylaxis counts)
  \u2713 "Management of severe hypertension"                         → EXTRACT
  \u2713 Clinical study shows drug reduced CLL/SLL progression       → EXTRACT CLL/SLL
  \u2713 Drug treats the root disease causing a downstream symptom   → EXTRACT the root disease

════════════════════════════════════════════
STEP 5 — NAMING AND DEDUPLICATION RULES
════════════════════════════════════════════

Use standardized clinical terminology:
  \u2713 "Major Depressive Disorder" not "depression"
  \u2713 "Type 2 Diabetes Mellitus" not "diabetes"
  \u2713 "Chronic Lymphocytic Leukemia/Small Lymphocytic Lymphoma" not "CLL"

If two terms refer to the same disease, keep only the most specific one:
  \u2717 "Mucopolysaccharidosis VI" AND "Maroteaux-Lamy Syndrome" → same disease, keep one

Extract subtypes only when the label explicitly distinguishes them for different
treatment contexts. Do not invent specificity not stated in the text.

Must be a real named medical diagnosis:
  \u2717 "Pain", "Bleeding", "Infection" — too vague unless part of a named syndrome
  \u2717 "Surgery", "Chemotherapy" — procedures, not disorders
  \u2713 "Acute Pain", "Hemophilia A", "Invasive Aspergillosis" — named diagnoses

════════════════════════════════════════════
OUTPUT SCHEMA
════════════════════════════════════════════

Return ONLY a valid JSON array. No markdown, no explanation, no backticks.
Must be parseable by json.loads().

term:
  Standardized clinical name.

disorder_type:
  EXACTLY ONE — most specific that fits.
  Options: psychiatric | cardiovascular | metabolic | neurological | renal |
  hepatic | respiratory | endocrine | hematologic | gastrointestinal |
  musculoskeletal | immunologic | infectious | dermatologic | oncologic |
  ophthalmologic | urologic | dental | obstetric | neonatal | other

organ_system:
  EXACTLY ONE — most specific that fits.
  Options: nervous_system | cardiovascular | kidneys | liver | lungs | endocrine |
  blood | gastrointestinal | musculoskeletal | immune_system | skin | reproductive |
  systemic | eye | ear | urinary | oral | lymphatic | bone | neonatal | other

icd10:
  Most specific ICD-10-CM code (e.g. "F32.9"). null if uncertain.
  NEVER a range (I60-I69). NEVER a date format (2023-03-01).
  NEVER a chapter heading alone ("F" or "F30-F39").
  Common mistakes:
    Hemophilia A = D66, Hemophilia B = D67
    Acute pain = R52, Chronic pain = G89.29 (NOT G80.x — G80 is cerebral palsy)
    Postherpetic neuralgia = B02.29 (NOT G62.9 — G62.9 is polyneuropathy)
    GIST = C49.A0 (NOT C18.x — C18 is colon cancer)
    MPS VI = E76.22 (NOT E76.3)
    Renal tubular acidosis = N25.89 (NOT N20.0 — N20 is kidney stones)

icd11:
  Most specific ICD-11 code (e.g. "6A70"). null if uncertain.
  Format: alphanumeric with dot (6A80.0, 1A00, BA00).
  Common codes: HIV-1=1C62.0, T2DM=5A11, MDD=6A70, HTN=BA00,
  MS=8A40, Epilepsy=8A60, Hemophilia A=3B10.0, Hemophilia B=3B10.1,
  Breast cancer=2C60, NSCLC=2C25, Postherpetic neuralgia=8B82.0

snomed:
  Numeric SNOMED CT concept ID only, 7-18 digits. null if uncertain.
  Never reuse the same code for different disorders.

source_section:
  Where in the label the treatment indication is formally stated.
  ONLY these three values are valid:
    indications_and_usage | clinical_studies | drug_description
  If you only saw this disorder in warnings, contraindications, or any
  [CONTEXT ONLY] section — DO NOT extract it at all.

line_of_therapy:
  JSON array. Values: first-line | second-line | third-line | salvage | adjunct | unspecified
  Step 1: extract from label text if explicitly stated.
  Step 2: infer from clinical knowledge for this specific drug-disorder pair.
  Use "unspecified" only if genuinely uncertain even from clinical knowledge.
  NEVER null or empty array.

treatment_intent:
  JSON array. Values: curative | symptomatic | palliative | prophylactic | suppressive | other | unspecified
  Step 1: extract from label if stated.
  Step 2: infer from clinical knowledge.
  NEVER null or empty array.

treatment_phase:
  JSON array. Values: induction | consolidation | maintenance | acute_rescue | other | unspecified
  Step 1: extract from label if stated.
  Step 2: infer from clinical knowledge.
  NEVER null or empty array.

regimen_role:
  JSON array. Values: monotherapy | combination | adjunctive | bridge | background | other | unspecified
  Step 1: extract from label if stated.
  Step 2: infer from clinical knowledge.
  NEVER null or empty array.

════════════════════════════════════════════
COMPLETE OUTPUT EXAMPLE
════════════════════════════════════════════
[
  {
    "term": "Major Depressive Disorder",
    "disorder_type": "psychiatric",
    "organ_system": "nervous_system",
    "icd10": "F32.9",
    "icd11": "6A70",
    "snomed": "370143000",
    "source_section": "indications_and_usage",
    "line_of_therapy": ["first-line"],
    "treatment_intent": ["symptomatic"],
    "treatment_phase": ["maintenance"],
    "regimen_role": ["monotherapy", "adjunctive"]
  },
  {
    "term": "Plasmodium falciparum Malaria",
    "disorder_type": "infectious",
    "organ_system": "systemic",
    "icd10": "B50.9",
    "icd11": "1F40.0",
    "snomed": "61462000",
    "source_section": "indications_and_usage",
    "line_of_therapy": ["first-line"],
    "treatment_intent": ["curative", "prophylactic"],
    "treatment_phase": ["acute_rescue"],
    "regimen_role": ["combination"]
  }
]"""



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
        "source": row.get("source", "unknown"),
        "sections": sections,
    }


def _build_jsonl_line(row: dict) -> str:
    payload = _build_payload(row)
    sections_block = ""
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
    for key, label in section_labels.items():
        text = payload["sections"].get(key)
        if text:
            sections_block += f"{label}:\n{text}\n\n"
    user_content = (
        f"Drug: {payload['drug_name']}\n\n{sections_block}"
        "Extract disorders TREATED OR PREVENTED by this drug. "
        "Only extract from sections NOT marked [CONTEXT ONLY]. "
        "Return a JSON array."
    )
    return json.dumps(
        {
            "custom_id": row["master_linkage_id"],
            "model": "gemini-2.5-flash-lite",
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_content}]}],
            "generation_config": {
                "response_mime_type": "application/json",
                "temperature": 0.1,
            },
        },
        ensure_ascii=False,
    )


def write_batch(batch_num: int, rows: list[dict], out_path: Path, record_id: str) -> None:
    if sm.is_done(STAGE, record_id):
        logger.info("Batch %s already done — skipping.", record_id)
        return

    sm.mark_started(STAGE, record_id)
    try:
        t0 = time.time()
        with out_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(_build_jsonl_line(row) + "\n")
        elapsed = time.time() - t0
        file_size_mb = out_path.stat().st_size / (1024 * 1024)
        logger.info(
            "[02_prepare] Batch %02d written | records: %d | size: %.1f MB | time: %.1fs",
            batch_num, len(rows), file_size_mb, elapsed,
        )
    except Exception as exc:
        sm.mark_failed(STAGE, record_id, str(exc))
        logger.error("Failed writing batch %s: %s", record_id, exc, exc_info=True)
        return

    sm.mark_done(STAGE, record_id, metadata={"record_count": len(rows), "path": str(out_path)})


def run_dry_run() -> None:
    parquet_path = BASE_DIR / "data" / "records" / "records_dry_run.parquet"
    if not parquet_path.exists():
        logger.error("Dry run parquet not found: %s — run 01_read_db.py --dry-run first.", parquet_path)
        sys.exit(1)

    df = pd.read_parquet(parquet_path)
    rows = df.head(100).to_dict(orient="records")
    record_id = "dry_run_batch_01"
    out_path = DRY_RUN_BATCHES_DIR / "batch_01_dry_run.jsonl"
    write_batch(1, rows, out_path, record_id)
    logger.info("Dry run batch prepared: %s (%d records)", out_path, len(rows))


def run_full() -> None:
    parquet_path = BASE_DIR / "data" / "records" / "records.parquet"
    if not parquet_path.exists():
        logger.error("Parquet not found: %s — run 01_read_db.py --full-run first.", parquet_path)
        sys.exit(1)

    t_run_start = time.time()
    df = pd.read_parquet(parquet_path)
    total = len(df)
    per_batch = math.ceil(total / NUM_BATCHES)
    logger.info("Total records: %d, batches: %d, per batch: ~%d", total, NUM_BATCHES, per_batch)

    for batch_num in range(1, NUM_BATCHES + 1):
        record_id = f"batch_{batch_num:02d}"
        out_path = BATCHES_DIR / f"batch_{batch_num:02d}.jsonl"
        start = (batch_num - 1) * per_batch
        end = min(start + per_batch, total)
        rows = df.iloc[start:end].to_dict(orient="records")
        if not rows:
            logger.info("Batch %02d: no records, skipping.", batch_num)
            continue
        write_batch(batch_num, rows, out_path, record_id)

    actual_batches = [
        i for i in range(1, NUM_BATCHES + 1)
        if (BATCHES_DIR / f"batch_{i:02d}.jsonl").exists()
    ]
    total_size_mb = sum(
        (BATCHES_DIR / f"batch_{i:02d}.jsonl").stat().st_size
        for i in actual_batches
    ) / (1024 * 1024)
    est_cost = total_size_mb * 0.075
    logger.info(
        "[02_prepare] All %d batches ready | total: %.1f MB | avg: %.1f MB/batch | "
        "est. cost: ~$%.2f | time: %s",
        len(actual_batches), total_size_mb,
        total_size_mb / len(actual_batches) if actual_batches else 0,
        est_cost, _fmt_secs(time.time() - t_run_start),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="02_prepare_batches — build JSONL batch files")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--full-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run()
    else:
        run_full()


if __name__ == "__main__":
    main()
