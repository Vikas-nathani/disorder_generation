"""
07_verify_agent_deepseek.py — Verify Agent #2: DeepSeek-V4-Flash via DeepInfra API.

Binary YES/NO verification of drug-disorder pairs using DeepSeek as an independent
second opinion. Designed to run AFTER 06_verify_agent.py (Gemini), operating on
whatever remains in the DB.

Produces a CSV report. In --full-run mode, deletes rows where verdict=NO.

Usage:
    python 07_verify_agent_deepseek.py --dry-run     # verify, print report, NO deletes
    python 07_verify_agent_deepseek.py --full-run    # verify all, delete confirmed FPs

Output:
    disorder_pipeline/logs/verify_deepseek_{TIMESTAMP}.log
    disorder_pipeline/logs/verify_deepseek_{TIMESTAMP}.csv
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from pathlib import Path

import psycopg2
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).parent / ".env", override=True)

BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DRY_RUN_DIR = BASE_DIR / "data" / "results" / "dry_run"
RESULTS_DIR = BASE_DIR / "data" / "results"

IST = timezone(timedelta(hours=5, minutes=30))
MODEL = "deepseek-ai/DeepSeek-V4-Flash"
DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"
MAX_WORKERS = 10
MAX_RETRIES = 3

TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
LOG_FILE = LOG_DIR / f"verify_deepseek_{TIMESTAMP}.log"
CSV_FILE = LOG_DIR / f"verify_deepseek_{TIMESTAMP}.csv"


class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        import datetime as dt
        ct = dt.datetime.fromtimestamp(record.created, tz=IST)
        return ct.strftime("%Y-%m-%d %H:%M:%S IST")


def _configure_logging() -> None:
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


VERIFY_SYSTEM_PROMPT = """You are a senior clinical pharmacist verifying drug-disorder mappings for a medical database.

Your task: determine whether a drug is PRESCRIBED to TREAT or PREVENT a given disorder in standard clinical practice.

ANSWER YES if:
- The drug has an FDA-approved indication for the disorder
- The drug is established standard-of-care for the disorder (even off-label if widely accepted)
- The drug is used for prophylaxis (prevention) of the disorder
- The drug is used for maintenance therapy or remission of the disorder

ANSWER NO if ANY of the following is true:
- The disorder is an ADVERSE EFFECT or SIDE EFFECT the drug can CAUSE
  (e.g., Bupropion → Seizure Disorder — drug causes seizures, it is not prescribed for them)
- The disorder is a CONTRAINDICATION — a reason NOT to give the drug
  (e.g., Labetalol → Heart Failure with low EF — contraindicated, not indicated)
- The disorder is a DOSING ADJUSTMENT context, not an indication
  (e.g., Lisinopril → Renal Impairment — dose is adjusted, drug is not treating renal impairment)
- The disorder is a RISK POPULATION WARNING — the drug is dangerous in patients who have it
- The disorder is a DOWNSTREAM COMPLICATION of the disease being treated, not the primary indication
- The disorder is a MONITORING CONDITION — clinicians watch for it, not treat it with this drug
- The disorder involves NEONATAL HARM from the drug (drug harms the neonate; not treating the neonate)
- The disorder is an immune reconstitution event (IRIS), which unmasks hidden infection
- The disorder is a lab abnormality or monitoring parameter, not a clinical condition the drug treats

CONCRETE EXAMPLES:
NO: Labetalol / Heart Failure → labetalol is avoided in decompensated HF (risk population warning)
NO: Bupropion / Seizure Disorder → bupropion lowers seizure threshold (adverse effect)
NO: Ibrutinib / Thrombocytopenia → thrombocytopenia is an ibrutinib side effect
NO: Tramadol / Neonatal Opioid Withdrawal Syndrome → neonatal harm, not treatment
NO: Lisinopril / Renal Impairment → dosing context, not an indication
NO: Naloxone / Opioid Use Disorder → naloxone reverses overdose acutely; not a treatment for OUD

YES: Gabapentin / Postherpetic Neuralgia → FDA-approved indication
YES: Labetalol / Severe Hypertension → primary indication
YES: Atovaquone-Proguanil / Plasmodium falciparum Malaria → approved for treatment and prophylaxis
YES: Ibrutinib / Chronic Lymphocytic Leukemia → primary oncology indication
YES: Metformin / Type 2 Diabetes Mellitus → primary indication
YES: Naloxone / Opioid Overdose → approved acute reversal indication

Respond ONLY with a JSON object:
{
  "verdict": "YES" or "NO",
  "confidence": "HIGH" or "MEDIUM" or "LOW",
  "reason": "one sentence clinical justification"
}

No other text. No markdown. Pure JSON only."""


def _db_connect():
    db_url = os.environ.get("DATABASE_URL", "")
    if not db_url:
        logger.error("DATABASE_URL not set in .env")
        sys.exit(1)
    parsed = urllib.parse.urlparse(db_url)
    return psycopg2.connect(
        host=parsed.hostname,
        port=parsed.port or 5432,
        dbname=parsed.path.lstrip("/"),
        user=parsed.username,
        password=urllib.parse.unquote(parsed.password or ""),
    )


def _build_drug_name_map() -> dict[str, str]:
    drug_map: dict[str, str] = {}
    for result_dir in [RESULTS_DRY_RUN_DIR, RESULTS_DIR]:
        if not result_dir.exists():
            continue
        for jsonl_file in result_dir.glob("*.jsonl"):
            try:
                with jsonl_file.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        cid = rec.get("custom_id", "")
                        drug_name = rec.get("drug_name", "")
                        if cid and drug_name:
                            drug_map[cid] = drug_name
            except Exception as exc:
                logger.warning("Failed reading %s: %s", jsonl_file, exc)
    logger.info("Drug name map: %d entries from JSONL results", len(drug_map))
    return drug_map


def _fetch_disorders(conn) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT id, master_linkage_id::text, term
            FROM drugdb.drug_disorders
            ORDER BY master_linkage_id, term
        """)
        rows = cur.fetchall()
    records = [{"id": r[0], "master_linkage_id": r[1], "term": r[2]} for r in rows]
    logger.info("Fetched %d records from DB to verify", len(records))
    return records


def verify_pair(client: OpenAI, record: dict, drug_name: str) -> dict:
    disorder_id = record["id"]
    master_linkage_id = record["master_linkage_id"]
    term = record["term"]
    user_text = f"Drug: {drug_name}\nDisorder: {term}"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": VERIFY_SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or ""
            parsed = json.loads(raw.strip())
            verdict = parsed.get("verdict", "NO").upper()
            confidence = parsed.get("confidence", "LOW").upper()
            reason = parsed.get("reason", "")
            return {
                "id": disorder_id,
                "master_linkage_id": master_linkage_id,
                "drug_name": drug_name,
                "term": term,
                "verdict": verdict,
                "confidence": confidence,
                "reason": reason,
                "error": None,
            }
        except Exception as exc:
            wait = 2 ** attempt
            logger.warning(
                "[%s] [%s / %s] Attempt %d/%d failed: %s — retrying in %ds",
                disorder_id, drug_name, term, attempt, MAX_RETRIES, exc, wait,
            )
            if attempt < MAX_RETRIES:
                time.sleep(wait)
            else:
                logger.error("[%s] All retries exhausted: %s", disorder_id, exc)
                return {
                    "id": disorder_id,
                    "master_linkage_id": master_linkage_id,
                    "drug_name": drug_name,
                    "term": term,
                    "verdict": "ERROR",
                    "confidence": "LOW",
                    "reason": str(exc),
                    "error": str(exc),
                }


def _write_csv(results: list[dict]) -> None:
    fields = ["id", "master_linkage_id", "drug_name", "term", "verdict", "confidence", "reason", "error"]
    with CSV_FILE.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    logger.info("CSV written: %s", CSV_FILE)


def _print_summary(results: list[dict], deleted: int | None = None) -> None:
    total = len(results)
    yes   = sum(1 for r in results if r["verdict"] == "YES")
    no    = sum(1 for r in results if r["verdict"] == "NO")
    errors = sum(1 for r in results if r["verdict"] == "ERROR")

    yes_h = sum(1 for r in results if r["verdict"] == "YES" and r["confidence"] == "HIGH")
    yes_m = sum(1 for r in results if r["verdict"] == "YES" and r["confidence"] == "MEDIUM")
    yes_l = sum(1 for r in results if r["verdict"] == "YES" and r["confidence"] == "LOW")
    no_h  = sum(1 for r in results if r["verdict"] == "NO" and r["confidence"] == "HIGH")
    no_m  = sum(1 for r in results if r["verdict"] == "NO" and r["confidence"] == "MEDIUM")
    no_l  = sum(1 for r in results if r["verdict"] == "NO" and r["confidence"] == "LOW")

    logger.info("=" * 60)
    logger.info("DEEPSEEK VERIFY AGENT SUMMARY")
    logger.info("=" * 60)
    logger.info("Model          : %s", MODEL)
    logger.info("Total verified : %d", total)
    logger.info("  YES (keep)   : %d (%.1f%%)", yes, yes / total * 100 if total else 0)
    logger.info("    HIGH       : %d", yes_h)
    logger.info("    MEDIUM     : %d", yes_m)
    logger.info("    LOW        : %d", yes_l)
    logger.info("  NO  (FP)     : %d (%.1f%%)", no, no / total * 100 if total else 0)
    logger.info("    HIGH       : %d", no_h)
    logger.info("    MEDIUM     : %d", no_m)
    logger.info("    LOW        : %d", no_l)
    logger.info("  ERRORS       : %d", errors)
    if deleted is not None:
        logger.info("Rows deleted   : %d", deleted)
    logger.info("=" * 60)

    no_rows = [r for r in results if r["verdict"] == "NO"]
    if no_rows:
        logger.info("\nFALSE POSITIVES (NO verdicts):")
        for r in sorted(no_rows, key=lambda x: x.get("confidence", ""), reverse=True):
            logger.info("  [%s] %s / %s — %s",
                        r["confidence"], r["drug_name"], r["term"], r["reason"])

    if errors:
        logger.info("\nERRORS:")
        for r in results:
            if r["verdict"] == "ERROR":
                logger.info("  [id=%s] %s / %s — %s",
                            r["id"], r["drug_name"], r["term"], r["error"])


def _delete_false_positives(conn, no_results: list[dict]) -> int:
    if not no_results:
        return 0
    ids = [r["id"] for r in no_results]
    with conn.cursor() as cur:
        cur.execute("DELETE FROM drugdb.drug_disorders WHERE id = ANY(%s)", (ids,))
        deleted = cur.rowcount
    conn.commit()
    return deleted


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Agent #2 — DeepSeek-V4-Flash via DeepInfra")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true",
                      help="Verify all DB rows, print report, NO deletes")
    mode.add_argument("--full-run", action="store_true",
                      help="Verify all DB rows, delete confirmed FPs (NO verdicts)")
    args = parser.parse_args()

    api_key = os.environ.get("DEEPINFRA_API_KEY", "")
    if not api_key:
        logger.error("DEEPINFRA_API_KEY not set in .env")
        sys.exit(1)

    logger.info("DeepSeek Verify Agent — mode: %s", "DRY-RUN" if args.dry_run else "FULL-RUN")
    logger.info("Model: %s | Workers: %d | Temperature: 0.0", MODEL, MAX_WORKERS)
    logger.info("Log: %s", LOG_FILE)
    logger.info("CSV: %s", CSV_FILE)

    client = OpenAI(api_key=api_key, base_url=DEEPINFRA_BASE_URL)
    conn = _db_connect()
    logger.info("Connected to PostgreSQL")

    drug_map = _build_drug_name_map()
    records = _fetch_disorders(conn)

    if not records:
        logger.warning("No records in DB to verify — run 05_parse_insert.py first.")
        conn.close()
        sys.exit(0)

    missing = [r for r in records if r["master_linkage_id"] not in drug_map]
    if missing:
        logger.warning("%d records have no drug name (will use 'unknown')", len(missing))

    results: list[dict] = []
    done = 0
    total = len(records)
    t_start = time.monotonic()

    logger.info("Starting verification of %d drug-disorder pairs with DeepSeek...", total)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_record = {
            executor.submit(
                verify_pair,
                client,
                rec,
                drug_map.get(rec["master_linkage_id"], "unknown"),
            ): rec
            for rec in records
        }
        for future in as_completed(future_to_record):
            result = future.result()
            results.append(result)
            done += 1
            if done % 10 == 0 or done == total:
                elapsed = time.monotonic() - t_start
                rate = done / elapsed if elapsed > 0 else 0
                eta = (total - done) / rate if rate > 0 else 0
                logger.info(
                    "Progress: %d/%d (%.1f/s) | ETA: %.0fs | YES: %d NO: %d ERR: %d",
                    done, total, rate, eta,
                    sum(1 for r in results if r["verdict"] == "YES"),
                    sum(1 for r in results if r["verdict"] == "NO"),
                    sum(1 for r in results if r["verdict"] == "ERROR"),
                )

    _write_csv(results)

    deleted = None
    if args.full_run:
        no_results = [r for r in results if r["verdict"] == "NO"]
        if no_results:
            logger.info("Deleting %d FP rows from drugdb.drug_disorders...", len(no_results))
            deleted = _delete_false_positives(conn, no_results)
            logger.info("Deleted %d rows (CASCADE removes sources too)", deleted)
        else:
            logger.info("No false positives found — DB unchanged.")
            deleted = 0
    else:
        no_count = sum(1 for r in results if r["verdict"] == "NO")
        logger.info("DRY-RUN: %d FPs identified — run --full-run to delete", no_count)

    _print_summary(results, deleted)

    conn.close()
    elapsed_total = time.monotonic() - t_start
    logger.info("Done in %.1fs. CSV: %s", elapsed_total, CSV_FILE)


if __name__ == "__main__":
    main()
