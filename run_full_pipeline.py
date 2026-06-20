"""
run_full_pipeline.py — Config C Full Run Orchestrator
DeepSeek extraction → DB insert → Gemini verification, per batch, with full resume support.

Features:
  - Resumes from any interruption using pipeline_state table
  - Per-batch output: extraction JSONL + verify CSV + verify log
  - Retries indefinitely on API/network errors (no skipping)
  - Per-batch Gemini verify logs saved for future model audits

Usage:
    python run_full_pipeline.py                     # run all batches
    python run_full_pipeline.py --start-batch 5     # resume from batch 5
    python run_full_pipeline.py --dry-run-check     # just print status, no processing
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

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env", override=True)

import state_manager as sm
from google import genai
from google.genai import types
from openai import OpenAI
import psycopg2
import asyncpg
import asyncio

IST = timezone(timedelta(hours=5, minutes=30))
TIMESTAMP = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = BASE_DIR / "data" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BATCHES_DIR = BASE_DIR / "data" / "batches"

EXTRACT_WORKERS = 10
VERIFY_WORKERS = 10
DEEPSEEK_MODEL = "deepseek-ai/DeepSeek-V4-Flash"
DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"
GEMINI_MODEL = "gemini-2.5-flash-lite"
MAX_BACKOFF = 120  # seconds


# ── Logging ──────────────────────────────────────────────────────────────────

class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        import datetime as dt
        ct = dt.datetime.fromtimestamp(record.created, tz=IST)
        return ct.strftime("%Y-%m-%d %H:%M:%S IST")


def setup_logging(batch_label: str = "main") -> logging.Logger:
    fmt = "%(asctime)s [%(name)s] [%(levelname)s] %(message)s"
    logger = logging.getLogger(f"pipeline.{batch_label}")
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)

    root = logging.getLogger()
    if not root.handlers:
        root.setLevel(logging.DEBUG)
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(logging.INFO)
        sh.setFormatter(ISTFormatter(fmt))
        root.addHandler(sh)
        fh = logging.FileHandler(LOG_DIR / f"full_pipeline_{TIMESTAMP}.log")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(ISTFormatter(fmt))
        root.addHandler(fh)

    return logger


logger = setup_logging()


# ── DB helpers ────────────────────────────────────────────────────────────────

def _get_db_url() -> str:
    url = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
    if "://" in url:
        scheme, rest = url.split("://", 1)
        url = f"{scheme.split('+')[0]}://{rest}"
    return url


def _psycopg2_connect():
    url = _get_db_url()
    return psycopg2.connect(url)


# ── Retry wrapper ─────────────────────────────────────────────────────────────

def with_retry(fn, *args, stage="", max_backoff=MAX_BACKOFF, **kwargs):
    """Call fn(*args, **kwargs), retrying indefinitely on any exception."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            wait = min(5 * (2 ** min(attempt - 1, 6)), max_backoff)
            logger.warning("[%s] Attempt %d failed: %s — retrying in %ds", stage, attempt, exc, wait)
            time.sleep(wait)


# ── Stage 1: Read DB ──────────────────────────────────────────────────────────

def stage_read_db() -> None:
    if sm.is_done("read_db", "full_run"):
        logger.info("[read_db] Already done — skipping.")
        return
    logger.info("[read_db] Reading all %s records from source DB...", "4036+")
    import subprocess
    while True:
        result = subprocess.run(
            [sys.executable, str(BASE_DIR / "01_read_db.py"), "--full-run"],
            cwd=BASE_DIR
        )
        if result.returncode == 0:
            logger.info("[read_db] Done.")
            return
        logger.warning("[read_db] Failed (exit %d), retrying in 15s...", result.returncode)
        # Reset state so it reruns
        try:
            conn = _psycopg2_connect()
            with conn.cursor() as cur:
                cur.execute("DELETE FROM drugdb.pipeline_state WHERE stage='read_db' AND record_id='full_run' AND status != 'done'")
            conn.commit()
            conn.close()
        except Exception:
            pass
        time.sleep(15)


# ── Stage 2: Prepare Batches ──────────────────────────────────────────────────

def stage_prepare_batches() -> int:
    if sm.is_done("prepare_batches", "full_run"):
        batch_files = sorted(BATCHES_DIR.glob("batch_*.jsonl"))
        n = len(batch_files)
        logger.info("[prepare_batches] Already done — %d batches found.", n)
        return n
    logger.info("[prepare_batches] Splitting records into batches...")
    import subprocess
    while True:
        result = subprocess.run(
            [sys.executable, str(BASE_DIR / "02_prepare_batches.py"), "--full-run"],
            cwd=BASE_DIR
        )
        if result.returncode == 0:
            batch_files = sorted(BATCHES_DIR.glob("batch_*.jsonl"))
            n = len(batch_files)
            logger.info("[prepare_batches] Done — %d batches created.", n)
            return n
        logger.warning("[prepare_batches] Failed (exit %d), retrying in 15s...", result.returncode)
        time.sleep(15)


# ── Stage 3: DeepSeek Extraction ─────────────────────────────────────────────

def _extract_drug_name(user_text: str) -> str:
    for line in user_text.splitlines():
        if line.startswith("Drug:"):
            return line[len("Drug:"):].strip()
    return "unknown"


def _call_deepseek_one(client: OpenAI, record: dict, log: logging.Logger) -> dict:
    custom_id = record["custom_id"]
    system_text = record["system_instruction"]["parts"][0]["text"]
    user_text = record["contents"][0]["parts"][0]["text"]

    attempt = 0
    backoff = 5
    while True:
        attempt += 1
        try:
            response = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": system_text},
                    {"role": "user", "content": user_text},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            text = response.choices[0].message.content or "[]"
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    for v in parsed.values():
                        if isinstance(v, list):
                            text = json.dumps(v)
                            break
                elif isinstance(parsed, list):
                    text = json.dumps(parsed)
            except Exception:
                pass
            return {
                "custom_id": custom_id,
                "drug_name": _extract_drug_name(user_text),
                "response": {"candidates": [{"content": {"parts": [{"text": text}]}}]},
            }
        except Exception as exc:
            wait = min(backoff * (2 ** min(attempt - 1, 5)), MAX_BACKOFF)
            log.warning("[%s] DeepSeek attempt %d failed: %s — retry in %ds", custom_id, attempt, exc, wait)
            time.sleep(wait)


def stage_extract_batch(batch_num: int, batch_file: Path) -> Path:
    stage = f"deepseek_extract_batch_{batch_num:02d}"
    result_file = RESULTS_DIR / f"batch_{batch_num:02d}_results.jsonl"

    if sm.is_done(stage, stage):
        logger.info("[%s] Already done — %s exists.", stage, result_file.name)
        return result_file

    log = logging.getLogger(f"extract.{batch_num:02d}")

    records = []
    with batch_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    # Resume within batch: load already-extracted custom_ids
    done_ids: set[str] = set()
    if result_file.exists():
        with result_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                        done_ids.add(r["custom_id"])
                    except Exception:
                        pass
        if done_ids:
            log.info("[%s] Resuming — %d/%d already extracted.", stage, len(done_ids), len(records))

    pending = [r for r in records if r["custom_id"] not in done_ids]
    total = len(records)
    already_done = len(done_ids)

    if not pending:
        sm.mark_done(stage, stage)
        log.info("[%s] All %d records already extracted.", stage, total)
        return result_file

    api_key = os.environ.get("DEEPINFRA_API_KEY", "")
    client = OpenAI(api_key=api_key, base_url=DEEPINFRA_BASE_URL)

    sm.mark_started(stage, stage)
    t_start = time.monotonic()
    done_count = already_done

    with result_file.open("a", encoding="utf-8") as out_fh:
        with ThreadPoolExecutor(max_workers=EXTRACT_WORKERS) as executor:
            future_to_rec = {
                executor.submit(_call_deepseek_one, client, rec, log): rec
                for rec in pending
            }
            for future in as_completed(future_to_rec):
                result = future.result()
                out_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_fh.flush()
                done_count += 1
                if done_count % 20 == 0 or done_count == total:
                    elapsed = time.monotonic() - t_start
                    rate = (done_count - already_done) / elapsed if elapsed > 0 else 0
                    remaining = total - done_count
                    eta = remaining / rate if rate > 0 else 0
                    log.info("[%s] Progress: %d/%d (%.1f/s) | ETA: %.0fs",
                             stage, done_count, total, rate, eta)

    sm.mark_done(stage, stage)
    elapsed = time.monotonic() - t_start
    log.info("[%s] Extraction complete. %d records in %.1fs. -> %s", stage, total, elapsed, result_file.name)
    return result_file


# ── Stage 4: DB Insert ────────────────────────────────────────────────────────

def stage_insert_batch(batch_num: int, result_file: Path) -> None:
    batch_id = f"batch_{batch_num:02d}"
    stage = f"insert_{batch_id}"

    if sm.is_done("insert", batch_id):
        logger.info("[%s] Already done — skipping insert.", stage)
        return

    import subprocess
    log = logging.getLogger(f"insert.{batch_num:02d}")
    log.info("[%s] Inserting from %s...", stage, result_file.name)

    while True:
        result = subprocess.run(
            [sys.executable, str(BASE_DIR / "05_parse_insert.py"),
             "--full-run", f"--batch={batch_id}",
             f"--result-file={result_file}"],
            cwd=BASE_DIR
        )
        if result.returncode == 0:
            log.info("[%s] Insert done.", stage)
            return
        wait = 15
        log.warning("[%s] Insert failed (exit %d), retrying in %ds...", stage, result.returncode, wait)
        # Reset insert state for retry
        try:
            conn = _psycopg2_connect()
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM drugdb.pipeline_state WHERE stage='insert' AND record_id=%s AND status!='done'",
                    (batch_id,)
                )
            conn.commit()
            conn.close()
        except Exception:
            pass
        time.sleep(wait)


# ── Stage 5: Gemini Verification ─────────────────────────────────────────────

VERIFY_SYSTEM_PROMPT = """You are a senior clinical pharmacist verifying drug-disorder mappings for a medical database.

Your task: determine whether a drug is PRESCRIBED to TREAT or PREVENT a given disorder in standard clinical practice.

ANSWER YES if:
- The drug has an FDA-approved indication for the disorder
- The drug is established standard-of-care for the disorder (even off-label if widely accepted)
- The drug is used for prophylaxis (prevention) of the disorder
- The drug is used for maintenance therapy or remission of the disorder

ANSWER NO if ANY of the following is true:
- The disorder is an ADVERSE EFFECT or SIDE EFFECT the drug can CAUSE
- The disorder is a CONTRAINDICATION — a reason NOT to give the drug
- The disorder is a DOSING ADJUSTMENT context, not an indication
- The disorder is a RISK POPULATION WARNING — the drug is dangerous in patients who have it
- The disorder is a DOWNSTREAM COMPLICATION of the disease being treated, not the primary indication
- The disorder is a MONITORING CONDITION — clinicians watch for it, not treat it with this drug
- The disorder involves NEONATAL HARM from the drug
- The disorder is an immune reconstitution event (IRIS)
- The disorder is a lab abnormality or monitoring parameter

CONCRETE EXAMPLES:
NO: Labetalol / Heart Failure → avoided in decompensated HF (risk population warning)
NO: Bupropion / Seizure Disorder → lowers seizure threshold (adverse effect)
NO: Tramadol / Neonatal Opioid Withdrawal Syndrome → neonatal harm, not treatment
NO: Lisinopril / Renal Impairment → dosing context, not indication
NO: Megestrol / AIDS → treats AIDS-related wasting only; has no antiretroviral activity
NO: Fluocinonide / Diaper Rash → fluorinated steroid contraindicated in occluded diaper area

YES: Gabapentin / Postherpetic Neuralgia → FDA-approved indication
YES: Labetalol / Severe Hypertension → primary indication
YES: Atovaquone-Proguanil / Plasmodium falciparum Malaria → approved treatment and prophylaxis
YES: Ibrutinib / Chronic Lymphocytic Leukemia → primary oncology indication
YES: Caspofungin / Candida Peritonitis → FDA-approved for invasive candidiasis including peritonitis

Respond ONLY with a JSON object:
{
  "verdict": "YES" or "NO",
  "confidence": "HIGH" or "MEDIUM" or "LOW",
  "reason": "one sentence clinical justification"
}
No other text. No markdown. Pure JSON only."""


def _verify_one_gemini(client: genai.Client, record: dict, log: logging.Logger) -> dict:
    disorder_id = record["id"]
    drug_name = record["drug_name"]
    term = record["term"]
    user_text = f"Drug: {drug_name}\nDisorder: {term}"

    attempt = 0
    while True:
        attempt += 1
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_text,
                config=types.GenerateContentConfig(
                    system_instruction=VERIFY_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            raw = (response.text or "").strip()
            parsed = json.loads(raw)
            # Handle case where Gemini returns a list instead of a dict
            if isinstance(parsed, list):
                parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}
            if not isinstance(parsed, dict):
                parsed = {}
            return {
                "id": disorder_id,
                "drug_name": drug_name,
                "term": term,
                "verdict": parsed.get("verdict", "YES").upper(),
                "confidence": parsed.get("confidence", "LOW").upper(),
                "reason": parsed.get("reason", "Gemini returned unexpected format — defaulting YES"),
                "error": None,
            }
        except (AttributeError, TypeError, KeyError) as exc:
            # Code-level bug, not an API error — log and return safe default, don't retry
            log.warning("[id=%s] [%s / %s] Parse error (non-retryable): %s — defaulting YES",
                        disorder_id, drug_name, term, exc)
            return {
                "id": disorder_id,
                "drug_name": drug_name,
                "term": term,
                "verdict": "YES",
                "confidence": "LOW",
                "reason": f"Parse error: {exc} — kept as safe default",
                "error": str(exc),
            }
        except Exception as exc:
            wait = min(5 * (2 ** min(attempt - 1, 5)), MAX_BACKOFF)
            log.warning("[id=%s] [%s / %s] Gemini attempt %d failed: %s — retry in %ds",
                        disorder_id, drug_name, term, attempt, exc, wait)
            time.sleep(wait)


def stage_verify_batch(batch_num: int, batch_file: Path) -> None:
    stage_id = f"gemini_verify_batch_{batch_num:02d}"

    if sm.is_done(stage_id, stage_id):
        logger.info("[%s] Already done — skipping.", stage_id)
        return

    log = logging.getLogger(f"verify.{batch_num:02d}")

    # Load master_linkage_ids for this batch
    batch_ids: list[str] = []
    with batch_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                cid = rec.get("custom_id", "")
                if cid:
                    batch_ids.append(cid)

    if not batch_ids:
        log.warning("[%s] No batch IDs found in %s — skipping.", stage_id, batch_file.name)
        sm.mark_done(stage_id, stage_id)
        return

    # Build drug name map from results file
    result_file = RESULTS_DIR / f"batch_{batch_num:02d}_results.jsonl"
    drug_map: dict[str, str] = {}
    if result_file.exists():
        with result_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                        drug_map[r["custom_id"]] = r.get("drug_name", "unknown")
                    except Exception:
                        pass

    # Query DB for disorder rows belonging to this batch
    conn = _psycopg2_connect()
    with conn.cursor() as cur:
        cur.execute("""
            SELECT id, master_linkage_id::text, term
            FROM drugdb.drug_disorders
            WHERE master_linkage_id::text = ANY(%s)
            ORDER BY master_linkage_id, id
        """, (batch_ids,))
        rows = cur.fetchall()

    records = [
        {
            "id": r[0],
            "master_linkage_id": r[1],
            "drug_name": drug_map.get(r[1], "unknown"),
            "term": r[2],
        }
        for r in rows
    ]

    total = len(records)
    if total == 0:
        log.warning("[%s] No disorders found in DB for this batch — skipping verify.", stage_id)
        sm.mark_done(stage_id, stage_id)
        conn.close()
        return

    log.info("[%s] Verifying %d disorder pairs with Gemini...", stage_id, total)

    # Per-batch log file
    batch_ts = datetime.now(tz=IST).strftime("%Y%m%d_%H%M%S")
    batch_log_file = LOG_DIR / f"verify_batch_{batch_num:02d}_{batch_ts}.log"
    batch_csv_file = LOG_DIR / f"verify_batch_{batch_num:02d}_{batch_ts}.csv"

    batch_fh = logging.FileHandler(batch_log_file)
    batch_fh.setLevel(logging.DEBUG)
    batch_fh.setFormatter(ISTFormatter("%(asctime)s [%(levelname)s] %(message)s"))
    log.addHandler(batch_fh)

    api_key = os.environ.get("GEMINI_API_KEY", "")
    client = genai.Client(api_key=api_key)

    sm.mark_started(stage_id, stage_id)
    results: list[dict] = []
    done_count = 0
    t_start = time.monotonic()

    with ThreadPoolExecutor(max_workers=VERIFY_WORKERS) as executor:
        future_to_rec = {
            executor.submit(_verify_one_gemini, client, rec, log): rec
            for rec in records
        }
        for future in as_completed(future_to_rec):
            result = future.result()
            results.append(result)
            done_count += 1
            if done_count % 20 == 0 or done_count == total:
                elapsed = time.monotonic() - t_start
                rate = done_count / elapsed if elapsed > 0 else 0
                eta = (total - done_count) / rate if rate > 0 else 0
                yes = sum(1 for r in results if r["verdict"] == "YES")
                no = sum(1 for r in results if r["verdict"] == "NO")
                log.info("[%s] Progress: %d/%d (%.1f/s) | ETA: %.0fs | YES: %d NO: %d",
                         stage_id, done_count, total, rate, eta, yes, no)

    # Write CSV
    fields = ["id", "drug_name", "term", "verdict", "confidence", "reason", "error"]
    with batch_csv_file.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    # Delete false positives
    no_ids = [r["id"] for r in results if r["verdict"] == "NO"]
    deleted = 0
    if no_ids:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM drugdb.drug_disorders WHERE id = ANY(%s)", (no_ids,))
            deleted = cur.rowcount
        conn.commit()

    conn.close()

    # Summary
    yes = sum(1 for r in results if r["verdict"] == "YES")
    no = sum(1 for r in results if r["verdict"] == "NO")
    elapsed = time.monotonic() - t_start
    log.info("[%s] DONE — Verified: %d | YES: %d | NO: %d | Deleted: %d | Time: %.1fs",
             stage_id, total, yes, no, deleted, elapsed)
    log.info("[%s] CSV: %s", stage_id, batch_csv_file)

    # Log FPs
    no_rows = [r for r in results if r["verdict"] == "NO"]
    if no_rows:
        log.info("[%s] FALSE POSITIVES:", stage_id)
        for r in sorted(no_rows, key=lambda x: x.get("confidence", ""), reverse=True):
            log.info("  [%s] %s / %s — %s", r["confidence"], r["drug_name"], r["term"], r["reason"])

    log.removeHandler(batch_fh)
    batch_fh.close()
    sm.mark_done(stage_id, stage_id)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Config C Full Run: DeepSeek extract → Gemini verify")
    parser.add_argument("--start-batch", type=int, default=1, help="Start from batch number (1-indexed)")
    parser.add_argument("--end-batch", type=int, default=None, help="Stop after this batch number")
    parser.add_argument("--dry-run-check", action="store_true", help="Print pipeline state and exit")
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("DISORDER GENERATION — Full Pipeline (Config C)")
    logger.info("DeepSeek extraction + Gemini verification | Resume-capable")
    logger.info("=" * 70)

    if args.dry_run_check:
        _print_status()
        return

    # Stage 1: Read DB
    stage_read_db()

    # Stage 2: Prepare batches
    num_batches = stage_prepare_batches()
    if num_batches == 0:
        logger.error("No batch files found after prepare step — aborting.")
        sys.exit(1)

    end_batch = args.end_batch or num_batches
    logger.info("Processing batches %d – %d of %d total.", args.start_batch, end_batch, num_batches)

    total_extracted = 0
    total_inserted = 0
    total_verified = 0
    total_deleted = 0

    for batch_num in range(args.start_batch, end_batch + 1):
        batch_file = BATCHES_DIR / f"batch_{batch_num:02d}.jsonl"
        if not batch_file.exists():
            logger.warning("Batch file %s not found — skipping.", batch_file.name)
            continue

        logger.info("")
        logger.info("━" * 70)
        logger.info("BATCH %02d / %02d", batch_num, num_batches)
        logger.info("━" * 70)

        # Extract
        result_file = stage_extract_batch(batch_num, batch_file)

        # Insert
        stage_insert_batch(batch_num, result_file)

        # Verify
        stage_verify_batch(batch_num, batch_file)

    logger.info("")
    logger.info("=" * 70)
    logger.info("FULL PIPELINE COMPLETE")
    logger.info("Logs: %s", LOG_DIR)
    logger.info("=" * 70)


def _print_status() -> None:
    """Print completion status of all pipeline stages."""
    conn = _psycopg2_connect()
    with conn.cursor() as cur:
        cur.execute("SELECT stage, record_id, status, completed_at FROM drugdb.pipeline_state ORDER BY 1, 2")
        rows = cur.fetchall()
    conn.close()

    if not rows:
        print("No pipeline state found.")
        return

    print(f"{'Stage':<40} {'Record ID':<25} {'Status':<10} Completed")
    print("-" * 100)
    for r in rows:
        print(f"{r[0]:<40} {r[1]:<25} {r[2]:<10} {r[3] or ''}")


if __name__ == "__main__":
    main()
