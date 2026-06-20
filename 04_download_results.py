"""
04_download_results.py — Download Gemini Batch results via webhook or polling.

Usage:
    python 04_download_results.py --dry-run          # poll for dry_run batch
    python 04_download_results.py --full-run          # webhook server (default)
    python 04_download_results.py --full-run --poll   # poller fallback
"""

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from datetime import timezone, timedelta
from pathlib import Path

from google import genai

import state_manager as sm

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "data" / "results"
DRY_RUN_RESULTS_DIR = RESULTS_DIR / "dry_run"
LOG_DIR = BASE_DIR / "data" / "logs"

for d in (RESULTS_DIR, DRY_RUN_RESULTS_DIR, LOG_DIR):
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

DOWNLOAD_STAGE = "download"
NUM_BATCHES = 10


def _gemini_configured():
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("GEMINI_API_KEY not set.")
        sys.exit(1)


def _get_job_id(record_id: str) -> str | None:
    meta = sm.get_metadata("submit", record_id)
    if meta:
        return meta.get("gemini_job_id")
    return None


def download_batch_result(job_id: str, out_path: Path) -> bool:
    """Download completed Gemini batch results to out_path. Returns True on success."""
    try:
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        job = client.batches.get(name=job_id)

        if job.state.name != "JOB_STATE_SUCCEEDED":
            logger.debug("Job %s state=%s — not ready.", job_id, job.state.name)
            return False

        # Download output file from GCS URI in job response
        output_uri = getattr(job, "output_uri", None) or getattr(job, "dest", None)
        if not output_uri:
            logger.warning("Job %s succeeded but no output_uri found.", job_id)
            return False

        from google.cloud import storage as gcs_storage
        # Parse gs://bucket/path
        without_scheme = output_uri[len("gs://"):]
        bucket_name, blob_path = without_scheme.split("/", 1)
        gcs_client = gcs_storage.Client()
        bucket = gcs_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        blob.download_to_filename(str(out_path))
        logger.info("Downloaded results → %s", out_path)
        return True
    except Exception as exc:
        logger.error("Download failed for job %s: %s", job_id, exc, exc_info=True)
        return False


def trigger_insert(batch_label: str, dry_run: bool) -> None:
    """Fire 05_parse_insert.py for the completed batch in a subprocess."""
    flag = "--dry-run" if dry_run else "--full-run"
    cmd = [sys.executable, str(BASE_DIR / "05_parse_insert.py"), flag, f"--batch={batch_label}"]
    logger.info("Triggering insert: %s", " ".join(cmd))
    subprocess.Popen(cmd, cwd=str(BASE_DIR))


# ---------------------------------------------------------------------------
# Polling mode
# ---------------------------------------------------------------------------

def _pending_batches(batch_record_ids: list[str]) -> list[str]:
    return [rid for rid in batch_record_ids if not sm.is_done(DOWNLOAD_STAGE, rid)]


def poll_loop(batch_record_ids: list[str], out_dir: Path, dry_run: bool) -> None:
    _gemini_configured()
    start_time = time.monotonic()
    interval = 300  # 5 min
    poll_num = 0
    total = len(batch_record_ids)

    while True:
        pending = _pending_batches(batch_record_ids)
        if not pending:
            logger.info("All batches downloaded. Poller exiting.")
            break

        poll_num += 1
        done_count = total - len(pending)
        next_check_ts = time.strftime("%H:%M:%S", time.localtime(time.time() + interval))
        logger.info(
            "[04_download] Poll #%d at %s | done: %d/%d | pending: %d | next check: %s (%ds)",
            poll_num, time.strftime("%H:%M:%S"), done_count, total, len(pending), next_check_ts, interval,
        )

        for record_id in list(pending):
            job_id = _get_job_id(record_id)
            if not job_id:
                logger.warning("No job_id for %s — still in submit stage?", record_id)
                continue

            out_path = out_dir / f"results_{record_id}.jsonl"

            if out_path.exists() and sm.is_done(DOWNLOAD_STAGE, record_id):
                continue

            sm.mark_started(DOWNLOAD_STAGE, record_id)
            t_dl = time.time()
            success = download_batch_result(job_id, out_path)
            if success:
                dl_elapsed = time.time() - t_dl
                file_size_mb = out_path.stat().st_size / (1024 * 1024) if out_path.exists() else 0
                logger.info(
                    "[04_download] %s complete | job_id: %s | downloaded in %.1fs (%.1f MB)",
                    record_id, job_id, dl_elapsed, file_size_mb,
                )
                sm.mark_done(DOWNLOAD_STAGE, record_id, metadata={"out_path": str(out_path)})
                trigger_insert(record_id, dry_run)
            else:
                sm.mark_failed(DOWNLOAD_STAGE, record_id, "not yet complete or download error")

        pending = _pending_batches(batch_record_ids)
        if not pending:
            break

        elapsed = time.monotonic() - start_time
        interval = 300 if elapsed < 3600 else 900
        logger.info("Sleeping %ds before next poll (%d batches remain)...", interval, len(pending))
        time.sleep(interval)

    wall_time = time.monotonic() - start_time
    logger.info(
        "[04_download] All %d batches downloaded | total wall time: %s",
        total, _fmt_secs(wall_time),
    )


# ---------------------------------------------------------------------------
# Webhook mode (FastAPI)
# ---------------------------------------------------------------------------

def run_webhook_server(batch_record_ids: list[str], dry_run: bool) -> None:
    try:
        from fastapi import FastAPI, Request
        import uvicorn
    except ImportError:
        logger.error("fastapi / uvicorn not installed. Run: pip install fastapi uvicorn")
        sys.exit(1)

    _gemini_configured()
    app = FastAPI()
    remaining = set(batch_record_ids)

    @app.post("/webhook/gemini-batch")
    async def gemini_webhook(request: Request):
        try:
            body = await request.json()
        except Exception:
            return {"status": "error", "detail": "invalid json"}

        job_id = body.get("name") or body.get("job_id") or body.get("jobId")
        if not job_id:
            return {"status": "ignored", "detail": "no job_id"}

        # Find matching record_id
        matched_record_id = None
        for rid in list(remaining):
            meta = sm.get_metadata("submit", rid)
            if meta and meta.get("gemini_job_id") == job_id:
                matched_record_id = rid
                break

        if not matched_record_id:
            return {"status": "ignored", "detail": "unknown job"}

        out_dir = DRY_RUN_RESULTS_DIR if dry_run else RESULTS_DIR
        out_path = out_dir / f"results_{matched_record_id}.jsonl"

        sm.mark_started(DOWNLOAD_STAGE, matched_record_id)
        success = download_batch_result(job_id, out_path)
        if success:
            sm.mark_done(DOWNLOAD_STAGE, matched_record_id, metadata={"out_path": str(out_path)})
            remaining.discard(matched_record_id)
            trigger_insert(matched_record_id, dry_run)
            logger.info("Webhook: downloaded %s. Remaining: %d", matched_record_id, len(remaining))
        else:
            sm.mark_failed(DOWNLOAD_STAGE, matched_record_id, "download failed after webhook")
            return {"status": "error", "detail": "download failed"}

        if not remaining:
            logger.info("All batches downloaded via webhook. Shutting down server.")
            asyncio.create_task(_shutdown())

        return {"status": "ok", "record_id": matched_record_id}

    async def _shutdown():
        await asyncio.sleep(1)
        os._exit(0)

    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")


# ---------------------------------------------------------------------------
# Dry run summary helper
# ---------------------------------------------------------------------------

def print_dry_run_summary(result_path: Path) -> None:
    if not result_path.exists():
        logger.warning("No result file found at %s", result_path)
        return

    disorders_all = []
    records_processed = 0
    with result_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                response_text = (
                    obj.get("response", {})
                    .get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                parsed = json.loads(response_text)
                disorders = parsed.get("disorders", [])
                disorders_all.extend(disorders)
                records_processed += 1
            except Exception:
                continue

    total = len(disorders_all)
    have_icd10 = sum(1 for d in disorders_all if d.get("icd10"))
    have_snomed = sum(1 for d in disorders_all if d.get("snomed"))
    have_both = sum(1 for d in disorders_all if d.get("icd10") and d.get("snomed"))
    have_neither = sum(1 for d in disorders_all if not d.get("icd10") and not d.get("snomed"))

    def pct(n: int) -> str:
        return f"{100 * n / total:.0f}%" if total else "0%"

    print("\n" + "=" * 80)
    print("DRY RUN SUMMARY")
    print("=" * 80)
    print(f"Total records processed  : {records_processed}")
    print(f"Total disorders extracted : {total}")
    if records_processed:
        print(f"Avg disorders / drug     : {total / records_processed:.1f}")

    print("\nICD-10 / SNOMED code coverage:")
    print(f"  With ICD-10 code   : {have_icd10:>5} / {total}  ({pct(have_icd10)})")
    print(f"  With SNOMED code   : {have_snomed:>5} / {total}  ({pct(have_snomed)})")
    print(f"  With BOTH codes    : {have_both:>5} / {total}  ({pct(have_both)})")
    print(f"  With NEITHER code  : {have_neither:>5} / {total}  ({pct(have_neither)})")

    type_counts: dict = {}
    for d in disorders_all:
        t = d.get("disorder_type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1
    print("\nDisorder type breakdown:")
    for t, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {t:<22} {cnt}")

    print("\nSample 5 extracted disorders:")
    col_term = 32
    col_icd  = 9
    col_sno  = 12
    col_type = 17
    header = (
        f"  {'Term':<{col_term}} {'ICD-10':<{col_icd}} {'SNOMED':<{col_sno}}"
        f" {'disorder_type':<{col_type}} organ_system"
    )
    print(header)
    print("  " + "-" * (col_term + col_icd + col_sno + col_type + 15))
    for d in disorders_all[:5]:
        term  = (d.get("term") or "")[:col_term]
        icd   = (d.get("icd10") or "null")[:col_icd]
        sno   = (d.get("snomed") or "null")[:col_sno]
        dtype = (d.get("disorder_type") or "?")[:col_type]
        org   = d.get("organ_system") or "?"
        print(f"  {term:<{col_term}} {icd:<{col_icd}} {sno:<{col_sno}} {dtype:<{col_type}} {org}")

    print("=" * 80 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="04_download_results — download Gemini batch results")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--full-run", action="store_true")
    parser.add_argument("--poll", action="store_true", help="Use polling instead of webhook server")
    args = parser.parse_args()

    if args.dry_run:
        batch_ids = ["dry_run_batch_01"]
        out_dir = DRY_RUN_RESULTS_DIR
        poll_loop(batch_ids, out_dir, dry_run=True)
        result_path = out_dir / "results_dry_run_batch_01.jsonl"
        print_dry_run_summary(result_path)
    else:
        batch_ids = [f"batch_{i:02d}" for i in range(1, NUM_BATCHES + 1)]
        batch_ids = _pending_batches(batch_ids)
        if not batch_ids:
            logger.info("All batches already downloaded. Nothing to do.")
            return
        if args.poll:
            poll_loop(batch_ids, RESULTS_DIR, dry_run=False)
        else:
            run_webhook_server(batch_ids, dry_run=False)


if __name__ == "__main__":
    main()
