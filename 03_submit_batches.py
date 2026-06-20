"""
03_submit_batches.py — Upload JSONL files to GCS and submit Gemini Batch API jobs.

Usage:
    python 03_submit_batches.py --dry-run    # submit single dry_run batch
    python 03_submit_batches.py --full-run   # submit all 15 batches concurrently
"""

import argparse
import asyncio
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

import aiohttp
from google import genai
from google.cloud import storage

import state_manager as sm

BASE_DIR = Path(__file__).parent
BATCHES_DIR = BASE_DIR / "data" / "batches"
DRY_RUN_BATCHES_DIR = BATCHES_DIR / "dry_run"
LOG_DIR = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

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

STAGE = "submit"
MAX_RETRIES = 3


def _gcs_bucket_name() -> str:
    bucket = os.environ.get("GCS_BUCKET", "")
    if not bucket:
        logger.error("GCS_BUCKET environment variable not set.")
        sys.exit(1)
    return bucket


def _gemini_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("GEMINI_API_KEY environment variable not set.")
        sys.exit(1)
    return genai.Client(api_key=api_key)


async def upload_to_gcs(local_path: Path, gcs_path: str, bucket_name: str) -> str:
    """Upload file to GCS and return gs:// URI."""
    loop = asyncio.get_event_loop()

    def _upload():
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(gcs_path)
        blob.upload_from_filename(str(local_path))
        return f"gs://{bucket_name}/{gcs_path}"

    uri = await loop.run_in_executor(None, _upload)
    logger.info("Uploaded %s → %s", local_path.name, uri)
    return uri


def submit_gemini_batch(gcs_uri: str, record_id: str) -> str:
    """Submit a Gemini batch job and return job name/id. Retries up to MAX_RETRIES."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            batch_job = client.batches.create(
                model="gemini-2.5-flash-lite",
                src=gcs_uri,
                config={"display_name": f"drugdb_{record_id}"},
            )
            job_id = batch_job.name
            logger.info("Submitted batch job: %s (record_id=%s)", job_id, record_id)
            return job_id
        except Exception as exc:
            wait = 2 ** attempt
            logger.warning(
                "Batch submit attempt %d/%d failed for %s: %s — retrying in %ds",
                attempt, MAX_RETRIES, record_id, exc, wait,
            )
            if attempt < MAX_RETRIES:
                time.sleep(wait)
            else:
                raise


async def process_batch(
    record_id: str,
    local_path: Path,
    gcs_path: str,
    bucket_name: str,
    executor: ThreadPoolExecutor,
) -> None:
    # Skip if already done or already processing
    if sm.is_done(STAGE, record_id):
        logger.info("Batch %s already submitted — skipping.", record_id)
        return

    meta = sm.get_metadata(STAGE, record_id)
    if meta and meta.get("gemini_job_id") and not sm.is_done(STAGE, record_id):
        # Has a job id but not marked done → check status rather than resubmit
        logger.info("Batch %s has existing job_id=%s — skipping resubmit.", record_id, meta.get("gemini_job_id"))
        return

    if not local_path.exists():
        logger.error("JSONL file not found: %s — skipping batch %s.", local_path, record_id)
        sm.mark_failed(STAGE, record_id, f"JSONL file missing: {local_path}")
        return

    sm.mark_started(STAGE, record_id)

    try:
        # Estimate cost from file size
        size_mb = local_path.stat().st_size / (1024 * 1024)
        logger.info("Batch %s file size: %.2f MB", record_id, size_mb)

        t_upload = time.time()
        gcs_uri = await upload_to_gcs(local_path, gcs_path, bucket_name)
        logger.info("[03_submit] %s → GCS upload done (%.1fs)", record_id, time.time() - t_upload)

        loop = asyncio.get_event_loop()
        t_submit = time.time()
        job_id = await loop.run_in_executor(executor, submit_gemini_batch, gcs_uri, record_id)
        logger.info(
            "[03_submit] %s → job submitted in %.1fs | job_id: %s",
            record_id, time.time() - t_submit, job_id,
        )

        sm.mark_done(STAGE, record_id, metadata={"gemini_job_id": job_id, "gcs_uri": gcs_uri})
    except Exception as exc:
        sm.mark_failed(STAGE, record_id, str(exc))
        logger.error("Batch %s failed: %s", record_id, exc, exc_info=True)


async def run_dry_run() -> None:
    bucket_name = _gcs_bucket_name()
    local_path = DRY_RUN_BATCHES_DIR / "batch_01_dry_run.jsonl"
    record_id = "dry_run_batch_01"
    gcs_path = "drugdb_batches/dry_run/batch_01_dry_run.jsonl"

    if not local_path.exists():
        logger.error("Dry run JSONL not found: %s — run 02_prepare_batches.py --dry-run first.", local_path)
        sys.exit(1)

    size_bytes = local_path.stat().st_size
    logger.info("Dry run: file size %.1f KB, estimated ~%d requests", size_bytes / 1024, 50)

    with ThreadPoolExecutor(max_workers=2) as executor:
        await process_batch(record_id, local_path, gcs_path, bucket_name, executor)

    logger.info("Dry run batch submitted.")


NUM_BATCHES = 10


async def run_full() -> None:
    bucket_name = _gcs_bucket_name()
    t_run_start = time.time()
    tasks = []
    with ThreadPoolExecutor(max_workers=NUM_BATCHES) as executor:
        for batch_num in range(1, NUM_BATCHES + 1):
            record_id = f"batch_{batch_num:02d}"
            local_path = BATCHES_DIR / f"batch_{batch_num:02d}.jsonl"
            gcs_path = f"drugdb_batches/batch_{batch_num:02d}.jsonl"
            tasks.append(process_batch(record_id, local_path, gcs_path, bucket_name, executor))

        await asyncio.gather(*tasks, return_exceptions=False)

    now_ist = datetime.now(IST)
    logger.info(
        "[03_submit] All %d jobs submitted | upload time: %s | submitted at: %s IST | "
        "expected completion: %s – %s IST",
        NUM_BATCHES,
        _fmt_secs(time.time() - t_run_start),
        now_ist.strftime("%Y-%m-%d %H:%M"),
        (now_ist + timedelta(hours=6)).strftime("%H:%M"),
        (now_ist + timedelta(hours=8)).strftime("%H:%M"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="03_submit_batches — upload and submit Gemini batch jobs")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--full-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        asyncio.run(run_dry_run())
    else:
        asyncio.run(run_full())


if __name__ == "__main__":
    main()
