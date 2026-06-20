"""
03b_direct_call_dry_run.py — Call Gemini API directly for dry-run (no GCS needed).

Reads the prepared dry-run JSONL batch, calls gemini-2.5-flash-lite for each
record concurrently, and writes results in the same format 05_parse_insert.py
expects from a Gemini batch download.

Usage:
    python 03b_direct_call_dry_run.py
"""

import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timezone, timedelta
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(Path(__file__).parent / ".env", override=True)

BASE_DIR = Path(__file__).parent
BATCH_FILE = BASE_DIR / "data" / "batches" / "dry_run" / "batch_01_dry_run.jsonl"
RESULTS_DIR = BASE_DIR / "data" / "results" / "dry_run"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULT_FILE = RESULTS_DIR / "results_dry_run_batch_01.jsonl"
LOG_DIR = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

IST = timezone(timedelta(hours=5, minutes=30))


class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        import datetime
        ct = datetime.datetime.fromtimestamp(record.created, tz=IST)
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


_configure_logging()
logger = logging.getLogger(__name__)

MAX_WORKERS = 5
MAX_RETRIES = 3


def call_gemini(client: genai.Client, record: dict) -> dict:
    """Call Gemini API for one record. Returns result-format dict."""
    custom_id = record["custom_id"]
    system_text = record["system_instruction"]["parts"][0]["text"]
    user_text = record["contents"][0]["parts"][0]["text"]
    gen_cfg = record.get("generation_config", {})

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=record.get("model", "gemini-2.5-flash-lite"),
                contents=user_text,
                config=types.GenerateContentConfig(
                    system_instruction=system_text,
                    response_mime_type=gen_cfg.get("response_mime_type", "application/json"),
                    temperature=gen_cfg.get("temperature", 0.1),
                ),
            )
            text = response.text or ""
            return {
                "custom_id": custom_id,
                "drug_name": _extract_drug_name(user_text),
                "response": {
                    "candidates": [{
                        "content": {
                            "parts": [{"text": text}]
                        }
                    }]
                },
            }
        except Exception as exc:
            wait = 2 ** attempt
            logger.warning(
                "[%s] Attempt %d/%d failed: %s — retrying in %ds",
                custom_id, attempt, MAX_RETRIES, exc, wait,
            )
            if attempt < MAX_RETRIES:
                time.sleep(wait)
            else:
                logger.error("[%s] All retries exhausted: %s", custom_id, exc)
                return {
                    "custom_id": custom_id,
                    "drug_name": _extract_drug_name(user_text),
                    "error": str(exc),
                    "response": {"candidates": [{"content": {"parts": [{"text": "[]"}]}}]},
                }


def _extract_drug_name(user_text: str) -> str:
    for line in user_text.splitlines():
        if line.startswith("Drug:"):
            return line[len("Drug:"):].strip()
    return "unknown"


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("GEMINI_API_KEY not set in .env")
        sys.exit(1)

    if not BATCH_FILE.exists():
        logger.error("Batch file not found: %s — run 02_prepare_batches.py --dry-run first.", BATCH_FILE)
        sys.exit(1)

    records = []
    with BATCH_FILE.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    total = len(records)
    logger.info("Loaded %d records from %s", total, BATCH_FILE.name)
    logger.info("Calling Gemini API with %d workers...", MAX_WORKERS)

    client = genai.Client(api_key=api_key)
    results = [None] * total
    done = 0
    t_start = time.monotonic()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_idx = {
            executor.submit(call_gemini, client, rec): i
            for i, rec in enumerate(records)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()
            done += 1
            if done % 5 == 0 or done == total:
                elapsed = time.monotonic() - t_start
                rate = done / elapsed if elapsed > 0 else 0
                eta = (total - done) / rate if rate > 0 else 0
                logger.info(
                    "Progress: %d/%d (%.0f/s) | ETA: %.0fs",
                    done, total, rate, eta,
                )

    with RESULT_FILE.open("w", encoding="utf-8") as out:
        for r in results:
            if r:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")

    elapsed = time.monotonic() - t_start
    logger.info(
        "Done. %d results written to %s in %.1fs",
        total, RESULT_FILE, elapsed,
    )
    logger.info("Next step: python3 05_parse_insert.py --dry-run --batch=dry_run_batch_01")


if __name__ == "__main__":
    main()
