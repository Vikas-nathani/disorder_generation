"""
03c_direct_call_deepseek.py — Extract disorders using DeepSeek-V4-Flash via DeepInfra.

Reads the same dry-run JSONL batch as 03b, calls DeepSeek instead of Gemini,
and writes results in the exact same format 05_parse_insert.py expects.

Usage:
    python 03c_direct_call_deepseek.py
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
from openai import OpenAI

load_dotenv(Path(__file__).parent / ".env", override=True)

BASE_DIR = Path(__file__).parent
BATCH_FILE = BASE_DIR / "data" / "batches" / "dry_run" / "batch_01_dry_run.jsonl"
RESULTS_DIR = BASE_DIR / "data" / "results" / "dry_run"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULT_FILE = RESULTS_DIR / "results_dry_run_batch_01.jsonl"
LOG_DIR = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "deepseek-ai/DeepSeek-V4-Flash"
DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"
MAX_WORKERS = 10
MAX_RETRIES = 3

IST = timezone(timedelta(hours=5, minutes=30))


class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        import datetime
        ct = datetime.datetime.fromtimestamp(record.created, tz=IST)
        return ct.strftime("%Y-%m-%d %H:%M:%S IST")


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
    fh = logging.FileHandler(LOG_DIR / "pipeline_deepseek.log")
    fh.setLevel(logging.INFO)
    fh.setFormatter(ISTFormatter(fmt))
    root.addHandler(fh)


_configure_logging()
logger = logging.getLogger(__name__)


def _extract_drug_name(user_text: str) -> str:
    for line in user_text.splitlines():
        if line.startswith("Drug:"):
            return line[len("Drug:"):].strip()
    return "unknown"


def call_deepseek(client: OpenAI, record: dict) -> dict:
    custom_id = record["custom_id"]
    system_text = record["system_instruction"]["parts"][0]["text"]
    user_text = record["contents"][0]["parts"][0]["text"]

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_text},
                    {"role": "user", "content": user_text},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            text = response.choices[0].message.content or "[]"
            # DeepSeek returns JSON object — extract array if wrapped
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    # Extract the array value from whatever key holds it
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


def main() -> None:
    api_key = os.environ.get("DEEPINFRA_API_KEY", "")
    if not api_key:
        logger.error("DEEPINFRA_API_KEY not set in .env")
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
    logger.info("Loaded %d records | Model: %s | Workers: %d", total, MODEL, MAX_WORKERS)

    client = OpenAI(api_key=api_key, base_url=DEEPINFRA_BASE_URL)
    results = [None] * total
    done = 0
    t_start = time.monotonic()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_idx = {
            executor.submit(call_deepseek, client, rec): i
            for i, rec in enumerate(records)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()
            done += 1
            if done % 10 == 0 or done == total:
                elapsed = time.monotonic() - t_start
                rate = done / elapsed if elapsed > 0 else 0
                eta = (total - done) / rate if rate > 0 else 0
                logger.info("Progress: %d/%d (%.0f/s) | ETA: %.0fs", done, total, rate, eta)

    with RESULT_FILE.open("w", encoding="utf-8") as out:
        for r in results:
            if r:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")

    elapsed = time.monotonic() - t_start
    logger.info("Done. %d results → %s in %.1fs", total, RESULT_FILE, elapsed)
    logger.info("Next step: python3 05_parse_insert.py --full-run --batch=dry_run_batch_01")


if __name__ == "__main__":
    main()
