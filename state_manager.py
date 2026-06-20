"""
state_manager.py — Central pipeline state management backed by PostgreSQL.

All pipeline scripts import this module. Thread-safe via per-call connections.
"""

import json
import logging
import os
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Optional

import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env", override=True)

IST = timezone(timedelta(hours=5, minutes=30))


class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        import datetime
        ct = datetime.datetime.fromtimestamp(record.created, tz=IST)
        if datefmt:
            return ct.strftime(datefmt)
        return ct.strftime('%Y-%m-%d %H:%M:%S IST')


logger = logging.getLogger(__name__)

_ist_fmt = ISTFormatter(fmt='%(asctime)s [%(name)s] [%(levelname)s] %(message)s')
for _h in logging.root.handlers:
    _h.setFormatter(_ist_fmt)

_lock = threading.Lock()


def _conn():
    url = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
    # Strip SQLAlchemy dialect (e.g. postgresql+asyncpg:// → postgresql://)
    if "://" in url:
        scheme, rest = url.split("://", 1)
        scheme = scheme.split("+")[0]
        url = f"{scheme}://{rest}"
    return psycopg2.connect(url)


def is_done(stage: str, record_id: str) -> bool:
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM drugdb.pipeline_state "
                "WHERE stage=%s AND record_id=%s AND status='done'",
                (stage, record_id),
            )
            return cur.fetchone() is not None


def mark_started(stage: str, record_id: str, metadata: Optional[dict] = None) -> None:
    meta_json = json.dumps(metadata) if metadata else None
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO drugdb.pipeline_state
                    (stage, record_id, status, attempt_count, started_at, metadata)
                VALUES (%s, %s, 'started', 1, %s, %s)
                ON CONFLICT (stage, record_id) DO UPDATE SET
                    status        = 'started',
                    attempt_count = drugdb.pipeline_state.attempt_count + 1,
                    started_at    = EXCLUDED.started_at,
                    metadata      = COALESCE(EXCLUDED.metadata, drugdb.pipeline_state.metadata),
                    error_message = NULL
                """,
                (stage, record_id, datetime.now(timezone.utc), meta_json),
            )
        conn.commit()
    logger.debug("marked started: stage=%s record_id=%s", stage, record_id)


def mark_done(stage: str, record_id: str, metadata: Optional[dict] = None) -> None:
    meta_json = json.dumps(metadata) if metadata else None
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO drugdb.pipeline_state
                    (stage, record_id, status, completed_at, metadata)
                VALUES (%s, %s, 'done', %s, %s)
                ON CONFLICT (stage, record_id) DO UPDATE SET
                    status       = 'done',
                    completed_at = EXCLUDED.completed_at,
                    metadata     = COALESCE(EXCLUDED.metadata, drugdb.pipeline_state.metadata)
                """,
                (stage, record_id, datetime.now(timezone.utc), meta_json),
            )
        conn.commit()
    logger.debug("marked done: stage=%s record_id=%s", stage, record_id)


def mark_failed(stage: str, record_id: str, error: str) -> None:
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO drugdb.pipeline_state
                    (stage, record_id, status, error_message)
                VALUES (%s, %s, 'failed', %s)
                ON CONFLICT (stage, record_id) DO UPDATE SET
                    status        = 'failed',
                    error_message = EXCLUDED.error_message
                """,
                (stage, record_id, str(error)[:2000]),
            )
        conn.commit()
    logger.warning("marked failed: stage=%s record_id=%s error=%s", stage, record_id, error)


def get_pending(stage: str, all_ids: list) -> list:
    """Return ids from all_ids that are NOT already done for this stage."""
    if not all_ids:
        return []
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT record_id FROM drugdb.pipeline_state "
                "WHERE stage=%s AND status='done' AND record_id = ANY(%s)",
                (stage, list(all_ids)),
            )
            done = {row[0] for row in cur.fetchall()}
    return [i for i in all_ids if i not in done]


def get_metadata(stage: str, record_id: str) -> Optional[dict]:
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT metadata FROM drugdb.pipeline_state "
                "WHERE stage=%s AND record_id=%s",
                (stage, record_id),
            )
            row = cur.fetchone()
    if row and row[0]:
        return row[0] if isinstance(row[0], dict) else json.loads(row[0])
    return None


def reset_stage(stage: str) -> int:
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM drugdb.pipeline_state WHERE stage=%s RETURNING id",
                (stage,),
            )
            count = cur.rowcount
        conn.commit()
    logger.info("reset stage=%s deleted %d rows", stage, count)
    return count


def get_summary() -> dict:
    with _conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT stage, status, COUNT(*) AS cnt "
                "FROM drugdb.pipeline_state "
                "GROUP BY stage, status "
                "ORDER BY stage, status"
            )
            rows = cur.fetchall()
    summary: dict = {}
    for row in rows:
        summary.setdefault(row["stage"], {})[row["status"]] = row["cnt"]
    return summary


def log_summary() -> None:
    summary = get_summary()
    logger.info("[pipeline_state] Current pipeline status:")
    stage_order = ["read_db", "prepare", "submit", "download", "insert", "test_run"]
    all_stages = stage_order + [s for s in summary if s not in stage_order]
    for stage in all_stages:
        if stage not in summary:
            continue
        counts = summary[stage]
        done = counts.get("done", 0)
        failed = counts.get("failed", 0)
        started = counts.get("started", 0)
        parts = [f"done: {done}"]
        if failed:
            parts.append(f"failed: {failed}")
        if started:
            parts.append(f"in-progress: {started}")
        logger.info("  %-15s %s", stage, " | ".join(parts))
