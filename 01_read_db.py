"""
01_read_db.py — Extract drug label records from PostgreSQL and save as Parquet.

Usage:
    python 01_read_db.py --dry-run    # first 50 records → records_dry_run.parquet
    python 01_read_db.py --full-run   # all records      → records.parquet
"""

import argparse
import io
import logging
import os
import sys
import time
from datetime import timezone, timedelta
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

import pandas as pd
import psycopg2
import state_manager as sm

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "records"
LOG_DIR = BASE_DIR / "data" / "logs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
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

STAGE = "read_db"

QUERY = """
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
"""

DRY_RUN_QUERY = QUERY.rstrip() + "\nLIMIT 100"


def run(dry_run: bool) -> None:
    record_id = "dry_run" if dry_run else "full_run"
    out_file = DATA_DIR / ("records_dry_run.parquet" if dry_run else "records.parquet")

    if sm.is_done(STAGE, record_id):
        logger.info("Stage '%s' record_id='%s' already done — skipping.", STAGE, record_id)
        return

    sm.mark_started(STAGE, record_id)

    db_url = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
    if "://" in db_url:
        _scheme, _rest = db_url.split("://", 1)
        db_url = f"{_scheme.split('+')[0]}://{_rest}"
    query = DRY_RUN_QUERY if dry_run else QUERY

    logger.info("Connecting to database...")
    try:
        t_start = time.time()
        conn = psycopg2.connect(db_url)
        cur = conn.cursor()

        logger.info("Executing query (dry_run=%s)...", dry_run)
        copy_sql = f"COPY ({query}) TO STDOUT WITH (FORMAT CSV, HEADER TRUE, FORCE_QUOTE *)"

        buf = io.StringIO()
        cur.copy_expert(copy_sql, buf)
        buf.seek(0)

        logger.info("Parsing CSV into DataFrame...")
        df = pd.read_csv(buf, dtype=str, keep_default_na=False)
        df.replace("", None, inplace=True)

        n = len(df)
        logger.info("Read %d records.", n)
        df.to_parquet(out_file, index=False)

        elapsed = time.time() - t_start
        file_size_mb = out_file.stat().st_size / (1024 * 1024)
        new_section_cols = [
            "drug_description", "geriatric_use", "pediatric_use",
            "use_in_specific_populations", "clinical_studies",
            "pharmacokinetics", "mechanism_of_action", "clinical_pharmacology",
        ]
        has_indications  = df["indications"].notna().sum()
        has_contra       = df["contraindications"].notna().sum()
        has_warnings     = df["warnings"].notna().sum()
        has_pregnancy    = df["use_in_pregnancy"].notna().sum()
        logger.info(
            "[01_read_db] Read complete | records: %d | time: %s | file: %.1f MB",
            n, _fmt_secs(elapsed), file_size_mb,
        )
        logger.info(
            "[01_read_db] Core sections — indications: %d/%d (%.1f%%) | contraindications: %d/%d (%.1f%%) | "
            "warnings: %d/%d (%.1f%%) | use_in_pregnancy: %d/%d (%.1f%%)",
            has_indications, n, 100 * has_indications / n if n else 0,
            has_contra, n, 100 * has_contra / n if n else 0,
            has_warnings, n, 100 * has_warnings / n if n else 0,
            has_pregnancy, n, 100 * has_pregnancy / n if n else 0,
        )
        for col in new_section_cols:
            cnt = df[col].notna().sum() if col in df.columns else 0
            logger.info(
                "[01_read_db] New section %-30s %d/%d (%.1f%%)",
                col + ":", cnt, n, 100 * cnt / n if n else 0,
            )

        cur.close()
        conn.close()
    except Exception as exc:
        sm.mark_failed(STAGE, record_id, str(exc))
        logger.error("Failed: %s", exc, exc_info=True)
        sys.exit(1)

    sm.mark_done(STAGE, record_id, metadata={"row_count": len(df), "output_file": str(out_file)})
    logger.info("Stage '%s' complete. %d records saved.", STAGE, len(df))


def main() -> None:
    parser = argparse.ArgumentParser(description="01_read_db — extract drug label records")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="Extract first 50 records only")
    group.add_argument("--full-run", action="store_true", help="Extract all records")
    args = parser.parse_args()
    run(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
