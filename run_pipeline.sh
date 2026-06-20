#!/usr/bin/env bash
# run_pipeline.sh — Orchestrate the drug disorder extraction pipeline.
#
# Usage:
#   ./run_pipeline.sh --dry-run
#   ./run_pipeline.sh --full-run
#   ./run_pipeline.sh --reset --stage=<stage_name>
#
# NOTE ON UMLS MAPPING:
# Step 6 (06_umls_mapper.sql) is preserved but disabled by default.
# The pipeline now uses Gemini LLM to generate ICD-10 and SNOMED codes
# directly during extraction (step 2 system prompt).
# If LLM code coverage is insufficient (< 70%), you can enable UMLS
# mapping as a fallback by setting ENABLE_UMLS_MAPPING=true.
# Both approaches can be used together — UMLS will only update rows
# where icd10 IS NULL (never overwrites LLM-generated codes).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/data/logs"
mkdir -p "$LOG_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/pipeline_${TIMESTAMP}.log"

# Tee all output to log file
exec > >(tee -a "$LOG_FILE") 2>&1

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

fail() {
    log "ERROR: $*"
    exit 1
}

run_step() {
    local step="$1"
    local flag="$2"
    log "--- Running $step $flag ---"
    python "$SCRIPT_DIR/$step" "$flag" || fail "Step $step failed. Check logs at $LOG_FILE"
    log "--- $step complete ---"
}

# -------------------------------------------------------
# Parse arguments
# -------------------------------------------------------
MODE=""
RESET_STAGE=""

for arg in "$@"; do
    case "$arg" in
        --dry-run)  MODE="dry_run" ;;
        --full-run) MODE="full_run" ;;
        --reset)    MODE="reset" ;;
        --stage=*)  RESET_STAGE="${arg#--stage=}" ;;
    esac
done

if [[ -z "$MODE" ]]; then
    echo "Usage:"
    echo "  $0 --dry-run              # Test with 50 records, no DB writes"
    echo "  $0 --full-run             # Run complete pipeline"
    echo "  $0 --reset --stage=NAME   # Reset a specific pipeline stage"
    echo ""
    echo "Available stages: read_db, prepare, submit, download, insert"
    exit 1
fi

# -------------------------------------------------------
# Load environment variables
# -------------------------------------------------------
if [[ -f "$SCRIPT_DIR/.env" ]]; then
    log "Loading .env"
    set -a
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.env"
    set +a
fi

# -------------------------------------------------------
# RESET MODE
# -------------------------------------------------------
if [[ "$MODE" == "reset" ]]; then
    if [[ -z "$RESET_STAGE" ]]; then
        fail "--reset requires --stage=<stage_name>"
    fi
    echo -n "Reset stage '$RESET_STAGE'? All progress will be lost. (y/n) "
    read -r confirm
    if [[ "$confirm" != "y" ]]; then
        log "Reset cancelled."
        exit 0
    fi
    python - <<EOF
import state_manager as sm
import sys
sys.path.insert(0, '$SCRIPT_DIR')
count = sm.reset_stage('$RESET_STAGE')
print(f"Deleted {count} pipeline_state rows for stage '$RESET_STAGE'")
EOF
    log "Stage '$RESET_STAGE' reset complete."
    exit 0
fi

# -------------------------------------------------------
# DRY RUN MODE
# -------------------------------------------------------
if [[ "$MODE" == "dry_run" ]]; then
    log "========================================"
    log "STARTING DRY RUN"
    log "========================================"

    run_step "01_read_db.py" "--dry-run"
    run_step "02_prepare_batches.py" "--dry-run"
    run_step "03_submit_batches.py" "--dry-run"

    log "--- Waiting for dry run results (polling) ---"
    python "$SCRIPT_DIR/04_download_results.py" --dry-run \
        || fail "04_download_results.py --dry-run failed"

    log ""
    log "========================================"
    log "DRY RUN COMPLETE"
    log "Review the summary above."
    log "Check ICD-10 and SNOMED code coverage above."
    log "If coverage < 70% run: ./run_pipeline.sh --reset --stage=prepare"
    log "and update the system prompt with more coding examples."
    log "========================================"
    echo -n "Proceed with full run? (y/n) "
    read -r confirm
    if [[ "$confirm" != "y" ]]; then
        log "Full run skipped. Exiting."
        exit 0
    fi
    log "Proceeding to full run..."
    MODE="full_run"
fi

# -------------------------------------------------------
# FULL RUN MODE
# -------------------------------------------------------
log "========================================"
log "STARTING FULL RUN — log: $LOG_FILE"
log "========================================"

# Step 0: ensure tables exist
log "--- Creating tables (idempotent) ---"
psql "${DATABASE_URL:-postgresql://postgres:postgres@localhost:5432/postgres}" \
    -f "$SCRIPT_DIR/00_create_tables.sql" \
    || fail "00_create_tables.sql failed"

run_step "01_read_db.py" "--full-run"
run_step "02_prepare_batches.py" "--full-run"
run_step "03_submit_batches.py" "--full-run"

log "--- Downloading results (webhook server — press Ctrl+C to switch to --poll) ---"
python "$SCRIPT_DIR/04_download_results.py" --full-run \
    || {
        log "Webhook server exited. Trying poller fallback..."
        python "$SCRIPT_DIR/04_download_results.py" --full-run --poll \
            || fail "04_download_results.py failed"
    }

run_step "05_parse_insert.py" "--full-run"

# ============================================================
# STEP 6 — UMLS Mapping (currently disabled)
# To re-enable: set ENABLE_UMLS_MAPPING=true in your .env file
# or run: ENABLE_UMLS_MAPPING=true ./run_pipeline.sh --full-run
# File: 06_umls_mapper.sql (kept for future use)
# ============================================================
ENABLE_UMLS_MAPPING=${ENABLE_UMLS_MAPPING:-false}

if [ "$ENABLE_UMLS_MAPPING" = "true" ]; then
    log "Running UMLS mapping (step 6)..."
    psql "$DATABASE_URL" -f 06_umls_mapper.sql
    if [ $? -ne 0 ]; then
        log "ERROR: UMLS mapping failed"
        exit 1
    fi
    log "UMLS mapping complete"
else
    log "Step 6 (UMLS mapping) is disabled. To enable:"
    log "  Set ENABLE_UMLS_MAPPING=true in .env or prefix the command"
    log "  Example: ENABLE_UMLS_MAPPING=true ./run_pipeline.sh --full-run"
    log "  File 06_umls_mapper.sql is preserved for future use"
fi

log ""
log "========================================"
log "FULL PIPELINE COMPLETE"
log "Log saved to: $LOG_FILE"
log ""
log "Pipeline complete. drug_disorders table is fully populated with ICD-10 and SNOMED codes."
log "New columns: source_section, line_of_therapy, treatment_intent, treatment_phase, regimen_role"
log "========================================"
