# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
pip3 install -r requirements.txt

# Run pipeline (dry-run first, then full)
./run_pipeline.sh --dry-run
./run_pipeline.sh --full-run

# Reset a specific pipeline stage
./run_pipeline.sh --reset --stage=<stage_name>
# Stages: read_db, prepare, submit, download, insert

# Run individual scripts
python3 <script>.py              # full run
python3 <script>.py --dry-run   # preview only, no DB writes
python3 <script>.py --report-only  # write CSV but skip DB update (where supported)

# Always use python3, not python
```

## Architecture

This is a **numbered pipeline** that extracts disorder/disease terms from drug label records, maps them to standardized SNOMED CT codes, and populates a KB (Knowledge Base) running on port 8090.

### Data flow

```
DrugMasterLinkage (source DB)
  → 01_read_db.py           — extract records → data/records/*.parquet
  → 02_prepare_batches.py   — chunk into batches → data/batches/
  → 03_submit_batches.py    — submit to Gemini Batch API (GCS bucket)
  → 04_download_results.py  — poll/webhook for results → data/results/
  → 05_parse_insert.py      — parse JSONL, insert into drugdb.drug_disorders
  → [06_umls_mapper.sql]    — UMLS fallback (disabled; set ENABLE_UMLS_MAPPING=true)
  → 09_api_validate.py      — validate SNOMED via KB API (port 8090)
  → 10_snowstorm_validate.py — resolve unmatched terms via Snowstorm (port 8086)
  → 11_verify_not_in_snomed.py — ICD-10 → SNOMED map for not_in_snomed terms
  → 12_validate_snomed_codes.py
  → 13_gemini_resolve.py    — Gemini LLM fallback for still-unresolved terms
  → 14_kb_canonical_lookup.py — search KB by Gemini canonical names
  → 15_csv_snomed_verify.py
  → 16_check_disorders.py
```

`run_full_pipeline.py` is an alternative orchestrator (Config C) that runs DeepSeek extraction + Gemini verification per-batch with full resume support.

### Key infrastructure

**Database** (`drugdb` schema, PostgreSQL):
- `drug_disorders` — main table: `term`, `icd10`, `snomed`, `correct_snomed`, `api_flag`, `disorder_type`, `organ_system`, plus therapy metadata arrays
- `pipeline_state` — idempotency tracker: `(stage, record_id)` → `status` (started/done/failed)
- `drug_disorder_sources` — source excerpts per disorder

**`state_manager.py`** — imported by every script; provides `is_done()`, `mark_done()`, `mark_failed()`, `get_pending()`, `reset_stage()`. All pipeline scripts skip already-done records using this.

### External services

| Service | URL | Purpose |
|---|---|---|
| Disorder KB API | `http://94.136.190.149:8090` | Primary SNOMED lookup (`/disorder/snomed/{id}`, `/disorder/name/{term}`, `/disorder/autocomplete?q=`) |
| Snowstorm (SNOMED CT) | `http://94.136.190.149:8086` | Official SNOMED CT server (`/browser/MAIN/concepts/{id}`, `/MAIN/members` for ICD-10 map) |
| Gemini Batch API | GCS bucket | LLM extraction and verification |

### `api_flag` values (progression)

Terms in `drug_disorders` are classified by `api_flag` as they move through validation:

| Flag | Meaning |
|---|---|
| `correct` | SNOMED confirmed, term matches KB |
| `new_snomed` | Found in KB by name, SNOMED updated |
| `icd10_verified` | Resolved via ICD-10 → SNOMED map |
| `snowstorm_found` | Matched in Snowstorm by exact term |
| `snowstorm_simplified` | Matched after stripping qualifiers |
| `gemini_resolved` | Resolved by Gemini LLM |
| `snomed_code_valid` | Code valid in Snowstorm |
| `csv_accepted` | Accepted from CSV source |
| `manual` | Manually set |
| `not_in_snomed` | Not found anywhere |
| `not_a_disorder` | Excluded — not a clinical disorder |

### Logs

All scripts write timestamped logs to `logs/` and CSVs for verification results. All timestamps use IST (UTC+5:30).
