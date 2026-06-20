-- 00_create_tables.sql
-- Creates drugdb schema and all pipeline tables + indexes

CREATE SCHEMA IF NOT EXISTS drugdb;

CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS drugdb.drug_disorders (
    id                  SERIAL PRIMARY KEY,
    master_linkage_id   UUID NOT NULL
                        REFERENCES public."DrugMasterLinkage"(master_linkage_id),
    term                TEXT NOT NULL,
    disorder_type       TEXT,
    organ_system        TEXT,
    icd10               TEXT,
    snomed              TEXT,
    source_section      TEXT,
    line_of_therapy     TEXT[],
    treatment_intent    TEXT[],
    treatment_phase     TEXT[],
    regimen_role        TEXT[],
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (master_linkage_id, term)
);

CREATE INDEX IF NOT EXISTS idx_drug_disorders_mlid
    ON drugdb.drug_disorders(master_linkage_id);
CREATE INDEX IF NOT EXISTS idx_drug_disorders_term
    ON drugdb.drug_disorders USING GIN(term gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_drug_disorders_icd10
    ON drugdb.drug_disorders(icd10);
CREATE INDEX IF NOT EXISTS idx_drug_disorders_snomed
    ON drugdb.drug_disorders(snomed);

CREATE TABLE IF NOT EXISTS drugdb.drug_disorder_sources (
    id              SERIAL PRIMARY KEY,
    disorder_id     INTEGER NOT NULL
                    REFERENCES drugdb.drug_disorders(id) ON DELETE CASCADE,
    source_section  TEXT NOT NULL,
    source          TEXT,
    source_excerpt  TEXT,
    UNIQUE (disorder_id, source_section)
);

CREATE INDEX IF NOT EXISTS idx_dds_disorder_id
    ON drugdb.drug_disorder_sources(disorder_id);
CREATE INDEX IF NOT EXISTS idx_dds_source_section
    ON drugdb.drug_disorder_sources(source_section);

CREATE TABLE IF NOT EXISTS drugdb.pipeline_state (
    id                  SERIAL PRIMARY KEY,
    stage               TEXT NOT NULL,
    record_id           TEXT,
    status              TEXT NOT NULL,
    attempt_count       INT DEFAULT 0,
    started_at          TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ,
    error_message       TEXT,
    metadata            JSONB,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(stage, record_id)
);

CREATE INDEX IF NOT EXISTS idx_ps_stage_status
    ON drugdb.pipeline_state(stage, status);
