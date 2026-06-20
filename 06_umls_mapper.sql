-- 06_umls_mapper.sql
-- Map drug_disorders.term to ICD-10 and SNOMED codes via UMLS MRCONSO.
-- Assumes mrconso table exists in the public (or accessible) schema.
-- Safe to run multiple times — all UPDATEs use WHERE icd10 IS NULL / WHERE snomed IS NULL.

-- ============================================================
-- 1. Pre-mapping coverage check
-- ============================================================
SELECT
    COUNT(*) AS total_disorders,
    COUNT(icd10) AS have_icd10,
    COUNT(snomed) AS have_snomed,
    COUNT(*) - COUNT(icd10) AS missing_icd10,
    COUNT(*) - COUNT(snomed) AS missing_snomed
FROM drugdb.drug_disorders;

-- ============================================================
-- 2. Create indexes on mrconso if not present
-- ============================================================
CREATE INDEX IF NOT EXISTS idx_mrconso_lower_str
    ON mrconso(lower(str))
    WHERE lat = 'ENG' AND suppress = 'N';

CREATE INDEX IF NOT EXISTS idx_mrconso_cui_sab_tty
    ON mrconso(cui, sab, tty)
    WHERE suppress = 'N';

-- ============================================================
-- 3. Materialized view: preferred ICD-10 + SNOMED per CUI
-- ============================================================
CREATE MATERIALIZED VIEW IF NOT EXISTS umls_icd10_snomed AS
SELECT
    m_eng.cui,
    m_eng.str                      AS preferred_str,
    icd.code                        AS icd10_code,
    snomed.code                     AS snomed_code
FROM mrconso m_eng
LEFT JOIN mrconso icd
    ON icd.cui = m_eng.cui
    AND icd.sab = 'ICD10CM'
    AND icd.tty IN ('PT', 'HT')
    AND icd.suppress = 'N'
    AND icd.lat = 'ENG'
LEFT JOIN mrconso snomed
    ON snomed.cui = m_eng.cui
    AND snomed.sab = 'SNOMEDCT_US'
    AND snomed.tty IN ('PT', 'SY')
    AND snomed.suppress = 'N'
    AND snomed.lat = 'ENG'
WHERE
    m_eng.lat = 'ENG'
    AND m_eng.suppress = 'N'
    AND m_eng.tty IN ('PT', 'SY', 'HT')
WITH NO DATA;

-- Refresh (idempotent — populate if empty, no-op structure-wise)
REFRESH MATERIALIZED VIEW umls_icd10_snomed;

CREATE INDEX IF NOT EXISTS idx_umls_mv_lower_str
    ON umls_icd10_snomed(lower(preferred_str));

-- ============================================================
-- 4. Direct string match — ICD-10
-- ============================================================
UPDATE drugdb.drug_disorders dd
SET icd10 = uv.icd10_code
FROM umls_icd10_snomed uv
WHERE
    dd.icd10 IS NULL
    AND uv.icd10_code IS NOT NULL
    AND lower(dd.term) = lower(uv.preferred_str);

-- ============================================================
-- 5. Direct string match — SNOMED
-- ============================================================
UPDATE drugdb.drug_disorders dd
SET snomed = uv.snomed_code
FROM umls_icd10_snomed uv
WHERE
    dd.snomed IS NULL
    AND uv.snomed_code IS NOT NULL
    AND lower(dd.term) = lower(uv.preferred_str);

-- ============================================================
-- 6. CUI-bridged fallback for remaining unmapped terms
--    Step A: find CUI via any synonym match in mrconso
--    Step B: pull best ICD-10 / SNOMED for that CUI
-- ============================================================

-- ICD-10 fallback via synonym
UPDATE drugdb.drug_disorders dd
SET icd10 = best.icd10_code
FROM (
    SELECT DISTINCT ON (m.str)
        lower(m.str) AS term_lower,
        icd.code     AS icd10_code
    FROM mrconso m
    JOIN mrconso icd
        ON icd.cui = m.cui
        AND icd.sab = 'ICD10CM'
        AND icd.tty IN ('PT', 'HT')
        AND icd.suppress = 'N'
    WHERE
        m.lat = 'ENG'
        AND m.suppress = 'N'
        AND icd.code IS NOT NULL
    ORDER BY m.str, icd.tty
) best
WHERE
    dd.icd10 IS NULL
    AND lower(dd.term) = best.term_lower;

-- SNOMED fallback via synonym
UPDATE drugdb.drug_disorders dd
SET snomed = best.snomed_code
FROM (
    SELECT DISTINCT ON (m.str)
        lower(m.str) AS term_lower,
        sn.code      AS snomed_code
    FROM mrconso m
    JOIN mrconso sn
        ON sn.cui = m.cui
        AND sn.sab = 'SNOMEDCT_US'
        AND sn.tty IN ('PT', 'SY')
        AND sn.suppress = 'N'
    WHERE
        m.lat = 'ENG'
        AND m.suppress = 'N'
        AND sn.code IS NOT NULL
    ORDER BY m.str, sn.tty
) best
WHERE
    dd.snomed IS NULL
    AND lower(dd.term) = best.term_lower;

-- ============================================================
-- 7. Post-mapping coverage report
-- ============================================================
SELECT
    COUNT(*)                                             AS total_disorders,
    COUNT(icd10)                                         AS have_icd10,
    COUNT(snomed)                                        AS have_snomed,
    ROUND(100.0 * COUNT(icd10)  / NULLIF(COUNT(*),0),1) AS pct_icd10,
    ROUND(100.0 * COUNT(snomed) / NULLIF(COUNT(*),0),1) AS pct_snomed
FROM drugdb.drug_disorders;

-- ============================================================
-- 8. Top 50 unmapped terms for manual review
-- ============================================================
SELECT
    term,
    disorder_type,
    COUNT(*) AS drug_count
FROM drugdb.drug_disorders
WHERE icd10 IS NULL OR snomed IS NULL
GROUP BY term, disorder_type
ORDER BY drug_count DESC
LIMIT 50;

-- ============================================================
-- 9. Refresh statistics
-- ============================================================
ANALYZE drugdb.drug_disorders;
