"""
kb_review_agent.py — Clinical Knowledge Base Review Agent

Reads all verify CSVs (YES verdicts = rows currently in DB), applies systematic
clinical knowledge rules to flag likely false positives that both DeepSeek and
Gemini missed. Writes a flagged report CSV + summary text file.

Usage:
    python kb_review_agent.py
"""

import csv
import glob
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "logs"
RESULTS_DIR = BASE_DIR / "data" / "results"
REPORT_CSV = LOG_DIR / "kb_flagged_fps.csv"
REPORT_TXT = LOG_DIR / "kb_flagged_fps_summary.txt"


# ── Drug name map from all batch result JSONLs ────────────────────────────────

def build_drug_map() -> dict[str, str]:
    drug_map = {}
    for f in sorted(RESULTS_DIR.glob("batch_*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    drug_map[r["custom_id"]] = r.get("drug_name", "?")
                except Exception:
                    pass
    return drug_map


# ── Load all YES rows from verify CSVs ───────────────────────────────────────

def load_verified_pairs() -> list[dict]:
    pairs = []
    for f in sorted(LOG_DIR.glob("verify_batch_*.csv")):
        for row in csv.DictReader(open(f)):
            if row.get("verdict") == "YES":
                pairs.append(row)
    return pairs


# ── Clinical KB Rules ─────────────────────────────────────────────────────────

LOCAL_ANESTHETICS = {
    "bupivacaine", "lidocaine", "ropivacaine", "mepivacaine",
    "procaine", "tetracaine", "prilocaine", "articaine", "benzocaine",
    "levobupivacaine",
}

ANTISEPTICS = {
    "povidone-iodine", "povidone iodine", "povidine iodine", "chlorhexidine",
    "benzalkonium", "hydrogen peroxide", "iodine",
}

SYSTEMIC_DISEASES_NOT_LOCAL = {
    # hematologic
    "leukemia", "lymphoma", "myeloma", "thrombocytopenia", "hemophilia",
    "sickle cell", "aplastic anemia", "polycythemia", "myelofibrosis",
    # autoimmune/rheumatologic
    "systemic lupus", "sle", "rheumatoid arthritis", "vasculitis",
    "giant cell arteritis", "dermatomyositis", "polymyositis", "sarcoidosis",
    "ankylosing spondylitis", "psoriatic arthritis",
    # pulmonary
    "pulmonary fibrosis", "pulmonary hypertension", "tuberculosis",
    # neurological (systemic)
    "multiple sclerosis", "alzheimer", "parkinson", "epilepsy",
    # oncologic systemic
    "metastatic", "carcinoma", "sarcoma", "glioblastoma", "melanoma",
    # endocrine
    "diabetes mellitus", "thyroid", "adrenal insufficiency",
    # nephrotic
    "nephrotic syndrome",
    # cardiac
    "heart failure", "myocardial infarction", "atrial fibrillation",
}

CONTRACEPTIVE_KEYWORDS = {
    "levonorgestrel", "ethinyl estradiol", "norethindrone", "desogestrel",
    "drospirenone", "norgestimate", "medroxyprogesterone", "etonogestrel",
    "ulipristal", "contraceptive", "contraception",
}

REVERSAL_AGENT_KEYWORDS = {
    "naloxone", "flumazenil", "sugammadex", "protamine", "phytonadione",
    "vitamin k", "andexanet", "idarucizumab", "atropine",
}

PREGNANCY_TERMS = {
    "pregnancy", "pregnant", "gravid",
}

OVERDOSE_REVERSAL_DISORDERS = {
    "opioid use disorder", "alcohol use disorder", "benzodiazepine use disorder",
    "substance use disorder", "addiction",
}

VACCINE_KEYWORDS = {
    "vaccine", "vaccination", "immunization", "toxoid",
}

# Conditions known NOT to be treated by fluorinated topical steroids in occluded areas
FLUORINATED_STEROID_KEYWORDS = {
    "clobetasol", "fluocinonide", "betamethasone dipropionate",
    "halobetasol", "diflorasone", "flurandrenolide",
    "desoximetasone", "triamcinolone acetonide",
}
DIAPER_AREA_TERMS = {"diaper rash", "diaper dermatitis", "napkin rash"}

DIAGNOSTIC_TEST_TERMS = {
    "diagnostic", "imaging", "contrast", "screening test",
}

IV_FLUID_DRUGS = {
    "normal saline", "sodium chloride", "dextrose", "lactated ringer",
    "ringer's solution", "albumin solution",
}
IV_FLUID_FP_TERMS = {"electrolyte imbalance", "dehydration", "fluid loss"}


def is_multi_drug_combo(drug_name: str) -> bool:
    """Returns True if drug name contains 'and', '+', or ',' suggesting a combination."""
    dn = drug_name.lower()
    return " and " in dn or "," in dn or " + " in dn or " / " in dn


def drug_contains(drug_name: str, keywords: set) -> bool:
    dn = drug_name.lower()
    return any(kw in dn for kw in keywords)


def disorder_contains(disorder: str, keywords: set) -> bool:
    dis = disorder.lower()
    return any(kw in dis for kw in keywords)


def apply_rules(row: dict) -> list[str]:
    """Return list of flag reasons if the pair is suspicious. Empty = clean."""
    drug = row.get("drug_name", "")
    disorder = row.get("term", "")
    icd10 = row.get("icd10", "") or ""
    source = row.get("source_section", "")
    intent = str(row.get("treatment_intent", ""))

    flags = []

    # ── Rule 1: Contraceptive → Pregnancy ────────────────────────────────────
    if drug_contains(drug, CONTRACEPTIVE_KEYWORDS) and disorder_contains(disorder, PREGNANCY_TERMS):
        flags.append("CONTRACEPTIVE/PREGNANCY — contraceptives prevent pregnancy, they do not treat it")

    # ── Rule 2: Multi-drug combo with local anesthetic treating systemic disease
    if is_multi_drug_combo(drug) and drug_contains(drug, LOCAL_ANESTHETICS):
        if disorder_contains(disorder, SYSTEMIC_DISEASES_NOT_LOCAL):
            flags.append(f"LOCAL_ANESTHETIC_COMBO/SYSTEMIC — {drug} contains local anesthetic; cannot treat systemic disease '{disorder}'")

    # ── Rule 3: Antiseptic + systemic disease ────────────────────────────────
    if drug_contains(drug, ANTISEPTICS) and disorder_contains(disorder, SYSTEMIC_DISEASES_NOT_LOCAL):
        flags.append(f"ANTISEPTIC/SYSTEMIC — antiseptic drug treating systemic disease '{disorder}'")

    # ── Rule 4: Reversal agent treating underlying use disorder ──────────────
    if drug_contains(drug, REVERSAL_AGENT_KEYWORDS) and disorder_contains(disorder, OVERDOSE_REVERSAL_DISORDERS):
        flags.append(f"REVERSAL_AGENT/USE_DISORDER — reversal agent doesn't treat addiction/dependence")

    # ── Rule 5: Fluorinated steroid → diaper rash ────────────────────────────
    if drug_contains(drug, FLUORINATED_STEROID_KEYWORDS) and disorder_contains(disorder, DIAPER_AREA_TERMS):
        flags.append("FLUORINATED_STEROID/DIAPER_RASH — fluorinated steroids contraindicated in occluded diaper area")

    # ── Rule 6: Vaccine treating the disease it prevents ─────────────────────
    if drug_contains(drug, VACCINE_KEYWORDS):
        # Vaccines prevent, not treat — disorder should be phrased as prevention
        if not any(x in disorder.lower() for x in ["prophylaxis", "prevention", "immunization"]):
            if disorder_contains(disorder, {"influenza", "hepatitis", "measles", "varicella",
                                             "pneumococcal", "meningococcal", "covid", "hpv",
                                             "rabies", "typhoid", "yellow fever", "smallpox"}):
                flags.append(f"VACCINE/TREATMENT — vaccines prevent '{disorder}', they do not treat active infection")

    # ── Rule 7: Curative intent for known incurable diseases ─────────────────
    if "curative" in intent:
        incurable = {"hiv", "multiple sclerosis", "parkinson", "alzheimer",
                     "chronic lymphocytic leukemia", "waldenstrom", "chronic graft",
                     "systemic lupus", "rheumatoid arthritis", "type 1 diabetes",
                     "type 2 diabetes", "cystic fibrosis", "hemophilia",
                     "mucopolysaccharidosis", "gaucher", "fabry",
                     "transthyretin", "amyloidosis"}
        dis_lower = disorder.lower()
        for ic in incurable:
            if ic in dis_lower:
                flags.append(f"CURATIVE_INTENT/INCURABLE — '{disorder}' is not curable; treatment intent should be suppressive/palliative")
                break

    # ── Rule 8: Megestrol → AIDS (not just wasting) ──────────────────────────
    if "megestrol" in drug.lower():
        if disorder.lower() in {"acquired immunodeficiency syndrome", "aids", "hiv infection", "hiv-1 infection"}:
            flags.append("MEGESTROL/AIDS — megestrol treats AIDS-related wasting, not AIDS itself")

    # ── Rule 9: Topical/local drug treating systemic indication ──────────────
    topical_only = {"benzoyl peroxide", "tretinoin", "tazarotene", "adapalene",
                    "mupirocin", "bacitracin", "clindamycin phosphate"}
    if drug_contains(drug, topical_only):
        if disorder_contains(disorder, SYSTEMIC_DISEASES_NOT_LOCAL - {"tuberculosis"}):
            flags.append(f"TOPICAL/SYSTEMIC — topical drug cannot treat systemic disease '{disorder}'")

    # ── Rule 10: Anti-infective source section = clinical_pharmacology ────────
    if "clinical_pharmacology" in source:
        flags.append("SOURCE_CLINICAL_PHARMACOLOGY — extracted from pharmacology section, not indication section; likely a tested organism, not a clinical indication")

    # ── Rule 11: Potassium citrate/sodium citrate → Gout ──────────────────────
    if "citrate" in drug.lower() and "gout" in disorder.lower():
        flags.append("CITRATE/GOUT — urinary alkalinizers prevent uric acid stones, not gout itself")

    # ── Rule 12: Aminophylline → Emphysema ───────────────────────────────────
    if "aminophylline" in drug.lower() or "theophylline" in drug.lower():
        if "emphysema" in disorder.lower():
            flags.append("METHYLXANTHINE/EMPHYSEMA — bronchodilators treat bronchospasm, not the structural disease emphysema")

    # ── Rule 13: Modafinil → OSA (treats sleepiness, not the apnea) ──────────
    if "modafinil" in drug.lower() or "armodafinil" in drug.lower():
        if "obstructive sleep apnea" in disorder.lower():
            flags.append("MODAFINIL/OSA — modafinil treats residual sleepiness in OSA, not the apnea itself; adjunctive only")

    # ── Rule 14: Bupivacaine/lidocaine → any non-pain systemic disease ────────
    pure_local_anesthetics = {"bupivacaine hydrochloride", "lidocaine hydrochloride",
                               "ropivacaine", "mepivacaine"}
    if any(p in drug.lower() for p in pure_local_anesthetics) and not is_multi_drug_combo(drug):
        non_pain = {"leukemia", "lymphoma", "lupus", "sarcoidosis", "multiple sclerosis",
                    "hepatitis", "tuberculosis", "diabetes", "thyroid", "cardiac",
                    "renal failure", "sepsis", "pneumonia"}
        if disorder_contains(disorder, non_pain):
            flags.append(f"LOCAL_ANESTHETIC/SYSTEMIC_DISEASE — local anesthetic used for anesthesia, not treating '{disorder}'")

    # ── Rule 15: Dextrose → Hyperglycemia ────────────────────────────────────
    if "dextrose" in drug.lower():
        if "hyperglycemia" in disorder.lower():
            flags.append("DEXTROSE/HYPERGLYCEMIA — dextrose causes hyperglycemia, it does not treat it")

    # ── Rule 16: Iron supplements → Iron overload ─────────────────────────────
    if any(x in drug.lower() for x in ["ferric", "ferrous", "iron supplement", "iron dextran"]):
        if any(x in disorder.lower() for x in ["hemochromatosis", "iron overload", "siderosis"]):
            flags.append("IRON_SUPPLEMENT/IRON_OVERLOAD — iron supplements cause overload, not treat it")

    return flags


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading verified pairs from CSVs...")
    pairs = load_verified_pairs()
    print(f"Loaded {len(pairs)} YES-verdict pairs across {len(set(p['drug_name'] for p in pairs))} drugs")

    flagged = []
    clean = 0

    for row in pairs:
        flags = apply_rules(row)
        if flags:
            for reason in flags:
                flagged.append({
                    "id": row.get("id", ""),
                    "drug_name": row.get("drug_name", ""),
                    "term": row.get("term", ""),
                    "verdict_from_gemini": "YES",
                    "kb_verdict": "FP",
                    "rule": reason,
                    "confidence": "HIGH",
                    "original_reason": row.get("reason", ""),
                })
        else:
            clean += 1

    # Deduplicate by (id, rule)
    seen = set()
    deduped = []
    for f in flagged:
        key = (f["id"], f["rule"][:30])
        if key not in seen:
            seen.add(key)
            deduped.append(f)

    # Write CSV
    fields = ["id", "drug_name", "term", "verdict_from_gemini", "kb_verdict", "rule", "confidence", "original_reason"]
    with open(REPORT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(deduped)

    # Write summary text
    rule_counts = {}
    for f in deduped:
        rule_key = f["rule"].split("—")[0].strip()
        rule_counts[rule_key] = rule_counts.get(rule_key, 0) + 1

    with open(REPORT_TXT, "w", encoding="utf-8") as fh:
        fh.write("=" * 70 + "\n")
        fh.write("KB REVIEW AGENT — FLAGGED FALSE POSITIVES REPORT\n")
        fh.write("=" * 70 + "\n\n")
        fh.write(f"Total pairs reviewed  : {len(pairs)}\n")
        fh.write(f"Gemini passed (YES)   : {len(pairs)}\n")
        fh.write(f"KB flagged as FP      : {len(deduped)}\n")
        fh.write(f"KB confirmed clean    : {clean}\n")
        fh.write(f"Residual FP rate      : {len(deduped)/len(pairs)*100:.1f}%\n\n")
        fh.write("FLAGGED BY RULE:\n")
        for rule, count in sorted(rule_counts.items(), key=lambda x: -x[1]):
            fh.write(f"  {count:4d}  {rule}\n")
        fh.write("\nFLAGGED PAIRS:\n")
        fh.write("-" * 70 + "\n")
        for f in sorted(deduped, key=lambda x: x["rule"]):
            fh.write(f"[id={f['id']}] {f['drug_name']} / {f['term']}\n")
            fh.write(f"  RULE: {f['rule']}\n")
            fh.write(f"  Gemini said: {f['original_reason']}\n\n")

    print(f"\n{'='*60}")
    print(f"KB REVIEW COMPLETE")
    print(f"{'='*60}")
    print(f"Total reviewed    : {len(pairs)}")
    print(f"KB flagged as FP  : {len(deduped)}")
    print(f"Residual FP rate  : {len(deduped)/len(pairs)*100:.1f}%")
    print(f"\nFlagged by rule:")
    for rule, count in sorted(rule_counts.items(), key=lambda x: -x[1]):
        print(f"  {count:4d}  {rule}")
    print(f"\nReport: {REPORT_CSV}")
    print(f"Summary: {REPORT_TXT}")


if __name__ == "__main__":
    main()
