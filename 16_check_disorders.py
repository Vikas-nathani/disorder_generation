"""
check_disorders.py

Reads:
    logs/all_flags_not_in_kb.csv

Writes:
    logs/disorder_check_results.csv
"""

import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "deepseek-ai/DeepSeek-V4-Pro"
DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"

INPUT_CSV = Path("logs/all_flags_not_in_kb.csv")
OUTPUT_CSV = Path("logs/disorder_check_results.csv")

SYSTEM_PROMPT = """You are a senior clinical pharmacist verifying drug-disorder mappings for a medical database.

Your task: determine whether a drug is PRESCRIBED to TREAT or PREVENT a given disorder in standard clinical practice.

ANSWER YES if:
- The drug has an FDA-approved indication for the disorder
- The drug is established standard-of-care for the disorder (even off-label if widely accepted)
- The drug is used for prophylaxis (prevention) of the disorder
- The drug is used for maintenance therapy or remission of the disorder

ANSWER NO if ANY of the following is true:
- The disorder is an ADVERSE EFFECT or SIDE EFFECT the drug can CAUSE
  (e.g., Bupropion → Seizure Disorder — drug causes seizures, it is not prescribed for them)
- The disorder is a CONTRAINDICATION — a reason NOT to give the drug
  (e.g., Labetalol → Heart Failure with low EF — contraindicated, not indicated)
- The disorder is a DOSING ADJUSTMENT context, not an indication
  (e.g., Lisinopril → Renal Impairment — dose is adjusted, drug is not treating renal impairment)
- The disorder is a RISK POPULATION WARNING — the drug is dangerous in patients who have it
  (e.g., Metformin → Lactic Acidosis — drug should be avoided, not prescribed for it)
- The disorder is a DOWNSTREAM COMPLICATION of the disease being treated, not the primary indication
  (e.g., Tafamidis → Heart Failure — Tafamidis treats TTR amyloidosis; heart failure is a complication)
- The disorder is a MONITORING CONDITION — clinicians watch for it, not treat it with this drug
- The disorder involves NEONATAL HARM from the drug (drug harms the neonate; not treating the neonate)
  (e.g., Tramadol → Neonatal Opioid Withdrawal Syndrome — harm, not treatment)
- The disorder is an immune reconstitution event (IRIS), which unmasks hidden infection
- The disorder is a lab abnormality or monitoring parameter, not a clinical condition the drug treats

CONCRETE EXAMPLES:
NO: Labetalol / Heart Failure → labetalol is avoided in decompensated HF (risk population warning)
NO: Bupropion / Seizure Disorder → bupropion lowers seizure threshold (adverse effect)
NO: Ibrutinib / Thrombocytopenia → thrombocytopenia is an ibrutinib side effect
NO: Tramadol / Neonatal Opioid Withdrawal Syndrome → neonatal harm, not treatment
NO: Lisinopril / Renal Impairment → dosing context, not an indication
NO: Tafamidis / Heart Failure → HF is a complication of TTR amyloidosis; tafamidis treats TTR amyloidosis
NO: Naloxone / Opioid Use Disorder → naloxone reverses overdose acutely; it is not a treatment for OUD

YES: Gabapentin / Postherpetic Neuralgia → FDA-approved indication
YES: Labetalol / Severe Hypertension → primary indication
YES: Atovaquone-Proguanil / Plasmodium falciparum Malaria → approved for treatment and prophylaxis
YES: Ibrutinib / Chronic Lymphocytic Leukemia → primary oncology indication
YES: Metformin / Type 2 Diabetes Mellitus → primary indication
YES: Naloxone / Opioid Overdose → approved acute reversal indication

Respond ONLY with a JSON object:
{
  "verdict": "YES" or "NO",
  "confidence": "HIGH" or "MEDIUM" or "LOW",
  "reason": "one sentence clinical justification"
}

No other text. No markdown. Pure JSON only."""


def check_term(client, term):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": term},
            ],
        )

        result = json.loads(
            response.choices[0].message.content.strip()
        )

        return {
            "term": term,
            "verdict": result.get("verdict", "NO"),
            "confidence": result.get("confidence", "LOW"),
            "reason": result.get("reason", ""),
        }

    except Exception as e:
        return {
            "term": term,
            "verdict": "ERROR",
            "confidence": "LOW",
            "reason": str(e),
        }


def main():
    api_key = os.environ["DEEPINFRA_API_KEY"]

    client = OpenAI(
        api_key=api_key,
        base_url=DEEPINFRA_BASE_URL,
    )

    rows = []

    with INPUT_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            term = row["term"].strip()

            result = check_term(client, term)

            print(
                f"{term} -> "
                f"{result['verdict']} "
                f"({result['confidence']})"
            )

            rows.append(result)

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "term",
                "verdict",
                "confidence",
                "reason",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()