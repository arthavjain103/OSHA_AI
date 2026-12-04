"""Merge development and test predictions into prediction/predictions_all.csv.

Two development IDs (220873897, 220957740) span several rows of the source CSV
because their narratives were split into fragments. Their fragment predictions
are dropped and replaced by one prediction per incident, made on the merged
narrative (prediction/duplicate_incidents_predictions.csv).

Expected result: 4,694 development + 150 test = 4,844 unique incidents.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PRED_DIR = ROOT / "prediction"

DEV_FILE = PRED_DIR / "prediction_dev.csv"
CORRECTED_FILE = PRED_DIR / "duplicate_incidents_predictions.csv"
TEST_FILE = PRED_DIR / "predictions_llm_test.csv"
OUTPUT_FILE = PRED_DIR / "predictions_all.csv"

SPLIT_NARRATIVE_IDS = {"220873897", "220957740"}
EXPECTED_TOTAL = 4844


def load(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed:")])
    df["summary_nr"] = df["summary_nr"].astype(str).str.strip()
    return df


dev, corrected, test = load(DEV_FILE), load(CORRECTED_FILE), load(TEST_FILE)

if corrected["summary_nr"].duplicated().any():
    raise ValueError("Corrected file contains duplicate IDs.")
if set(corrected["summary_nr"]) != SPLIT_NARRATIVE_IDS:
    raise ValueError("Corrected file must contain exactly the two split-narrative IDs.")

dev_final = pd.concat(
    [dev[~dev["summary_nr"].isin(SPLIT_NARRATIVE_IDS)], corrected], ignore_index=True
)

if dev_final["summary_nr"].duplicated().any():
    raise ValueError("Duplicate IDs remain in development predictions.")
if test["summary_nr"].duplicated().any():
    raise ValueError("Duplicate IDs in test predictions.")
overlap = set(dev_final["summary_nr"]) & set(test["summary_nr"])
if overlap:
    raise ValueError(f"Development/test overlap: {sorted(overlap)}")

combined = pd.concat([dev_final, test], ignore_index=True, sort=False)

print(f"Development: {len(dev_final)}  Test: {len(test)}  Total: {len(combined)}")
if len(combined) != EXPECTED_TOTAL:
    raise ValueError(f"Expected {EXPECTED_TOTAL} predictions, found {len(combined)}.")

combined.to_csv(OUTPUT_FILE, index=False)
print(f"Saved {OUTPUT_FILE.relative_to(ROOT)}")
