"""Score the baseline against the hand-labelled dev_30 sample.

Writes outputs/dev_comparison.csv (gold vs predicted per field) for error.py.
Dev scores guided rule tuning, so they are optimistic; the 150 test records
are the unbiased benchmark.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["Cause", "Activity", "Equipment", "Missing Control"]

gold = pd.read_csv(ROOT / "dev" / "dev_30_labels.csv")
pred = pd.read_csv(ROOT / "prediction" / "predictions_baseline_dev.csv")
df = gold.merge(pred, on="summary_nr", suffixes=("_gold", "_pred"))


def clean(series):
    return series.fillna("").str.strip().str.lower()


for field in FIELDS:
    y_true, y_pred = clean(df[f"{field}_gold"]), clean(df[f"{field}_pred"])
    df[f"{field}_correct"] = y_true == y_pred
    print("\n" + "=" * 40)
    print("FIELD:", field)
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print(classification_report(y_true, y_pred, zero_division=0))

out = ROOT / "outputs" / "dev_comparison.csv"
df.to_csv(out, index=False)
print(f"\nSaved {out.relative_to(ROOT)}")
