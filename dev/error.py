"""List every dev_30 record where the baseline disagrees with the gold label."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["Cause", "Activity", "Equipment", "Missing Control"]

df = pd.read_csv(ROOT / "outputs" / "dev_comparison.csv")

for field in FIELDS:
    gold = df[f"{field}_gold"].fillna("").astype(str).str.strip()
    pred = df[f"{field}_pred"].fillna("").astype(str).str.strip()
    errors = df[gold.str.lower() != pred.str.lower()]

    print("\n" + "=" * 70)
    print(f"FIELD: {field}  |  incorrect: {len(errors)} / {len(df)}")

    for idx, row in errors.iterrows():
        print(f"\nID: {row['summary_nr']}")
        print(f"GOLD: {gold[idx]}")
        print(f"PREDICTED: {pred[idx]}")
