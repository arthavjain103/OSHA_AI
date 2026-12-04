"""Inter-annotator agreement on the 50 records labelled by both annotators.

Single-label fields: percentage agreement and Cohen's kappa.
Equipment (multi-label): exact-set agreement and mean Jaccard similarity.
Kappa can be low despite high raw agreement when one class dominates (e.g.
"Not stated" in Missing Control), so read both numbers together.
"""

import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["Cause", "Activity", "Missing Control"]
COLUMNS = ["summary_nr"] + FIELDS + ["Equipment"]


def normalize(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def parse_equipment(value):
    """Split on ';' or ',' (annotator files mix both) and ignore 'none stated'
    when a real label is also present."""
    if pd.isna(value) or not str(value).strip():
        return set()
    labels = {normalize(x) for x in re.split(r"[;,]", str(value)) if x.strip()}
    if len(labels) > 1:
        labels.discard("none stated")
    return labels


a = pd.read_csv(ROOT / "labels" / "manual_labels.csv")
b = pd.read_csv(ROOT / "labels" / "second_annotator.csv")

merged = a[COLUMNS].merge(b[COLUMNS], on="summary_nr", suffixes=("_a", "_b"))

print("Records labelled by both:", len(merged))
if len(merged) != 50:
    print("WARNING: expected 50 shared records.")

print("\n========== INTER-ANNOTATOR AGREEMENT ==========")
for field in FIELDS:
    col_a = merged[f"{field}_a"].map(normalize)
    col_b = merged[f"{field}_b"].map(normalize)
    print(f"\n{field}")
    print(f"  Percentage agreement: {(col_a == col_b).mean():.3f}")
    print(f"  Cohen's kappa:        {cohen_kappa_score(col_a, col_b):.3f}")

exact, jaccard = [], []
for _, row in merged.iterrows():
    set_a = parse_equipment(row["Equipment_a"])
    set_b = parse_equipment(row["Equipment_b"])
    exact.append(set_a == set_b)
    union = set_a | set_b
    jaccard.append(len(set_a & set_b) / len(union) if union else 1.0)

print("\nEquipment")
print(f"  Exact-set agreement:     {sum(exact) / len(exact):.3f}")
print(f"  Mean Jaccard similarity: {sum(jaccard) / len(jaccard):.3f}")

out = ROOT / "outputs" / "annotator_agreement_pairs.csv"
merged.to_csv(out, index=False)
print(f"\nSaved {out.relative_to(ROOT)}")
