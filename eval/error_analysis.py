"""Build a per-record error table for the 150 test records.

For every field, shows gold, baseline and LLM labels with a correct/incorrect
flag per model. Multi-label fields are compared as sets, single-label fields
as normalised strings. Writes outputs/error_analysis.csv.
"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["Cause", "Activity", "Equipment", "Missing Control"]
SET_FIELDS = {"Equipment", "Missing Control"}
LABEL_COLUMNS = ["summary_nr"] + FIELDS

gold = pd.read_csv(ROOT / "labels" / "manual_labels.csv")
baseline = pd.read_csv(ROOT / "prediction" / "predictions_baseline_test.csv")
llm = pd.read_csv(ROOT / "prediction" / "predictions_llm_test.csv")
narrative = pd.read_csv(ROOT / "data" / "test_records_unlabelled.csv")

for name, frame in [("Gold", gold), ("Baseline", baseline), ("LLM", llm), ("Narrative", narrative)]:
    frame["summary_nr"] = frame["summary_nr"].astype(str).str.strip()
    if frame["summary_nr"].duplicated().any():
        raise ValueError(f"{name} contains duplicate summary_nr IDs")

text_columns = [
    c for c in ["summary_nr", "Abstract Text", "Event Description", "Event Keywords"]
    if c in narrative.columns
]

df = (
    gold[LABEL_COLUMNS]
    .merge(baseline[LABEL_COLUMNS], on="summary_nr", suffixes=("_gold", "_baseline"))
    .merge(llm[LABEL_COLUMNS], on="summary_nr", suffixes=("", "_llm"))
    .merge(narrative[text_columns], on="summary_nr", how="left")
)


def normalize(value):
    return "" if pd.isna(value) else str(value).strip().lower()


def parse_set(value):
    """Split on ';' or ','; the gold file uses commas, predictions use semicolons."""
    if pd.isna(value) or not str(value).strip():
        return set()
    return {x.strip().lower() for x in re.split(r"[;,]", str(value)) if x.strip()}


def as_comparable(field, value):
    return parse_set(value) if field in SET_FIELDS else {normalize(value)}


rows = []
for _, row in df.iterrows():
    result = {
        "summary_nr": row["summary_nr"],
        "Abstract Text": row.get("Abstract Text", ""),
        "Event Description": row.get("Event Description", ""),
    }
    for field in FIELDS:
        gold_value = row[f"{field}_gold"]
        baseline_value = row[f"{field}_baseline"]
        llm_value = row[field]
        gold_cmp = as_comparable(field, gold_value)

        result[f"{field}_gold"] = gold_value
        result[f"{field}_baseline"] = baseline_value
        result[f"{field}_llm"] = llm_value
        result[f"{field}_baseline_correct"] = gold_cmp == as_comparable(field, baseline_value)
        result[f"{field}_llm_correct"] = gold_cmp == as_comparable(field, llm_value)
    rows.append(result)

output = pd.DataFrame(rows)
out = ROOT / "outputs" / "error_analysis.csv"
output.to_csv(out, index=False)

print("Records:", len(output))
for model in ("baseline", "llm"):
    errors = {f: int((~output[f"{f}_{model}_correct"]).sum()) for f in FIELDS}
    print(f"{model} errors per field: {errors} (total {sum(errors.values())})")
print(f"Saved {out.relative_to(ROOT)}")
