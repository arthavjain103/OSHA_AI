"""Compare the baseline and the LLM against the hand-labelled 150 test records.

Cause, Activity, Missing Control: accuracy, macro-F1, weighted-F1.
Equipment (multi-label): exact-set accuracy, micro/macro-F1, mean Jaccard.
Writes outputs/final_model_comparison.csv.
"""

import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parents[1]
GOLD_FILE = ROOT / "labels" / "manual_labels.csv"
BASELINE_FILE = ROOT / "prediction" / "predictions_baseline_test.csv"
LLM_FILE = ROOT / "prediction" / "predictions_llm_test.csv"
OUTPUT_FILE = ROOT / "outputs" / "final_model_comparison.csv"

SINGLE_FIELDS = ["Cause", "Activity", "Missing Control"]


def normalize(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def parse_multilabel(value):
    """Split on ';' or ','. The gold file uses commas, model outputs use
    semicolons; splitting on ';' alone would mis-parse "Vehicle, Other"."""
    if pd.isna(value) or not str(value).strip():
        return set()
    return {normalize(x) for x in re.split(r"[;,]", str(value)) if x.strip()}


def banner(model, field):
    print(f"\n{'=' * 55}\n{model} | {field}\n{'=' * 55}")


def evaluate_single_field(y_true, y_pred, field, model):
    true, pred = y_true.map(normalize), y_pred.map(normalize)
    row = {
        "Model": model,
        "Field": field,
        "Accuracy": accuracy_score(true, pred),
        "Macro_F1": f1_score(true, pred, average="macro", zero_division=0),
        "Weighted_F1": f1_score(true, pred, average="weighted", zero_division=0),
    }
    banner(model, field)
    print(f"Accuracy: {row['Accuracy']:.4f}  Macro F1: {row['Macro_F1']:.4f}  "
          f"Weighted F1: {row['Weighted_F1']:.4f}\n")
    print(classification_report(true, pred, zero_division=0))
    return row


def evaluate_equipment(y_true, y_pred, model):
    true_sets = [parse_multilabel(v) for v in y_true]
    pred_sets = [parse_multilabel(v) for v in y_pred]

    mlb = MultiLabelBinarizer(classes=sorted(set().union(*true_sets, *pred_sets)))
    true_bin = mlb.fit_transform(true_sets)
    pred_bin = mlb.transform(pred_sets)

    jaccard = [
        len(t & p) / len(t | p) if (t | p) else 1.0
        for t, p in zip(true_sets, pred_sets)
    ]
    micro_f1 = f1_score(true_bin, pred_bin, average="micro", zero_division=0)
    row = {
        "Model": model,
        "Field": "Equipment",
        "Accuracy": sum(t == p for t, p in zip(true_sets, pred_sets)) / len(true_sets),
        "Macro_F1": f1_score(true_bin, pred_bin, average="macro", zero_division=0),
        "Weighted_F1": micro_f1,  # micro-F1 stands in so all fields share columns
        "Micro_F1": micro_f1,
        "Jaccard": sum(jaccard) / len(jaccard),
    }
    banner(model, "Equipment")
    print(f"Exact match: {row['Accuracy']:.4f}  Micro F1: {micro_f1:.4f}  "
          f"Macro F1: {row['Macro_F1']:.4f}  Mean Jaccard: {row['Jaccard']:.4f}")
    return row


gold = pd.read_csv(GOLD_FILE)
baseline = pd.read_csv(BASELINE_FILE)
llm = pd.read_csv(LLM_FILE)

for name, frame in [("Gold", gold), ("Baseline", baseline), ("LLM", llm)]:
    frame["summary_nr"] = frame["summary_nr"].astype(str).str.strip()
    if frame["summary_nr"].duplicated().any():
        raise ValueError(f"{name} has duplicate summary_nr values.")

if not (set(gold["summary_nr"]) == set(baseline["summary_nr"]) == set(llm["summary_nr"])):
    raise ValueError("IDs differ across gold, baseline and LLM files; fix before evaluating.")
if len(gold) != 150:
    raise ValueError(f"Expected 150 gold records, found {len(gold)}.")

gold = gold.sort_values("summary_nr").reset_index(drop=True)
baseline = baseline.set_index("summary_nr").loc[gold["summary_nr"]].reset_index()
llm = llm.set_index("summary_nr").loc[gold["summary_nr"]].reset_index()

# predict_incident() returns this record when the model output cannot be parsed.
fallback = (
    (llm["Cause"] == "Unknown") & (llm["Activity"] == "Unknown")
    & llm["Equipment"].isna() & llm["Evidence"].isna()
)
print(f"LLM fallback (unparsed) rows: {int(fallback.sum())} / {len(llm)}; scored as errors.")

results = []
for field in SINGLE_FIELDS:
    results.append(evaluate_single_field(gold[field], baseline[field], field, "Baseline"))
    results.append(evaluate_single_field(gold[field], llm[field], field, "LLM"))
results.append(evaluate_equipment(gold["Equipment"], baseline["Equipment"], "Baseline"))
results.append(evaluate_equipment(gold["Equipment"], llm["Equipment"], "LLM"))

pd.DataFrame(results).to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved {OUTPUT_FILE.relative_to(ROOT)}")
