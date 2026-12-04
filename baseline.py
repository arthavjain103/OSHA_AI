"""Baseline extractor for the OSHA accident-report task.

Cause: TF-IDF + logistic regression trained on the dataset's coded "Event type"
(mapped through CAUSE_MAP), with narrative keyword overrides for causes the
coded field does not cover.
Activity, Equipment, Missing Control: transparent keyword rules.

Run from the project root:
    python baseline.py             # dev_30 predictions only
    python baseline.py --run-test  # only after the baseline is frozen

Gold labels (labels/manual_labels.csv) are never read. Test narratives are read
only when --run-test is supplied.
"""

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


ID = "summary_nr"
TEXT = "Abstract Text"
CODE = "Event type"

ROOT = Path(__file__).resolve().parent
DEV_FILE = ROOT / "data" / "development_records.csv"
DEV30_FILE = ROOT / "dev" / "dev_30.csv"
TEST_FILE = ROOT / "data" / "test_records_unlabelled.csv"
OUTPUT_DIR = ROOT / "prediction"


# Dataset-coded Event type -> assignment Cause taxonomy.
# Unmapped source labels are excluded from weak-supervision training.
CAUSE_MAP = {
    "fall (from elevation)": "Fall from height",
    "struck-by": "Struck-by",
    "caught in or between": "Caught-in/between",
    "other": "Other",
}


# Activity definition:
# - Other: the task is identifiable but outside the named activity classes.
# - Unknown: the narrative does not provide enough information to identify it.
# Specific out-of-taxonomy tasks are placed before broad category patterns so
# incidental mentions (e.g. digging near a pole-replacement task) do not win.
ACTIVITY_RULES = [
    (
        "Other",
        r"\b(?:replac\w*|install\w*|repair\w*|maintenan\w*|work\w*)"
        r"[^.]{0,70}\b(?:electrical|utility|power) pole\b|"
        r"\b(?:power|electrical) line (?:work|maintenance|repair)\b|"
        r"\bcable tray\b|\bdump gate\b|"
        r"\b(?:exit\w*|get(?:ting)? out of|climb\w* out of)"
        r"[^.]{0,35}\b(?:tow )?truck\b|"
        r"\b(?:remove|removing|removed)\b[^.]{0,35}\bcable tray\b",
    ),
    ("Demolition", r"\bdemoli\w*|\bdismantl\w*|\btear(?:ing)? down"),
    (
        "Roofing",
        r"\broofing\b|\b(?:install|replac|remov|repair)\w* "
        r"(?:a |the |new )?roof\b|\bshingl\w*",
    ),
    (
        "Excavation",
        r"\bexcavat\w*\b|\btrench(?:ing)?\b|\bdigging\b|\bdig a hole\b",
    ),
    ("Welding", r"\bweld\w*\b"),
    ("Drilling", r"\bdrilling\b|\bdrill(?:ing|ed)? (?:a )?holes?\b"),
    (
        "Concrete/formwork",
        r"\b(?:pour|plac|finish|pump)\w* (?:the )?concrete\b|"
        r"\bformwork\b|\bshuttering\b|\brebar\b",
    ),
    ("Lifting", r"\blifting\b|\bhoisting\b|\brigging\b"),
    (
        "Material handling",
        # Deliberately do not treat "moving equipment" as material handling;
        # equipment movement may be incidental to the worker's actual task.
        r"\b(?:un)?loading\b|\bcarrying\b|\bstacking\b|"
        r"\b(?:moving|handling) (?:the )?"
        r"(?:material|pallet|lumber|pipe|order)\b",
    ),
    (
        "Other",
        r"\b(?:operat\w*|clean\w*|troubleshoot\w*|inspect\w*|"
        r"maintenan\w*|servic\w*|adjust\w*|install\w*|repair\w*|"
        r"replac\w*|stringing|holding|climbing|driving|cutting|"
        r"filling|shoveling|assisting|preparing|exiting|"
        r"working on|setting up|removing|placing|getting out of)\b",
    ),
]


# Equipment can be multi-label. "Other" means identifiable equipment that is
# outside the named equipment classes. Generic "machine" is included because
# the dev error review had a record explicitly describing a machine.
EQUIPMENT_RULES = [
    ("Crane", r"\bcranes?\b"),
    ("Ladder", r"\b(?:step ?)?ladders?\b"),
    ("Scaffold", r"\bscaffold\w*\b"),
    ("Drill", r"\bdrill(?:s|ing)?\b"),
    ("Power press", r"\b(?:mechanical )?power press\b|\bpress brake\b"),
    (
        "Power tools",
        r"\bsaws?\b|\bgrinder\b|\bnail gun\b|\bpower tool\b|"
        r"\bjackhammer\b|\bmilling machine\b",
    ),
    (
        "Vehicle",
        r"\btrucks?\b|\bfork ?lift\b|\btractor\b|\bvan\b|\bbus\b|"
        r"\bcars?\b|\bvehicle\b|\batv\b|\bloader\b|\btrailer\b|"
        r"\bmower\b|\bdozer\b",
    ),
    ("Excavator", r"\bexcavators?\b|\bbackhoe\b|\btrackhoe\b"),
    (
        "Other",
        r"\bconveyor\b|\bgear\b|\bpulley\b|\bhopper\b|\bbaler\b|"
        r"\bcompactor\b|\b(?:aerial|scissor) lift\b|\bpump\b|"
        r"\broller\b|\bhoist\b|\b(?:quadrant|holding) ladle\b|"
        r"\bejector chain\b|\blog loader\b|\bmachine\b",
    ),
]


# Missing Control is conservative: absence/failure must be explicitly stated.
# In particular, a live/energized wire alone does not prove failed isolation.
# Seat-belt absence is categorized as Other for this annotation scheme, not PPE.
CONTROL_RULES = [
    (
        "Fall protection",
        r"\bunguarded (?:edge|opening|floor|roof|scaffold|platform)\b|"
        r"\b(?:before|without|not) (?:tying|tied|tie) off\b|"
        r"\bnot tied off\b|\bno fall protection\b|\bno guardrails?\b|"
        r"\bwithout (?:a )?(?:harness|lanyard)\b",
    ),
    (
        "Machine guarding",
        r"\bunguarded (?:machine|blade|saw|pulley|gear|belt|chain|nip point)\b|"
        r"\b(?:without|no) (?:a )?(?:machine )?guard\b|"
        r"\bguard (?:was|had been|was found) (?:removed|missing|inoperable)\b",
    ),
    (
        "Electrical isolation",
        r"\b(?:electrical power|power|electricity|circuit)\b"
        r"[^.]{0,60}\b(?:had )?not been shut off\b|"
        r"\b(?:not|never) de-?energi[sz]ed\b|"
        r"\bnot locked out\b|\bfailed to lock out\b",
    ),
    (
        "Load securing",
        r"\b(?:unsecured|improperly secured) (?:load|material)s?\b|"
        r"\bload was not secured\b|\bmaterial was not secured\b",
    ),
    (
        "Barricading",
        r"\bno barricad\w*\b|\bnot barricad\w*\b|"
        r"\barea was not barricad\w*\b",
    ),
    (
        "PPE",
        r"\bnot wearing (?:a )?(?:hard hat|helmet|safety glasses|"
        r"protective gloves|respirator)\b|"
        r"\bwithout (?:a )?(?:hard hat|helmet|safety glasses|"
        r"protective gloves|respirator)\b",
    ),
    (
        "Other",
        r"\bnot wearing (?:a )?seat ?belt\b|"
        r"\bno shoring\b|\bnot shored\b|"
        r"\bwithout (?:a )?trench box\b|\bno trench box\b|"
        r"\bnot sloped\b|\bno benching\b",
    ),
]


# Explicit narrative overrides take priority over the weakly supervised model.
# Order is intentional: specific mechanisms first, ambiguous/Unknown last.
CAUSE_OVERRIDES = [
    (
        "Electrocution",
        r"\belectrocut\w*\b|\belectrical shock\b|\belectric shock\b|"
        r"\b(?:received|suffered|killed by) an? electrical shock\b|"
        r"\b(?:came into contact with|contacted|contact with) "
        r"(?:a |an |the )?(?:live|energized) (?:wire|circuit|line)\b|"
        r"\b(?:live|energized) (?:wire|circuit)\b[^.]{0,60}"
        r"\b(?:shock|electrocut)\w*\b|"
        r"\b(?:truck|vehicle|equipment) was energized\b[^.]{0,80}"
        r"\b(?:electrocut|shock)\w*\b",
    ),
    (
        "Fire/explosion",
        r"\bexplod\w*\b|\bcaught (?:on )?fire\b|\bflash fire\b",
    ),
    (
        "Slip/trip",
        r"\bslipped\b|\btripped\b|\btrip(?:ped|ping)? over\b|"
        r"\bfoot came into contact with the caster\b",
    ),
    (
        "Struck-by",
        # Targeted cases: a collapsed roof/structure or mower falls onto worker.
        r"\b(?:roof|gazebo|structure)\b[^.]{0,80}"
        r"\b(?:collapsed|caved in|fell)\b[^.]{0,60}"
        r"\b(?:struck|hit|crushed|pinned)\b|"
        r"\bmower\b[^.]{0,100}\b(?:fell|tipped|rolled)\b"
        r"[^.]{0,50}\b(?:on|onto) (?:the )?(?:worker|employee|operator)\b",
    ),
    (
        "Caught-in/between",
        r"\bcaved in\b|\bcave-in\b|\bsidewall collapsed\b|"
        r"\b(?:hand|finger|arm|body|employee|worker)\b"
        r"[^.]{0,60}\b(?:caught|stuck|pinned|trapped)\b"
        r"[^.]{0,60}\b(?:between|in)\b|"
        r"\bpinned (?:him|her|them|the worker|the employee) between\b|"
        r"\bpinned between\b|\bcrushed between\b",
    ),
    (
        "Fall from height",
        r"\b(?:fell|falls|falling) (?:from|off|through)\b|"
        r"\bjumped from\b|\bfell \d+(?:\.\d+)?\s*(?:ft|feet)\b",
    ),
    (
        "Other",
        # Thermal injury from molten material is not automatically caught-in.
        r"\bmolten (?:iron|metal)\b[^.]{0,100}"
        r"\b(?:overflow\w*|spill\w*|pour\w*|splash\w*|burn\w*)\b",
    ),
    (
        "Unknown",
        # Only used after no explicit accident mechanism matched above.
        r"\bseizure[- ]like symptoms?\b|"
        r"\bno further information (?:is|was) available\b",
    ),
]


def clean(value):
    """Collapse whitespace and replace the stray \\x19 character with an apostrophe."""
    text = "" if pd.isna(value) else str(value)
    text = text.replace("\x19", "'")
    return re.sub(r"\s+", " ", text).strip()


def first_match(text, rules, default):
    for label, pattern in rules:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return label
    return default


def predict_cause(text, model):
    """Use explicit mechanism evidence first, then the TF-IDF classifier."""
    override = first_match(text, CAUSE_OVERRIDES, default=None)
    if override is not None:
        return override
    return model.predict([text])[0]


def predict_activity(text):
    return first_match(text, ACTIVITY_RULES, default="Unknown")


def predict_equipment(text):
    found = []
    for label, pattern in EQUIPMENT_RULES:
        if re.search(pattern, text, flags=re.IGNORECASE) and label not in found:
            found.append(label)

    # Prefer specific equipment labels if they are also present.
    if "Other" in found and len(found) > 1:
        found.remove("Other")

    return "; ".join(found) if found else "None stated"


def predict_missing_controls(text):
    found = []
    for label, pattern in CONTROL_RULES:
        if re.search(pattern, text, flags=re.IGNORECASE) and label not in found:
            found.append(label)
    return "; ".join(found) if found else "Not stated"


def load_records(path, required_columns):
    df = pd.read_csv(path, usecols=required_columns)
    df["text"] = df[TEXT].map(clean)
    return df


def build_training_data(dev_all, dev30, test=None):
    """Exclude held-out IDs/text and conflicting duplicate narratives."""
    held_ids = set(dev30[ID].tolist())
    held_text = set(dev30["text"].str.lower().tolist())

    if test is not None:
        held_ids.update(test[ID].tolist())
        held_text.update(test["text"].str.lower().tolist())

    train = dev_all[
        ~dev_all[ID].isin(held_ids)
        & ~dev_all["text"].str.lower().isin(held_text)
        & dev_all["text"].ne("")
    ].copy()

    train["raw"] = train[CODE].fillna("(missing)").astype(str).str.strip()
    train["label"] = train["raw"].str.lower().map(CAUSE_MAP)

    print("\n=== Event type mapping review ===")
    mapping_table = (
        train.groupby(["raw", train["label"].fillna("-- EXCLUDED --")])
        .size()
        .sort_values(ascending=False)
    )
    print(mapping_table.to_string())

    train = train.dropna(subset=["label"]).copy()

    # Exclude every copy of a narrative if its mapped weak labels conflict.
    label_counts = train.groupby(train["text"].str.lower())["label"].nunique()
    conflicting_texts = set(label_counts[label_counts > 1].index)
    if conflicting_texts:
        print(
            f"\nExcluding {len(conflicting_texts)} narrative(s) "
            "with conflicting mapped labels."
        )
        train = train[~train["text"].str.lower().isin(conflicting_texts)].copy()

    train = train.drop_duplicates(subset=["text", "label"])

    if train["label"].nunique() < 2:
        raise SystemExit(
            "Fewer than 2 Cause classes in training data; check CAUSE_MAP."
        )

    print(f"\nTraining records after filtering: {len(train)}")
    print("Training class counts:")
    print(train["label"].value_counts().to_string())
    return train


def train_cause_model(train):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )
    model.fit(train["text"], train["label"])
    return model


def make_predictions(df, model):
    return pd.DataFrame(
        {
            ID: df[ID],
            "Cause": [predict_cause(t, model) for t in df["text"]],
            "Activity": [predict_activity(t) for t in df["text"]],
            "Equipment": [predict_equipment(t) for t in df["text"]],
            "Missing Control": [
                predict_missing_controls(t) for t in df["text"]
            ],
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-test",
        action="store_true",
        help=(
            "Generate test predictions from test_records_unlabelled.csv. "
            "Use only after dev review and baseline freeze."
        ),
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    for required_path in (DEV_FILE, DEV30_FILE):
        if not required_path.exists():
            raise SystemExit(
                f"Required file not found: {required_path}"
            )

    dev_all = load_records(DEV_FILE, [ID, TEXT, CODE])
    dev30 = load_records(DEV30_FILE, [ID, TEXT])

    test = None
    if args.run_test:
        if not TEST_FILE.exists():
            raise SystemExit(
                f"{TEST_FILE} not found; test predictions were not generated."
            )
        test = load_records(TEST_FILE, [ID, TEXT])

    train = build_training_data(dev_all, dev30, test)
    model = train_cause_model(train)

    dev_predictions = make_predictions(dev30, model)
    dev_path = OUTPUT_DIR / "predictions_baseline_dev.csv"
    dev_predictions.to_csv(dev_path, index=False)
    print(f"\nSaved {dev_path} ({len(dev_predictions)} rows)")

    if args.run_test:
        # Only unlabelled narrative columns are read for the test set.
        test_predictions = make_predictions(test, model)
        test_path = OUTPUT_DIR / "predictions_baseline_test.csv"
        test_predictions.to_csv(test_path, index=False)
        print(f"Saved {test_path} ({len(test_predictions)} rows)")
    else:
        print(
            "\nTest predictions NOT generated. Review dev_30 results, "
            "freeze the baseline, then run: python baseline.py --run-test"
        )


if __name__ == "__main__":
    main()
