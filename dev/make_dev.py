"""Draw the 30-record development sample used to tune the baseline.

Records come from development_records.csv only (never the test set) and the
draw is seeded, so it is reproducible. Existing files are never overwritten
because dev_30_labels.csv holds hand-entered labels.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEV_FILE = ROOT / "data" / "development_records.csv"
TEST_FILE = ROOT / "data" / "test_records_unlabelled.csv"
DEV_OUTPUT = ROOT / "dev" / "dev_30.csv"
LABEL_OUTPUT = ROOT / "dev" / "dev_30_labels.csv"

REQUIRED = ["summary_nr", "Abstract Text"]
LABEL_COLUMNS = ["Cause", "Activity", "Equipment", "Missing Control", "Evidence", "Confidence"]


def main():
    if DEV_OUTPUT.exists():
        print(f"{DEV_OUTPUT.name} already exists; not overwriting.")
        return

    dev = pd.read_csv(DEV_FILE)
    test = pd.read_csv(TEST_FILE)

    for col in REQUIRED:
        if col not in dev.columns or col not in test.columns:
            raise ValueError(f"Missing column: {col}")

    dev["summary_nr"] = dev["summary_nr"].astype(str)
    test["summary_nr"] = test["summary_nr"].astype(str)
    dev["Abstract Text"] = dev["Abstract Text"].fillna("").astype(str).str.strip()

    dev = dev.drop_duplicates("summary_nr").drop_duplicates("Abstract Text")

    if set(dev["summary_nr"]) & set(test["summary_nr"]):
        raise ValueError("Test IDs found in development records")
    if len(dev) < 30:
        raise ValueError("Fewer than 30 eligible records")

    sample = dev.sample(n=30, random_state=7)[REQUIRED]
    sample.to_csv(DEV_OUTPUT, index=False)

    if not LABEL_OUTPUT.exists():
        template = pd.DataFrame({"summary_nr": sample["summary_nr"]})
        for col in LABEL_COLUMNS:
            template[col] = ""
        template.to_csv(LABEL_OUTPUT, index=False)

    print(f"Created {DEV_OUTPUT.name} ({len(sample)} rows) and a blank label template.")


if __name__ == "__main__":
    main()
