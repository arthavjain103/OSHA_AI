
import re
import pandas as pd

from langchain_core.documents import Document


REQUIRED_COLUMNS = ["summary_nr", "Abstract Text"]


def clean_text(value):
    """Clean whitespace and encoding artifacts."""

    if pd.isna(value):
        return ""

    text = str(value)
    text = text.replace("\x19", "'")

    return re.sub(r"\s+", " ", text).strip()


def merge_fragments(series):
    """
    Merge fragments belonging to the same incident.
    Remove exact duplicate fragments without discarding
    potentially meaningful shorter fragments.
    """

    parts = []

    for text in series:
        text = text.strip()

        if text and text not in parts:
            parts.append(text)

    return " ".join(parts)


def load_documents(csv_path):

    df = pd.read_csv(
        csv_path,
        dtype={"summary_nr": str}
    )

    print(f"Loaded {len(df)} rows")

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Clean incident IDs
    df["summary_nr"] = (
        df["summary_nr"]
        .fillna("")
        .str.strip()
    )

    # Clean narrative
    df["Abstract Text"] = df["Abstract Text"].map(clean_text)

    # Ensure metadata column exists
    if "Degree of Injury" not in df.columns:
        df["Degree of Injury"] = ""

    df["Degree of Injury"] = (
        df["Degree of Injury"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Remove records without ID or narrative
    df = df[
        df["summary_nr"].ne("")
        & df["Abstract Text"].ne("")
    ]

    # One incident = one document
    incidents = (
        df.groupby("summary_nr", sort=False)
        .agg({
            "Abstract Text": merge_fragments,
            "Degree of Injury": "first"
        })
        .reset_index()
    )

    docs = []

    for _, row in incidents.iterrows():

        docs.append(
            Document(
                page_content=row["Abstract Text"],
                metadata={
                    "source": "OSHA",
                    "summary_nr": row["summary_nr"],
                    "degree_of_injury": row["Degree of Injury"]
                }
            )
        )

    print(
        f"Built {len(docs)} incident documents"
    )

    return docs
