
import argparse
import pickle
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
RESULT_FILE = OUTPUT_DIR / "rag_eval_queries.csv"
BM25_PATH = BASE_DIR / "data" / "bm25.pkl"
TOP_N = 3

QUERIES = [
    "Shuttering for a bridge pier at 8 m height with a crane working nearby",
    "Installing roofing sheets on a warehouse roof using ladders",
    "Excavating a 2 m deep trench for a water pipeline",
    "Operating a mechanical power press to stamp metal parts",
    "Welding steel beams on the third floor of a building",
    "Lifting heavy steel girders with a mobile crane",
    "Working near overhead power lines while erecting a pole",
    "Cleaning a jammed conveyor belt in a processing plant",
    "Erecting scaffolding around a four-storey building",
    "Demolishing an interior concrete wall with a jackhammer",
    "Pouring concrete for a slab using a concrete pump",
    "Unloading pipes from a flatbed truck with a forklift",
    "Operating a skid-steer loader to move debris on site",
    "Working from a scissor lift to install ceiling ducts",
    "Drilling holes into a concrete ceiling from a ladder",
    "Backing a dump truck on site while workers are on foot",
    "Painting an exterior wall from a suspended platform",
    "Repairing a roof edge without guardrails in windy weather",
    "Working inside a trench next to heavy moving equipment",
    "Preparing lunch in the site canteen",
]


def run(use_llm):
    from pro.semantic import SemanticSearch
    from pro.hybrid import CombinedSearch

    with open(BM25_PATH, "rb") as f:
        keyword_search = pickle.load(f)

    search = CombinedSearch(keyword_search, SemanticSearch())

    if use_llm:
        from chat import generate_warnings

    rows, verified, total = [], 0, 0

    for qid, query in enumerate(QUERIES, start=1):
        results = search.search(query, top_n=TOP_N)

        incidents = [
            {
                "summary_nr": str(item["metadata"].get("summary_nr", "")),
                "degree_of_injury": item["metadata"].get("degree_of_injury", ""),
                "text": item["text"],
                "score": float(score),
            }
            for score, item in results
        ]

        warnings = (
            generate_warnings(query, incidents)
            if use_llm
            else [None] * len(incidents)
        )

        for rank, (inc, warn) in enumerate(
            zip(incidents, warnings), start=1
        ):
            row = {
                "query_id": qid,
                "query": query,
                "rank": rank,
                "summary_nr": inc["summary_nr"],
                "degree_of_injury": inc["degree_of_injury"],
                "score": round(inc["score"], 3),
                "narrative": inc["text"],
                "relevant": "",
            }

            if warn is not None:
                row.update(
                    control=warn["control"],
                    control_basis=warn["control_basis"],
                    quote=warn["quote"],
                    grounded=warn["grounded"],
                )
                verified += int(warn["grounded"])
                total += 1

            rows.append(row)

        print(f"[{qid:02d}/{len(QUERIES)}] {query}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULT_FILE, index=False)

    print(f"\nSaved {RESULT_FILE}")
    print("Fill the 'relevant' column with 1 or 0, then run score.")

    if use_llm:
        print(f"Quotes verified: {verified}/{total}")


def score():
    df = pd.read_csv(RESULT_FILE)

    df["relevant"] = pd.to_numeric(
        df["relevant"], errors="coerce"
    )

    if (
        df["relevant"].isna().any()
        or not df["relevant"].isin([0, 1]).all()
    ):
        raise SystemExit(
            "Fill every 'relevant' cell with 1 or 0 first."
        )

    per_query = (
        df.groupby(["query_id", "query"])["relevant"]
        .mean()
        .rename("precision_at_3")
    )

    print(per_query.round(2).to_string())

    print(
        f"\nMean Precision@{TOP_N}: {per_query.mean():.3f} "
        f"({int(df['relevant'].sum())}/{len(df)} "
        f"retrieved records relevant)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run", "score"])
    parser.add_argument("--llm", action="store_true")

    args = parser.parse_args()

    if args.mode == "run":
        run(args.llm)
    else:
        score()
