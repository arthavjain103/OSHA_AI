"""Fatal vs nonfatal analysis by predicted activity and cause.

Joins OSHA severity (Degree of Injury) with the extracted Activity and Cause
labels and writes five figures plus summary tables into this folder.

The counts describe reported incidents only. The data has no exposure
denominator (hours worked per activity), so fatal share is not a risk rate.

Run from anywhere: python severity_analysis/fatality_figure.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Setup, load & validate data
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)

osha = pd.read_csv(ROOT / "data" / "OSHA.csv")
pred = pd.read_csv(ROOT / "prediction" / "predictions_all.csv")

for frame in [osha, pred]:
    frame["summary_nr"] = frame["summary_nr"].astype(str).str.strip()

# A repeated ID must not carry conflicting severity labels.
severity_check = (
    osha.groupby("summary_nr")["Degree of Injury"]
    .nunique(dropna=True)
)
conflicts = severity_check[severity_check > 1]

if len(conflicts) > 0:
    print("ERROR: Conflicting severity labels found:")
    print(
        osha[osha["summary_nr"].isin(conflicts.index)]
        [["summary_nr", "Degree of Injury"]]
        .to_string(index=False)
    )
    raise ValueError("Resolve conflicting severity labels before analysis.")

# Split narratives repeat an ID; keep one severity record per incident.
osha_unique = (
    osha[["summary_nr", "Degree of Injury"]]
    .drop_duplicates(subset="summary_nr")
)

df = osha_unique.merge(
    pred[["summary_nr", "Cause", "Activity"]],
    on="summary_nr",
    how="inner",
    validate="one_to_one"
)

df["Degree of Injury"] = df["Degree of Injury"].astype(str).str.strip()
df["Cause"] = df["Cause"].fillna("Unknown").astype(str).str.strip()
df["Activity"] = df["Activity"].fillna("Unknown").astype(str).str.strip()
df = df[df["Degree of Injury"].isin(["Fatal", "Nonfatal"])].copy()

print("Original OSHA rows:", len(osha))
print("Unique OSHA incidents:", len(osha_unique))
print("Prediction rows:", len(pred))
print("Matched valid incidents:", len(df))

print("\nSeverity distribution:")
print(df["Degree of Injury"].value_counts())

# Activity-cause severity aggregation
pair_data = (
    df.groupby(["Activity", "Cause", "Degree of Injury"])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

for col in ["Fatal", "Nonfatal"]:
    if col not in pair_data.columns:
        pair_data[col] = 0

pair_data["Total"] = pair_data["Fatal"] + pair_data["Nonfatal"]
pair_data["Fatal_Percentage"] = (
    pair_data["Fatal"] / pair_data["Total"] * 100
).round(2)
pair_data["Pair"] = pair_data["Activity"] + " | " + pair_data["Cause"]

top_fatal = pair_data.sort_values(
    ["Fatal", "Total"],
    ascending=False
)

print("\nTOP 15 ACTIVITY-CAUSE PAIRS BY FATAL COUNT:")
print(
    top_fatal[
        ["Activity", "Cause", "Fatal", "Nonfatal", "Total", "Fatal_Percentage"]
    ]
    .head(15)
    .to_string(index=False)
)

# Graph 1: fatal vs nonfatal distribution
severity_counts = df["Degree of Injury"].value_counts()

fig, ax = plt.subplots(figsize=(7, 6))
ax.pie(
    severity_counts.values,
    labels=severity_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"width": 0.42}
)
ax.set_title("Distribution of Fatal and Nonfatal Incidents")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_severity_distribution.png", dpi=300)
plt.close()

# Graph 2: top 10 activity-cause pairs by fatal count
top10 = pair_data.nlargest(10, "Fatal").sort_values("Fatal")

fig, ax = plt.subplots(figsize=(11, 7))
ax.barh(top10["Pair"], top10["Fatal"])
ax.set_title("Top 10 Activity-Cause Pairs by Fatal Incident Count")
ax.set_xlabel("Number of Fatal Incidents")
ax.set_ylabel("Activity | Cause")
ax.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "02_top_fatal_pairs.png", dpi=300)
plt.close()

# Graph 3: activity-cause fatality heatmap
known = df[
    ~df["Activity"].isin(["Other", "Unknown"])
    & ~df["Cause"].isin(["Other", "Unknown"])
].copy()

counts = known.groupby(
    ["Activity", "Cause", "Degree of Injury"]
).size().unstack(fill_value=0)

for col in ["Fatal", "Nonfatal"]:
    if col not in counts.columns:
        counts[col] = 0

counts["Total"] = counts["Fatal"] + counts["Nonfatal"]
counts = counts[counts["Total"] >= 20].copy()
counts["Fatal_Percentage"] = counts["Fatal"] / counts["Total"] * 100

heatmap_data = counts["Fatal_Percentage"].unstack("Cause")

if not heatmap_data.empty:
    values = heatmap_data.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(values)

    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(masked, aspect="auto")

    ax.set_xticks(range(len(heatmap_data.columns)))
    ax.set_xticklabels(heatmap_data.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels(heatmap_data.index)

    ax.set_title("Fatal Incident Percentage: Activity vs Cause")
    ax.set_xlabel("Cause")
    ax.set_ylabel("Activity")

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if not np.isnan(values[i, j]):
                ax.text(
                    j, i, f"{values[i, j]:.1f}%",
                    ha="center", va="center"
                )

    fig.colorbar(im, ax=ax, label="Fatal incidents (%)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_fatality_heatmap.png", dpi=300)
    plt.close()

# Graph 4: fatal vs nonfatal by activity
activity_data = (
    df.groupby(["Activity", "Degree of Injury"])
    .size()
    .unstack(fill_value=0)
)

for col in ["Fatal", "Nonfatal"]:
    if col not in activity_data.columns:
        activity_data[col] = 0

activity_data["Total"] = activity_data["Fatal"] + activity_data["Nonfatal"]
activity_data = activity_data.nlargest(10, "Total").sort_values("Total")

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(activity_data.index, activity_data["Fatal"], label="Fatal")
ax.barh(
    activity_data.index,
    activity_data["Nonfatal"],
    left=activity_data["Fatal"],
    label="Nonfatal"
)
ax.set_title("Fatal vs Nonfatal Incidents Across Activities")
ax.set_xlabel("Number of Incidents")
ax.set_ylabel("Activity")
ax.legend()
ax.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "04_activity_severity.png", dpi=300)
plt.close()

# Graph 5: fatal percentage by activity-cause pair
ranked = pair_data[
    ~pair_data["Activity"].isin(["Other", "Unknown"])
    & ~pair_data["Cause"].isin(["Other", "Unknown"])
    & (pair_data["Total"] >= 20)
].copy()

top_percentage = ranked.nlargest(
    10, "Fatal_Percentage"
).sort_values("Fatal_Percentage")

fig, ax = plt.subplots(figsize=(11, 7))
ax.barh(top_percentage["Pair"], top_percentage["Fatal_Percentage"])
ax.set_title(
    "Activity-Cause Pairs with Highest Fatal Share (Minimum 20 Reports)"
)
ax.set_xlabel("Fatal Incidents (%)")
ax.set_ylabel("Activity | Cause")
ax.set_xlim(0, 100)
ax.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "05_highest_fatal_percentage.png", dpi=300)
plt.close()

# Export supporting tables
export_cols = ["Activity", "Cause", "Fatal", "Nonfatal", "Total", "Fatal_Percentage"]

top_fatal[export_cols].to_csv(HERE / "activity_cause_summary.csv", index=False)
top_fatal[export_cols].head(15).to_csv(HERE / "top_15_fatal_pairs.csv", index=False)
ranked.sort_values("Fatal_Percentage", ascending=False)[export_cols].to_csv(
    HERE / "known_pairs_fatal_percentage.csv", index=False
)

print(f"Saved 5 figures and 3 tables in {HERE.relative_to(ROOT)}/")
