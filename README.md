# Construction Safety Pre-Task Warning System: Learning from OSHA Accident Reports

**Can past accident reports warn a site team before work starts?**

This system transforms free-text construction accident narratives into structured safety intelligence. It extracts causes, activities, equipment, and missing controls from OSHA reports, then retrieves the most relevant past accidents for planned work—with quoted evidence and preventive controls—to make toolbox talks data-driven and specific.

**Problem Context:** Safety teams run generic toolbox talks before risky work, so workers stop listening. Thousands of real accident narratives exist but are unstructured free text that cannot be searched, counted, or used proactively. This system makes that data actionable while keeping sensitive safety information on-premises using open-weight models.

## Quick Start

```bash
# 1. Clone and setup
git clone <repository-url>
cd rodic_a

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the pipeline (see Reproducing section for details)
python baseline.py                       # Generate dev predictions
python dev/evaluate.py                   # Evaluate dev performance
python baseline.py --run-test            # Run on test set
python combine_predictions.py            # Combine predictions
python eval/evaluate_final.py            # Final comparison
```

## Example Use Case

**Input:** "Shuttering for a bridge pier at 8 m height with a crane working nearby"

**Output:** 3 most similar past accidents with:

- Exact record IDs from OSHA database
- Short description of what happened
- Quoted evidence from the original narrative
- Specific preventive controls (stated or inferred from the retrieved records)
- Control basis (explicitly stated vs. reasonably inferred)

This turns generic safety talks into concrete, evidence-based warnings that workers can act on.

## Key Features

- **Dual Approach Comparison:** Baseline (TF-IDF + keyword rules) vs. LLM (open-weight Qwen model)
- **Four-Field Extraction:** Cause, Activity, Equipment (multi-label), Missing Control
- **Rigorous Evaluation:** 150 hand-labeled test records with second-annotator validation
- **Severity Analysis:** Fatal vs. nonfatal incidents by activity-cause pairs
- **Reproducible Pipeline:** Complete scripts from data to figures

## Data

| File                               | Rows                           | Purpose                                                                                                                             |
| ---------------------------------- | ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| `data/OSHA.csv`                    | 4,847 (4,844 unique incidents) | Full OSHA construction accident and injury set: narrative abstract plus coded fields (degree of injury, event type, body part, ...) |
| `data/development_records.csv`     | 4,697 (4,694 unique)           | Everything outside the test set; used for baseline training and tuning                                                              |
| `data/test_records_unlabelled.csv` | 150                            | Panel-assigned test records, narrative columns only                                                                                 |

Three IDs repeat because a narrative was split across several rows (`220873897`, `220957740`). They are treated as one incident each; their fragment predictions were replaced by predictions on the merged text (`prediction/duplicate_incidents_predictions.csv`).

The coded fields of the 150 test records were not used to build either system. In `OSHA.csv` the only injury categories are Fatal (2,961 of 4,844 incidents) and Nonfatal (1,883); there is no separate "hospitalised" class.

## Label scheme

Each record gets four fields plus a supporting quote and a confidence.

| Field                   | Values                                                                                                            |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Cause                   | Fall from height, Struck-by, Caught-in/between, Electrocution, Slip/trip, Fire/explosion, Other, Unknown          |
| Activity                | Roofing, Excavation, Lifting, Drilling, Welding, Material handling, Concrete/formwork, Demolition, Other, Unknown |
| Equipment (multi-label) | Crane, Ladder, Scaffold, Drill, Power press, Power tools, Vehicle, Excavator, Other, None stated                  |
| Missing Control         | Fall protection, Machine guarding, Load securing, Electrical isolation, Barricading, PPE, Other, Not stated       |
| Evidence                | Exact short phrase copied from the narrative                                                                      |
| Confidence              | High / Medium / Low                                                                                               |

Annotation rules that shape the numbers below:

- **Other** means the task or event is identifiable but outside the list; **Unknown** means it cannot be determined from the text.
- A control counts as missing only if the narrative says so explicitly. An accident alone is not evidence, and a live wire alone does not prove electrical isolation was missing.
- Not wearing a seat belt is labelled **Other**, not PPE.

## Method

- **Baseline** (`baseline.py`): TF-IDF + logistic regression for Cause, trained on the dataset's own coded _Event type_ mapped to the Cause scheme, plus narrow keyword overrides for causes that field does not cover (electrocution, fire, slip/trip). Activity, Equipment and Missing Control use ordered keyword rules. It was tuned on a 30-record dev sample drawn from the development set (`dev/`), frozen, and only then run on the test set.
- **LLM**: an open-weight instruct model, prompted with the label scheme above and decoded greedily (no sampling). It returns JSON with the four fields, Evidence and Confidence. Output that cannot be parsed falls back to `Unknown / Unknown / (no equipment) / Not stated / Low`.
- **Gold labels**: all 150 test records were labelled by hand (`labels/manual_labels.csv`). A second annotator independently labelled 50 of them (`labels/second_annotator.csv`).

## Results

### Annotator agreement (50 shared records)

| Field                                |     Agreement | Cohen's κ |
| ------------------------------------ | ------------: | --------: |
| Cause                                |         0.880 |     0.840 |
| Activity                             |         0.860 |     0.802 |
| Missing Control                      |         0.820 |     0.477 |
| Equipment (exact set / mean Jaccard) | 0.860 / 0.860 |       n/a |

Missing Control has high raw agreement but moderate κ because "Not stated" accounts for 124 of the 150 gold labels; κ penalises agreement that class imbalance would produce by chance.

### Baseline vs LLM (150 test records, hand labels as gold)

| Field           | Metric             |  Baseline |       LLM |
| --------------- | ------------------ | --------: | --------: |
| Cause           | Accuracy           |     0.800 | **0.813** |
|                 | Macro-F1           |     0.723 | **0.790** |
| Activity        | Accuracy           |     0.553 | **0.640** |
|                 | Macro-F1           | **0.487** |     0.413 |
| Equipment       | Exact-set accuracy |     0.633 | **0.740** |
|                 | Micro-F1           |     0.634 | **0.764** |
|                 | Mean Jaccard       |     0.640 | **0.747** |
| Missing Control | Accuracy           |     0.840 | **0.907** |
|                 | Macro-F1           |     0.314 | **0.731** |

Full per-class reports are printed by `eval/evaluate_final.py`; the table above is `outputs/final_model_comparison.csv`.

Reading these numbers:

- **Eight of the 150 LLM records are parse-failure fallbacks** and are scored as errors. Excluding them, LLM accuracy is 0.859 (Cause), 0.676 (Activity), 0.796 (Equipment) and 0.908 (Missing Control).
- Activity is the weak field for both methods. 84 of the 150 gold activities are "Other" and 27 are "Unknown", so most records do not fit a named activity; this also explains why the LLM beats the baseline on accuracy but not on macro-F1.
- Missing Control is dominated by "Not stated" (124 of 150), so accuracy flatters any system that rarely predicts a control. Use macro-F1.
- The LLM reports "High" confidence on 141 of 150 records while being wrong on 14–54 records per field, so its confidence is not a usable reliability signal.
- Per-record disagreements are in `outputs/error_analysis.csv`.

### Dev set (30 records)

Cause 0.900, Activity 0.967, Equipment 1.000, Missing Control 0.967. The baseline rules were adjusted using these records, so these figures are optimistic and are not the headline result.

### Fatal vs nonfatal by activity and cause

`severity_analysis/` joins `Degree of Injury` with the predicted Activity and Cause for all 4,844 incidents. Among pairs where both labels are specific (neither Other nor Unknown) and at least 20 reports exist:

| Activity          | Cause             | Fatal | Nonfatal | Fatal share |
| ----------------- | ----------------- | ----: | -------: | ----------: |
| Excavation        | Caught-in/between |    37 |        9 |       80.4% |
| Roofing           | Fall from height  |    95 |       36 |       72.5% |
| Material handling | Struck-by         |    52 |       21 |       71.2% |
| Material handling | Fall from height  |    28 |       25 |       52.8% |
| Material handling | Caught-in/between |    30 |       40 |       42.9% |

The largest raw fatal counts sit in pairs involving "Other" or "Unknown" activity, because those labels cover most records.

**These reports cannot show how risky an activity is.**

- **No exposure data:** The dataset contains only reported incidents with no denominator (hours worked, tasks performed). A "fatal share" is not a probability or true risk rate.
- **Selection bias:** Fatal events are far more likely to be reported and investigated than minor injuries, inflating the fatal share relative to all injuries.
- **Model errors:** Activity and cause labels come from extraction models with 55-81% accuracy, propagating errors into the severity analysis.
- **Missing context:** Short narrative abstracts often lack detail, forcing many labels into "Unknown" or "Other" categories.

**What the data CAN show:** Which activity-cause combinations, when incidents do occur and get reported, most often result in fatalities. This highlights where the consequences are most severe when controls fail.

### Severity Analysis Figures

#### 1. Distribution of Fatal and Nonfatal Incidents

![Severity Distribution](severity_analysis/figures/01_severity_distribution.png)

Over 61% of reported construction incidents in the OSHA dataset resulted in fatalities, highlighting the severe consequences when safety controls fail.

#### 2. Top 10 Activity-Cause Pairs by Fatal Incident Count

![Top Fatal Pairs](severity_analysis/figures/02_top_fatal_pairs.png)

Falls from height during "Other" activities dominate absolute fatal counts, with over 300 deaths, followed by unknown activity-cause combinations.

#### 3. Fatal Incident Percentage: Activity vs Cause Heatmap

![Fatality Heatmap](severity_analysis/figures/03_fatality_heatmap.png)

Excavation caught-in/between incidents show the highest fatality rate at 80.4%, while material handling struck-by incidents result in death 71.2% of the time when reported.

#### 4. Fatal vs Nonfatal Incidents Across Activities

![Activity Severity](severity_analysis/figures/04_activity_severity.png)

Most incidents fall into "Other" or "Unknown" categories, but specific activities like roofing, material handling, and excavation show distinct fatal/nonfatal patterns.

#### 5. Activity-Cause Pairs with Highest Fatal Share

![Highest Fatal Percentage](severity_analysis/figures/05_highest_fatal_percentage.png)

Among well-documented pairs (≥20 reports), excavation caught-in/between leads at 80.4% fatality, followed by roofing falls at 72.5% and material handling struck-by at 71.2%.

Figures are in `severity_analysis/figures/`.

## Why This Matters

Traditional toolbox talks fail because they're generic. "Watch for struck-by hazards" feels abstract. But showing workers that 71% of struck-by incidents during material handling in past reports resulted in death—with specific examples and controls—creates urgency and actionable awareness.

This system:

- Makes thousands of accident narratives searchable and actionable
- Provides evidence-based, specific warnings for planned work
- Keeps sensitive safety data on-premises with open-weight models
- Turns reactive incident databases into proactive safety tools


### Why NumPy Instead of FAISS or Pinecone?

For around **4,850 records with 768-dimensional embeddings**, the entire vector matrix takes only about **15 MB** of memory. At this scale, NumPy's direct dot product is sufficient to calculate exact cosine similarity in under 2 ms, without any approximate nearest-neighbor (ANN) recall loss.

We chose NumPy over FAISS because a separate ANN index would add unnecessary complexity and native dependency issues, especially on Windows, without providing a meaningful speed benefit for our current dataset.

Similarly, keeping embeddings local avoids network latency, API key configuration, and cloud costs associated with Pinecone, making the project self-contained and easy to run offline.

**Scalability:** This approach works well for our current dataset. As the number of records grows into hundreds of thousands or millions, we can move to a vector database like **Pinecone** for managed indexing, scalable similarity search, and cloud-based storage. This keeps the current implementation lightweight while leaving room for future growth.

## Repository Layout

```
├── baseline.py                     # TF-IDF + logistic regression baseline
├── train.py                        # LLM extraction using Qwen model
├── combine_predictions.py          # Merge dev + test predictions
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore patterns
├── .env                            # Environment variables (API keys)
│
├── data/                           # Source datasets
│   ├── OSHA.csv                    # Full accident dataset (4,847 rows)
│   ├── development_records.csv     # Training/tuning set (4,697 rows)
│   └── test_records_unlabelled.csv # Test set narratives only (150 rows)
│
├── dev/                            # Development set evaluation
│   ├── dev_30.csv                  # 30-record tuning sample
│   ├── evaluate.py                 # Score dev predictions
│   ├── error.py                    # Dev error analysis
│   └── make_dev.py                 # Create dev sample (seed 7)
│
├── labels/                         # Manual annotations
│   ├── manual_labels.csv           # Primary annotator (150 records)
│   └── second_annotator.csv        # Second annotator (50 records)
│
├── prediction/                     # Model outputs
│   ├── prediction_dev.csv          # Dev predictions (Claude)
│   ├── predictions_llm_test.csv    # Test predictions (open-weight)
│   ├── predictions_baseline_test.csv
│   ├── predictions_all.csv         # Combined 4,844-row predictions
│   └── duplicate_incidents_predictions.csv
│
├── eval/                           # Evaluation scripts
│   ├── agreement.py                # Inter-annotator agreement
│   ├── evaluate_final.py           # Final model comparison
│   └── error_analysis.py           # Per-record disagreement analysis
│
├── severity_analysis/              # Fatal vs nonfatal analysis
│   ├── fatality_figure.py          # Generate analysis and figures
│   └── figures/                    # Output charts and tables
│
├── rag/                            # RAG implementation (in progress)
│   ├── ingest.py                   # Document ingestion
│   ├── chat.py                     # Safety assistant chatbot
│   ├── prepare_data.py             # Data preparation
│   └── data/                       # RAG embeddings and indices
│
├── outputs/                        # Metrics and analysis tables
│   ├── final_model_comparison.csv
│   ├── error_analysis.csv
│   └── dev_comparison.csv
│
└── missing_values/                 # Missing value analysis
```

## Reproducing

### Prerequisites

- Python 3.10 or higher
- Dependencies listed in `requirements.txt`

### Installation

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline

Run everything from the project root, in this order:

```bash
# Step 1: Development set predictions and evaluation
python baseline.py                       # Generate dev_30 predictions (tuning only)
python dev/evaluate.py                   # Dev scores -> outputs/dev_comparison.csv
python dev/error.py                      # Dev disagreements

# Step 2: Test set predictions (run once, after baseline is frozen)
python baseline.py --run-test            # Test set predictions
python combine_predictions.py            # Combine into prediction/predictions_all.csv

# Step 3: Final evaluation and analysis
python eval/agreement.py                 # Annotator agreement metrics
python eval/evaluate_final.py            # Baseline vs LLM -> outputs/final_model_comparison.csv
python eval/error_analysis.py            # Per-record disagreements -> outputs/error_analysis.csv
python severity_analysis/fatality_figure.py  # Generate severity analysis figures
```

**Note:** Every script resolves paths from its own location, so the working directory does not matter. `dev/make_dev.py` creates the dev sample (seed 7) and refuses to overwrite an existing one.

## Notes on the predictions

- `prediction/prediction_dev.csv` (4,697 rows) was produced by Claude, not by an open-weight model. `prediction/predictions_llm_test.csv` (150 rows) is the open-weight model's output. The combined `predictions_all.csv` therefore mixes two models. It is used only for the severity analysis; every model comparison uses the 150 test records alone.
- Equipment lists are semicolon-separated in model outputs and comma-separated in the hand-label files. The evaluation scripts accept both.
