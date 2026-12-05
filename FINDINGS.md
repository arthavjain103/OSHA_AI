# Evaluation Results and Key Findings

## Executive Summary

This document presents the evaluation results from comparing a TF-IDF baseline with an open-weight LLM for extracting structured safety information from OSHA construction accident narratives.

**Bottom Line:** The LLM outperforms the baseline on 3 out of 4 extraction fields, with the most significant improvement in Missing Control prediction (90.7% vs 84.0% accuracy, 0.731 vs 0.314 macro-F1).

---

## Model Performance Comparison

### Overall Results (150 Test Records)

| Field               | Metric       |  Baseline |       LLM | Winner   |
| ------------------- | ------------ | --------: | --------: | -------- |
| **Cause**           | Accuracy     |     80.0% | **81.3%** | LLM      |
|                     | Macro F1     |     0.723 | **0.790** | LLM      |
| **Activity**        | Accuracy     |     55.3% | **64.0%** | LLM      |
|                     | Macro F1     | **0.487** |     0.413 | Baseline |
| **Equipment**       | Exact Match  |     63.3% | **74.0%** | LLM      |
|                     | Micro F1     |     0.634 | **0.764** | LLM      |
|                     | Mean Jaccard |     0.640 | **0.747** | LLM      |
| **Missing Control** | Accuracy     |     84.0% | **90.7%** | LLM      |
|                     | Macro F1     |     0.314 | **0.731** | LLM      |

---

## Field-by-Field Analysis

### 1. Cause Prediction — LLM Better

**Winner: LLM** (81.3% accuracy vs 80.0%)

#### LLM Strengths:

- Excellent performance on **Electrocution** (91% precision, 100% recall, F1=0.95)
- Perfect scores on **Fire/Explosion** (100% F1)
- Handles **Unknown** cases better (50% recall vs 0% for baseline)
- More balanced performance across all cause types (macro F1: 0.790 vs 0.723)

#### Baseline Weaknesses:

- Cannot predict "Unknown" at all (0% recall)
- Lower recall on Electrocution (70% vs 100%)

#### Key Insight:

LLM's ability to understand context helps it distinguish between similar causes and handle ambiguous cases better than keyword-based approaches.

---

### 2. Activity Prediction — Mixed Results

**Accuracy Winner: LLM** (64.0% vs 55.3%)  
**Macro F1 Winner: Baseline** (0.487 vs 0.413)

#### Why Activity is Hard:

- **84 out of 150** gold labels are "Other"
- **27 out of 150** are "Unknown"
- Only **39 records** (26%) fit the predefined activity taxonomy

#### Where LLM Wins:

- **Material Handling**: 94% recall, F1=0.64 (vs baseline's 11% recall, F1=0.19)
- **Roofing**: 100% recall (vs 50%)
- Better at recognizing specific activities from narrative context

#### Where Baseline Competes:

- Higher precision on some rare classes (Concrete/formwork, Demolition)
- Better macro-F1 due to more conservative predictions

#### Key Insight:

Activity is the weakest field for both models because most real-world construction work doesn't fit neat taxonomic categories. The LLM's higher accuracy reflects its tendency to guess "Other" more often, while the baseline's macro-F1 reflects more balanced class predictions.

---

### 3. Equipment Prediction (Multi-label) — LLM Much Better

**Winner: LLM** (74.0% exact match vs 63.3%)

- **Micro F1**: 0.764 vs 0.634 (+20.5%)
- **Mean Jaccard**: 0.747 vs 0.640 (+16.7%)

#### Why LLM Excels:

- Multi-label equipment prediction requires understanding relationships between entities
- LLM can identify equipment mentioned implicitly or through pronouns
- Better at recognizing when multiple equipment types are involved

#### Key Insight:

The 11-point improvement in exact match accuracy is substantial for a multi-label task, showing the LLM's superior contextual understanding.

---

### 4. Missing Control Prediction — LLM Dominant

**Winner: LLM** (90.7% accuracy vs 84.0%)

This is the **largest performance gap** between the two models.

#### Macro F1 Comparison:

- **LLM**: 0.731
- **Baseline**: 0.314 (**233% improvement**)

#### Why This Matters:

- **124 out of 150** records have "Not stated" as the gold label
- Baseline essentially predicts "Not stated" for almost everything
  - 100% recall on "Not stated"
  - 0% recall on most other controls
- LLM shows balanced performance across all control types:
  - Electrical isolation: 50% recall
  - Fall protection: 60% recall
  - Machine guarding: 100% recall
  - Load securing: 100% recall

#### Key Insight:

Missing Control requires the most nuanced text understanding (Was control explicitly mentioned? Was it missing or just unused?). The LLM's 73.1% macro-F1 vs baseline's 31.4% demonstrates that semantic understanding, not just keywords, is essential for this field.

---

## Inter-Annotator Agreement

Agreement measured on 50 shared records between two independent annotators:

| Field           | Agreement |       Cohen's κ | Interpretation |
| --------------- | --------: | --------------: | -------------- |
| Cause           |     88.0% |           0.840 | Excellent      |
| Activity        |     86.0% |           0.802 | Excellent      |
| Equipment       |     86.0% | 0.860 (Jaccard) | Excellent      |
| Missing Control |     82.0% |           0.477 | Moderate       |

### Why Missing Control Has Lower Kappa:

- 82% raw agreement is good
- Moderate κ (0.477) due to class imbalance
- "Not stated" appears in 124/150 gold labels (82.7%)
- κ penalizes agreement that could occur by chance due to imbalance

**Validation:** High agreement scores (>82% across all fields) validate that the labeling scheme is well-defined and reproducible.

---

## Severity Analysis: Fatal vs Nonfatal

### Highest Fatality Rates by Activity-Cause Pairs

(Minimum 20 incidents, excluding "Other"/"Unknown")

| Activity          | Cause             | Fatal | Nonfatal | Fatal Share |
| ----------------- | ----------------- | ----: | -------: | ----------: |
| Excavation        | Caught-in/between |    37 |        9 |   **80.4%** |
| Roofing           | Fall from height  |    95 |       36 |   **72.5%** |
| Material handling | Struck-by         |    52 |       21 |   **71.2%** |
| Material handling | Fall from height  |    28 |       25 |       52.8% |
| Material handling | Caught-in/between |    30 |       40 |       42.9% |

### Critical Limitations (Why These Are NOT Risk Rates):

1. **No exposure denominator**: No data on hours worked or tasks performed
   - Cannot calculate probability of injury per task
   - Fatal share ≠ probability of death

2. **Selection bias**: Fatal incidents far more likely to be:
   - Reported to OSHA
   - Fully investigated
   - Included in public database
   - Result: Fatal share is likely inflated relative to all injuries

3. **Model extraction errors**:
   - Cause accuracy: 81.3%
   - Activity accuracy: 64.0%
   - Errors propagate into severity analysis

4. **Short narratives**:
   - Many records are fragments
   - 56% of activities are "Other" or "Unknown"
   - Missing context prevents accurate classification

### What the Data CAN Show:

**When incidents are reported, which activity-cause combinations most often result in fatalities?**

This highlights where **consequences are most severe** when controls fail, even if we can't calculate true risk rates.

---

## Critical Insights

### 1. LLM's Biggest Advantage: Semantic Understanding

The 233% improvement in Missing Control macro-F1 shows that semantic understanding is essential for safety extraction. Keywords can't distinguish:

- Was a control missing vs. unused vs. failed?
- Is the narrative describing what happened vs. what should have happened?

### 2. Activity Taxonomy Doesn't Fit Reality

With 74% of activities being "Other" or "Unknown", the predefined taxonomy poorly matches real construction work. Future work should:

- Use open-ended extraction
- Cluster emergent activity patterns
- Let the taxonomy emerge from the data

### 3. High Annotator Agreement Validates the Approach

Agreement >82% across all fields indicates:

- Label scheme is clear and reproducible
- Task is well-defined
- Results are consistent across annotators

### 4. Confidence Scores Are Not Calibrated

LLM reports "High" confidence on 141/150 records (94%) while making errors on 14-54 records per field. The confidence score is **not a usable reliability signal** without calibration.

---

## Files and Artifacts

All evaluation outputs are in `outputs/`:

- `final_model_comparison.csv` - Summary metrics table
- `annotator_agreement_pairs.csv` - Agreement analysis on 50 shared records
- `error_analysis.csv` - Per-record disagreements between models and gold labels
- `dev_comparison.csv` - Dev set results (30 records, used for tuning)

Severity analysis figures in `severity_analysis/figures/`

---
