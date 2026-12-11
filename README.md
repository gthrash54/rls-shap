# RLS survey: XGBoost and SHAP analysis

Exploratory machine learning analysis of the RLS Foundation national survey. The question: which respondent
characteristics are associated with willingness to undergo invasive RLS procedures (minimally invasive implanted
device such as peripheral nerve stimulation, temporary spinal cord stimulation trial, permanent spinal cord
stimulator, and invasive surgery such as deep brain stimulation)?

## Data

The raw survey export is not in this repository because it contains IP addresses, location, zip codes, and free
text. To reproduce, place the Qualtrics export in this folder as `RLS_National_Survey_2026-08-24.csv`.
`clean_ml.py` drops direct identifying fields such as IP addresses and location, but its derived dataset retains response IDs and participant-level information. Both raw and derived data must remain private.

## Setup

Keep the virtual environment outside synced folders such as Dropbox.

```bash
python3 -m venv ~/.venvs/rls
~/.venvs/rls/bin/pip install -r requirements.txt
```

The original project documents Python 3.13 and the pinned versions in `requirements.txt`. This publication copy has been syntax-checked; dependency installation and the full analysis have not been rerun for this copy.

## Run

```bash
~/.venvs/rls/bin/python clean_ml.py               # derived/ml_ready.csv, derived/cleaning_log.txt
~/.venvs/rls/bin/python 01_xgboost_RLSsurvey.py   # out/ (figures and tables)
```

## Sample

643 response rows, 615 after removing Qualtrics previews, 514 consented, 402 complete on all IRLS, interest, and
willingness items, 401 after removing one internal test entry, and 394 after excluding IRLS total = 0.

## Analysis

- Outcome: mean willingness across the 4 invasive procedures >= 3 (likely or extremely likely).
- Features (42): the 10 IRLS items, age, gender, race, education, employment, living arrangement, and symptom
  time of day. Interest and willingness items are excluded to prevent leakage.
- Models: XGBoost with fixed hyperparameters, compared with logistic regression.
- Validation: 10 repeats of 5-fold cross-validation, stratified by outcome and grouped so respondents sharing an IP
  address stay in the same fold.
- Interpretation: SHAP values from XGBoost refit to all respondents; odds ratios from logistic regression.

Random seeds are fixed (cross-validation seeds 0 to 9, XGBoost `random_state=42`). The original project reports cross-validated AUCs of 0.627 for XGBoost and 0.618 for logistic regression; these values have not been independently reproduced for this publication copy.

## Files

| File | Purpose |
|---|---|
| `clean_ml.py` | Raw export to ML-ready dataset, with self-checks |
| `01_xgboost_RLSsurvey.py` | Cross-validation, SHAP, tables, and figures |
| `figures.py` | SHAP summary and odds ratio forest plot |
| `tables.py` | Performance, SHAP interpretation, and odds ratio tables |


## Public repository scope

This repository contains analysis code only. Raw surveys, the Qualtrics questionnaire export, derived participant-level datasets, generated outputs, and manuscript drafts are excluded. Answer labels used by the code are embedded in the Python modules; the questionnaire export is not needed at runtime.

The cleaning checks are specific to the original 394-respondent sample. An optional comparison with `../analysis/derived/analytic.csv` runs only when that private reference file exists. Reproduction requires authorized access to the original survey export.

SHAP values explain a model refit on the full analysis sample; they are not held-out explanations or causal effects. Cross-validation metrics are calculated separately.
