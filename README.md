# Credit Risk Scorecard & Default Prediction

An industry-standard credit scoring system built on the **Home Credit Default Risk** dataset. Combines a interpretable WoE logistic regression scorecard with a LightGBM challenger model, SHAP explainability, and an interactive Streamlit dashboard.

---

## Demo

![Dashboard Demo](models/artifacts/shap_summary.png)

---

## Features

- **WoE Encoding** — custom Weight of Evidence encoder with IV-based feature selection (no scorecardpy dependency)
- **Logistic Regression Scorecard** — outputs a 300–850 credit score using industry-standard PDO scaling
- **LightGBM Challenger** — gradient boosted trees for AUC benchmarking against the scorecard
- **SHAP Explainability** — per-prediction waterfall plots showing top 5 decision drivers, mirroring regulatory model explainability requirements
- **Streamlit Dashboard** — real-time credit assessment with gauge chart, risk band, dual model probabilities, and feature attribution table

---

## Project Structure

```
credit_risk_scorecard/
│
├── data/
│   └── raw/                        # ← place application_train.csv here
│
├── src/
│   ├── config.py                   # all paths, hyperparameters, score functions
│   ├── features/
│   │   └── woe_encoder.py          # WoEBinner + WoEPipeline (custom implementation)
│   ├── models/
│   │   └── train.py                # full training pipeline → saves all artifacts
│   └── dashboard/
│       └── app.py                  # Streamlit dashboard
│
├── models/                         # auto-created by train.py
│   ├── scorecard.joblib
│   ├── lgb_challenger.joblib
│   ├── woe_pipeline.joblib
│   └── artifacts/
│       ├── metrics.json
│       ├── iv_table.csv
│       └── shap_summary.png
│
└── pyproject.toml
```

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/ankitrawat448/credit_risk_scorecard.git
cd credit_risk_scorecard

uv venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

uv pip install pandas numpy scikit-learn lightgbm shap streamlit matplotlib plotly joblib scipy
```

### 2. Download the dataset

Download `application_train.csv` from [Kaggle — Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data) and place it at:

```
data/raw/application_train.csv
```

### 3. Train

```bash
python -m src.models.train
```

Expected output:
```
LR Scorecard  — AUC-ROC: 0.76xx | AUC-PR: 0.2xxx
LightGBM      — AUC-ROC: 0.78xx | AUC-PR: 0.2xxx
```

### 4. Launch dashboard

```bash
streamlit run src/dashboard/app.py
```

---

## How It Works

### Weight of Evidence (WoE) Encoding

For each bin `i` of a feature:

```
WoE_i = ln( P(Defaults | bin_i) / P(Non-Defaults | bin_i) )
IV    = Σ ( P(Defaults) - P(Non-Defaults) ) × WoE_i
```

Features with `IV < 0.02` are discarded as non-predictive. The custom `WoEPipeline` handles continuous binning (equal-frequency), categorical grouping, rare category collapsing, and missing value bins — all without scorecardpy.

### Credit Score Scaling (PDO Method)

The logistic regression output is converted to a 300–850 score using the industry-standard Points to Double Odds formula:

```
score = BASE_SCORE - (PDO / ln2) × log_odds
```

At the base odds (10:1 good:bad), score = 650. Every 20 points, the odds double.

| P(Default) | Credit Score | Risk Band |
|---|---|---|
| 1% | ~716 | Low Risk |
| 5% | ~669 | Medium Risk |
| 8% | ~654 | Medium Risk |
| 15% | ~634 | Medium Risk |
| 30% | ~608 | High Risk |
| 50% | ~584 | High Risk |

### SHAP Explainability

A `shap.TreeExplainer` is fitted on the LightGBM challenger. For each applicant the dashboard computes per-feature SHAP values and surfaces the **top 5 decision drivers** as a waterfall chart — showing which features increased or decreased the default risk and by how much.

This mirrors the explainability requirements under **SR 11-7** and **GDPR Article 22** for automated credit decisions.

---

## Model Performance

| Model | AUC-ROC | AUC-PR |
|---|---|---|
| WoE Logistic Regression | ~0.76 | ~0.24 |
| LightGBM Challenger | ~0.78 | ~0.26 |

Evaluated on a stratified 20% hold-out test set. Class imbalance (~8% default rate) handled via `class_weight="balanced"` in LightGBM.

---

## Stack

| Component | Technology |
|---|---|
| Data processing | pandas, numpy |
| WoE encoding | Custom implementation |
| Scorecard model | scikit-learn LogisticRegression |
| Challenger model | LightGBM |
| Explainability | SHAP TreeExplainer |
| Dashboard | Streamlit + Plotly |
| Serialisation | joblib |

---

## Dataset

[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) — 307,511 loan applications, 122 features, 8.07% default rate.
