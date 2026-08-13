# Module 5 — Feature Engineering & Data Preprocessing
### Customer Personality Segmentation Project

Transforms a cleaned customer dataset into a machine-learning-ready dataset for
clustering — behavioral feature creation, categorical encoding, skew correction,
scaling, and a reusable preprocessing pipeline.

---

## 📌 Overview

| | |
|---|---|
| **Input** | `customer_personality_cleaned.csv` (2,237 rows, 32 columns — output of Module 4) |
| **Output** | ML-ready dataset (2,237 rows, 28 numeric columns) |
| **Engineered features** | 13 new behavioral features |
| **Features selected for clustering** | 18 (13 numeric + 5 categorical) |
| **Validation** | ✅ All checks passed — no missing values, no duplicates, fully numeric, scaling verified |

## 📁 Repository Structure

```
├── Customer_Segmentation_Feature_Engineering.ipynb   # Full notebook — Tasks 1-8, executed
├── preprocessing_pipeline.py                          # Reusable fit/transform pipeline (Task 7)
├── customer_personality_feature_engineered.csv        # Dataset + 13 new features (Task 1 output)
├── customer_personality_ml_ready.csv                  # Encoded + transformed + scaled (Task 8 output)
├── Feature_Dictionary.pdf                              # Task 6 — formula, purpose, business significance
├── Feature_Selection_Report.pdf                        # Task 3 — selected features + justification
├── Final_Validation_Report.pdf                         # Task 8 — readiness checklist
└── README.md
```

## 🛠️ Tasks Completed

1. **Customer Feature Creation** — 13 behavioral features (age, tenure, spending, purchases, digital engagement, deal dependency, shopping channel, product preference, activity level, etc.)
2. **Categorical Feature Encoding** — Ordinal encoding for `Education` / `Customer_Activity_Level`; One-Hot encoding for `Marital_Status` / `Preferred_Shopping_Channel` / `Product_Preference`
3. **Feature Selection** — 45 columns → 18 selected features, redundant raw columns dropped in favor of engineered aggregates
4. **Skewness & Transformation** — `sqrt` / `log1p` applied to `Total_Spending`, `Avg_Spending_Per_Purchase`, `Deal_Dependency`, `Digital_Engagement` (transform chosen empirically per feature)
5. **Feature Scaling** — StandardScaler selected after comparing against MinMaxScaler and RobustScaler
6. **Documentation** — full feature dictionary (formula, purpose, business significance, expected impact)
7. **Preprocessing Pipeline** — reusable `CustomerSegmentationPreprocessor` class, verified against an unseen "future batch" split
8. **Final Validation** — 11-point readiness checklist, all passed

## 🧩 Engineered Features

| Feature | Description |
|---|---|
| `Customer_Age` | Age as of the dataset snapshot date |
| `Customer_Tenure` | Days since enrollment |
| `Total_Children` | Kids + teens at home |
| `Family_Size` | Household size (children + estimated adults) |
| `Total_Spending` | Total spend across all 6 product categories |
| `Total_Purchases` | Total transactions across deals + 3 channels |
| `Total_Campaign_Acceptance` | Campaigns accepted out of 6 |
| `Avg_Spending_Per_Purchase` | Spend intensity per transaction |
| `Digital_Engagement` | Web purchases + monthly web visits |
| `Deal_Dependency` | Share of purchases that are discount-driven |
| `Preferred_Shopping_Channel` | Web / Catalog / Store (highest-volume channel) |
| `Product_Preference` | Dominant product category by spend |
| `Customer_Activity_Level` | Low / Medium / High purchase-frequency tier |

Full formulas and business rationale are in [`Feature_Dictionary.pdf`](./Feature_Dictionary.pdf).

## 🚀 Using the Pipeline

```python
import pandas as pd
from preprocessing_pipeline import CustomerSegmentationPreprocessor

df = pd.read_csv("customer_personality_cleaned.csv")

pipeline = CustomerSegmentationPreprocessor()
ml_ready_df = pipeline.fit_transform_df(df)      # encoded + transformed + scaled DataFrame

# Persist and reuse on a future data pull
pipeline.save("fitted_preprocessor.joblib")
pipeline2 = CustomerSegmentationPreprocessor.load("fitted_preprocessor.joblib")
X_new = pipeline2.transform_df(df_future)
```

## ✅ Validation Summary

| Check | Result |
|---|---|
| Missing values | 0 |
| Duplicate rows / IDs | 0 |
| Non-numeric columns remaining | 0 |
| Row count preserved | 2,237 → 2,237 |
| Feature scaling (mean ≈ 0, std ≈ 1) | Confirmed |

Full detail in [`Final_Validation_Report.pdf`](./Final_Validation_Report.pdf).

## 🧰 Requirements

```
pandas
numpy
scikit-learn
scipy
joblib
```

## 📄 License

For educational / internship submission purposes.
