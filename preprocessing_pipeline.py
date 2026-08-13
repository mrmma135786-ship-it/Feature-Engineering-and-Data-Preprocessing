"""
preprocessing_pipeline.py
==========================
Reusable Feature Engineering & Preprocessing Pipeline
Customer Personality Segmentation Project — Module 5

Author: Data Science Intern
Purpose:
    Transform a cleaned customer dataset (same schema as the classic
    "Customer Personality Analysis" dataset) into a machine-learning-ready
    dataset for clustering / segmentation.

The pipeline is a single class, `CustomerSegmentationPreprocessor`, built in
the familiar scikit-learn `fit` / `transform` style so it can be reused on
any future extract that shares the same raw column schema:

    ID, Year_Birth, Education, Marital_Status, Income, Kidhome, Teenhome,
    Dt_Customer, Recency, MntWines, MntFruits, MntMeatProducts,
    MntFishProducts, MntSweetProducts, MntGoldProds, NumDealsPurchases,
    NumWebPurchases, NumCatalogPurchases, NumStorePurchases,
    NumWebVisitsMonth, AcceptedCmp1..5, Complain, Response
    (Z_CostContact / Z_Revenue and any pre-existing Age/Enrollment_* helper
    columns are tolerated but ignored/dropped.)

Pipeline stages (Tasks 1-5, orchestrated by `fit`/`transform`):
    1. Missing value handling
    2. Behavioural feature creation      (13 engineered features)
    3. Categorical encoding              (Ordinal + One-Hot)
    4. Skewness correction               (sqrt / log1p on selected columns)
    5. Feature selection                 (drop IDs / redundant raw columns)
    6. Scaling                           (StandardScaler)

Usage
-----
    from preprocessing_pipeline import CustomerSegmentationPreprocessor

    pre = CustomerSegmentationPreprocessor()
    X_ml_ready = pre.fit_transform(df_raw)          # numpy array, ready for KMeans etc.
    X_ml_ready_df = pre.fit_transform_df(df_raw)    # same, as a labelled DataFrame

    # Persist for reuse in production / another notebook
    pre.save('fitted_preprocessor.joblib')
    pre2 = CustomerSegmentationPreprocessor.load('fitted_preprocessor.joblib')
    X_new = pre2.transform_df(df_future)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
import joblib


# --------------------------------------------------------------------------- #
# Column-schema constants
# --------------------------------------------------------------------------- #
MNT_COLS = [
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
]
PURCHASE_COLS = [
    "NumDealsPurchases", "NumWebPurchases",
    "NumCatalogPurchases", "NumStorePurchases",
]
CHANNEL_COLS = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
CAMPAIGN_COLS = [
    "AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3",
    "AcceptedCmp4", "AcceptedCmp5", "Response",
]

# Columns that only exist to build engineered features and are dropped once
# their engineered counterpart has been created (Task 3: feature selection).
RAW_COLS_TO_DROP = (
    ["ID", "Year_Birth", "Dt_Customer", "Kidhome", "Teenhome"]
    + MNT_COLS
    + PURCHASE_COLS
    + ["NumWebVisitsMonth"]
    + CAMPAIGN_COLS
    + ["Z_CostContact", "Z_Revenue"]
    # tolerate pre-existing helper columns from an earlier cleaning step
    + ["Enrollment_Year", "Enrollment_Month", "Age"]
)

# Ordinal category orders (low -> high)
EDUCATION_ORDER = ["Undergraduate", "2N Cycle", "Graduation", "Master", "Phd"]
ACTIVITY_ORDER = ["Low", "Medium", "High"]

# Numeric columns whose skew we correct, and with which transform
# (chosen empirically in the accompanying notebook — see Task 4)
SKEW_TRANSFORMS = {
    "Total_Spending": "sqrt",
    "Avg_Spending_Per_Purchase": "log1p",
    "Deal_Dependency": "sqrt",
    "Digital_Engagement": "sqrt",
}

# Final numeric (continuous/count) columns fed into scaling
NUMERIC_FEATURES = [
    "Customer_Age", "Income", "Total_Children", "Family_Size",
    "Customer_Tenure", "Recency", "Total_Spending", "Total_Purchases",
    "Avg_Spending_Per_Purchase", "Total_Campaign_Acceptance",
    "Deal_Dependency", "Digital_Engagement", "Complain",
]
ORDINAL_FEATURES = ["Education", "Customer_Activity_Level"]
ONEHOT_FEATURES = ["Marital_Status", "Preferred_Shopping_Channel", "Product_Preference"]


class CustomerSegmentationPreprocessor:
    """End-to-end, reusable preprocessing pipeline for customer segmentation."""

    def __init__(self, activity_quantiles=(0.33, 0.66), reference_date=None):
        """
        Parameters
        ----------
        activity_quantiles : tuple(float, float)
            Quantile cut points used to bucket Total_Purchases into
            Low / Medium / High Customer_Activity_Level.
        reference_date : str or pd.Timestamp or None
            "Snapshot" date used to compute Customer_Age and Customer_Tenure.
            If None (default), the pipeline uses (max(Dt_Customer) + 1 day)
            *from the data it is fit on* — the standard approach for
            historical / RFM-style analysis. Pass an explicit date to force
            consistent aging when scoring new data against an older fit.
        """
        self.activity_quantiles = activity_quantiles
        self._reference_date_param = reference_date

        # fitted state
        self.reference_date_ = None
        self.income_median_ = None
        self.activity_bins_ = None
        self.ordinal_encoder_ = None
        self.onehot_encoder_ = None
        self.scaler_ = None
        self.feature_names_out_ = None
        self.is_fitted_ = False

    # ------------------------------------------------------------------ #
    # Stage 1: missing values
    # ------------------------------------------------------------------ #
    def _handle_missing(self, df: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        df = df.copy()
        if fitting:
            self.income_median_ = df["Income"].median()
        df["Income"] = df["Income"].fillna(self.income_median_)
        for col in ["Education", "Marital_Status"]:
            if df[col].isnull().any():
                mode_val = df[col].mode(dropna=True)
                fill_val = mode_val.iloc[0] if len(mode_val) else "Unknown"
                df[col] = df[col].fillna(fill_val)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median(numeric_only=True))
        return df

    # ------------------------------------------------------------------ #
    # Stage 2: behavioural feature creation (Task 1 — 13 features)
    # ------------------------------------------------------------------ #
    def _create_features(self, df: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        df = df.copy()
        df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"])

        if fitting:
            if self._reference_date_param is not None:
                self.reference_date_ = pd.Timestamp(self._reference_date_param)
            else:
                self.reference_date_ = df["Dt_Customer"].max() + pd.Timedelta(days=1)

        ref = self.reference_date_

        df["Customer_Age"] = ref.year - df["Year_Birth"]
        df["Customer_Tenure"] = (ref - df["Dt_Customer"]).dt.days
        df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
        df["Family_Size"] = df["Total_Children"] + np.where(df["Marital_Status"] == "Married", 2, 1)
        df["Total_Spending"] = df[MNT_COLS].sum(axis=1)
        df["Total_Purchases"] = df[PURCHASE_COLS].sum(axis=1)
        df["Total_Campaign_Acceptance"] = df[CAMPAIGN_COLS].sum(axis=1)
        df["Avg_Spending_Per_Purchase"] = np.where(
            df["Total_Purchases"] > 0, df["Total_Spending"] / df["Total_Purchases"], 0
        )
        df["Digital_Engagement"] = df["NumWebPurchases"] + df["NumWebVisitsMonth"]
        df["Deal_Dependency"] = np.where(
            df["Total_Purchases"] > 0, df["NumDealsPurchases"] / df["Total_Purchases"], 0
        )
        df["Preferred_Shopping_Channel"] = df[CHANNEL_COLS].idxmax(axis=1).map({
            "NumWebPurchases": "Web", "NumCatalogPurchases": "Catalog", "NumStorePurchases": "Store",
        })
        df["Product_Preference"] = df[MNT_COLS].idxmax(axis=1).map({
            "MntWines": "Wines", "MntFruits": "Fruits", "MntMeatProducts": "Meat",
            "MntFishProducts": "Fish", "MntSweetProducts": "Sweets", "MntGoldProds": "Gold",
        })

        if fitting:
            q_lo, q_hi = df["Total_Purchases"].quantile(list(self.activity_quantiles))
            self.activity_bins_ = (q_lo, q_hi)
        q_lo, q_hi = self.activity_bins_

        def _bucket(x):
            if x <= q_lo:
                return "Low"
            elif x <= q_hi:
                return "Medium"
            return "High"

        df["Customer_Activity_Level"] = df["Total_Purchases"].apply(_bucket)
        return df

    # ------------------------------------------------------------------ #
    # Stage 3: skewness correction (Task 4)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _correct_skew(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, method in SKEW_TRANSFORMS.items():
            if method == "sqrt":
                df[col] = np.sqrt(df[col].clip(lower=0))
            elif method == "log1p":
                df[col] = np.log1p(df[col].clip(lower=0))
        return df

    # ------------------------------------------------------------------ #
    # Stage 4: feature selection (Task 3)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _select_features(df: pd.DataFrame) -> pd.DataFrame:
        drop_cols = [c for c in RAW_COLS_TO_DROP if c in df.columns]
        return df.drop(columns=drop_cols)

    # ------------------------------------------------------------------ #
    # Stage 5: encoding (Task 2)
    # ------------------------------------------------------------------ #
    def _encode(self, df: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        df = df.copy()

        if fitting:
            self.ordinal_encoder_ = OrdinalEncoder(
                categories=[EDUCATION_ORDER, ACTIVITY_ORDER],
                handle_unknown="use_encoded_value", unknown_value=-1,
            )
            self.ordinal_encoder_.fit(df[ORDINAL_FEATURES])

        ord_encoded = self.ordinal_encoder_.transform(df[ORDINAL_FEATURES])
        df["Education_Encoded"] = ord_encoded[:, 0]
        df["Activity_Level_Encoded"] = ord_encoded[:, 1]
        df = df.drop(columns=ORDINAL_FEATURES)

        if fitting:
            self.onehot_encoder_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            self.onehot_encoder_.fit(df[ONEHOT_FEATURES])

        oh_array = self.onehot_encoder_.transform(df[ONEHOT_FEATURES])
        oh_cols = self.onehot_encoder_.get_feature_names_out(ONEHOT_FEATURES)
        oh_df = pd.DataFrame(oh_array, columns=oh_cols, index=df.index)

        df = df.drop(columns=ONEHOT_FEATURES)
        df = pd.concat([df, oh_df], axis=1)
        return df

    # ------------------------------------------------------------------ #
    # Stage 6: scaling (Task 5)
    # ------------------------------------------------------------------ #
    def _scale(self, df: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        df = df.copy()
        if fitting:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(df)
            self.feature_names_out_ = list(df.columns)
        scaled = self.scaler_.transform(df[self.feature_names_out_])
        return pd.DataFrame(scaled, columns=self.feature_names_out_, index=df.index)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def fit(self, df: pd.DataFrame) -> "CustomerSegmentationPreprocessor":
        self.fit_transform_df(df)
        return self

    def fit_transform_df(self, df: pd.DataFrame) -> pd.DataFrame:
        out = self._handle_missing(df, fitting=True)
        out = self._create_features(out, fitting=True)
        self.engineered_df_ = out.copy()          # Task 1 deliverable snapshot
        out = self._select_features(out)
        out = self._correct_skew(out)
        out = self._encode(out, fitting=True)
        out = self._scale(out, fitting=True)
        self.is_fitted_ = True
        return out

    def transform_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("Preprocessor is not fitted. Call fit() or fit_transform_df() first.")
        out = self._handle_missing(df, fitting=False)
        out = self._create_features(out, fitting=False)
        out = self._select_features(out)
        out = self._correct_skew(out)
        out = self._encode(out, fitting=False)
        out = self._scale(out, fitting=False)
        return out

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit_transform_df(df).values

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.transform_df(df).values

    def get_engineered_dataset(self) -> pd.DataFrame:
        """Return the human-readable dataset with all 13 engineered features
        (Task 1 deliverable), before encoding/scaling."""
        if not self.is_fitted_:
            raise RuntimeError("Call fit_transform_df() first.")
        return self.engineered_df_.copy()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "CustomerSegmentationPreprocessor":
        return joblib.load(path)


# --------------------------------------------------------------------------- #
# Command-line usage: run this file directly to process a CSV end-to-end
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys

    in_path = sys.argv[1] if len(sys.argv) > 1 else "data/customer_personality_cleaned.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "customer_personality_ml_ready.csv"

    raw = pd.read_csv(in_path)
    pre = CustomerSegmentationPreprocessor()
    ml_ready = pre.fit_transform_df(raw)
    ml_ready.to_csv(out_path, index=False)
    print(f"Processed {len(raw)} rows -> {ml_ready.shape[1]} ML-ready features.")
    print(f"Saved to: {out_path}")
