
"""
NHANES Diabetes Risk Screening System - Training Script

This script downloads NHANES 2017-March 2020 pre-pandemic files from CDC,
merges them by SEQN, creates a diabetes target, trains Random Forest and
XGBoost models, saves models with joblib, and prepares SHAP global importance.

Run:
    python train_nhanes_models.py
"""

from __future__ import annotations

import io
import os
import json
import warnings
from functools import reduce
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import pyreadstat
import requests
import shap

from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
FILES = [
    "P_DEMO",   # Demographics
    "P_DIQ",    # Diabetes questionnaire
    "P_GLU",    # Fasting glucose
    "P_GHB",    # HbA1c
    "P_BMX",    # Body measurements
    "P_BPXO",   # Blood pressure
    "P_TCHOL",  # Total cholesterol
    "P_HDL",    # HDL
    "P_TRIGLY", # Triglycerides / LDL
    "P_PAQ",    # Physical activity
    "P_SLQ",    # Sleep
    "P_SMQ",    # Smoking
    "P_ALQ",    # Alcohol
    "P_MCQ",    # Medical conditions
]

# Set this to True if you want glucose and HbA1c as input predictors.
# For a real screening tool, False is safer because glucose and HbA1c are
# already used to define the diabetes target.
INCLUDE_LAB_TARGET_FEATURES = False

# ------------------------------------------------------------
# TOP 5 FEATURES FOR PROTOTYPE DEMO ONLY
# ------------------------------------------------------------

TOP_6_PROTOTYPE_FEATURES = [
    "RIDAGEYR",   # Age
    "BMXWAIST",  # Waist circumference
    "MCQ300C",   # Family-history-related indicator
    "LBDHDD",    # HDL cholesterol
    "avg_sbp",    # Average systolic blood pressure
    "RIDRETH3"    # Race and ethnicity
]

RAW_FEATURE_DEFINITIONS = {
    "RIDAGEYR": {"label": "Age", "type": "number", "default": 45.0, "min": 18.0, "max": 100.0, "help": "Age in years"},
    "RIAGENDR": {"label": "Sex", "type": "select", "default": "Male", "options": ["Male", "Female"], "help": "Participant sex"},
    "RIDRETH3": {"label": "Race / Ethnicity Code", "type": "number", "default": 3.0, "min": 1.0, "max": 7.0, "help": "NHANES RIDRETH3 code"},
    "INDFMPIR": {"label": "Income-to-Poverty Ratio", "type": "number", "default": 2.0, "min": 0.0, "max": 5.0, "help": "Family income-to-poverty ratio"},
    "LBXTC": {"label": "Total Cholesterol", "type": "number", "default": 190.0, "min": 50.0, "max": 400.0, "help": "mg/dL"},
    "LBDHDD": {"label": "HDL Cholesterol", "type": "number", "default": 50.0, "min": 10.0, "max": 150.0, "help": "mg/dL"},
    "LBXTR": {"label": "Triglycerides", "type": "number", "default": 150.0, "min": 20.0, "max": 1000.0, "help": "mg/dL"},
    "LBDLDL": {"label": "LDL Cholesterol", "type": "number", "default": 110.0, "min": 20.0, "max": 300.0, "help": "mg/dL"},
    "BMXBMI": {"label": "BMI", "type": "number", "default": 28.0, "min": 10.0, "max": 70.0, "help": "Body mass index"},
    "BMXWAIST": {"label": "Waist Circumference", "type": "number", "default": 95.0, "min": 40.0, "max": 200.0, "help": "cm"},
    "avg_sbp": {"label": "Average Systolic BP", "type": "number", "default": 125.0, "min": 70.0, "max": 250.0, "help": "mmHg"},
    "avg_dbp": {"label": "Average Diastolic BP", "type": "number", "default": 80.0, "min": 40.0, "max": 150.0, "help": "mmHg"},
    "PAQ605": {"label": "Vigorous Work Activity", "type": "number", "default": 2.0, "min": 1.0, "max": 9.0, "help": "NHANES code"},
    "PAQ620": {"label": "Moderate Work Activity", "type": "number", "default": 2.0, "min": 1.0, "max": 9.0, "help": "NHANES code"},
    "PAQ635": {"label": "Walk/Bicycle Travel", "type": "number", "default": 2.0, "min": 1.0, "max": 9.0, "help": "NHANES code"},
    "PAQ650": {"label": "Vigorous Recreational Activity", "type": "number", "default": 2.0, "min": 1.0, "max": 9.0, "help": "NHANES code"},
    "PAD680": {"label": "Sedentary Minutes per Day", "type": "number", "default": 360.0, "min": 0.0, "max": 1440.0, "help": "Minutes/day"},
    "SLD012": {"label": "Sleep Hours", "type": "number", "default": 7.0, "min": 0.0, "max": 24.0, "help": "Hours"},
    "SLQ300": {"label": "Sleep Problem Code", "type": "number", "default": 2.0, "min": 1.0, "max": 9.0, "help": "NHANES code"},
    "SMQ020": {"label": "Smoked 100 Cigarettes", "type": "number", "default": 2.0, "min": 1.0, "max": 9.0, "help": "1=Yes, 2=No, 7/9 unknown"},
    "SMD641": {"label": "Cigarettes per Day", "type": "number", "default": 0.0, "min": 0.0, "max": 100.0, "help": "Current smoking intensity"},
    "SMQ040": {"label": "Current Smoking Status", "type": "number", "default": 3.0, "min": 1.0, "max": 9.0, "help": "NHANES code"},
    "ALQ111": {"label": "Ever Had Alcohol", "type": "number", "default": 1.0, "min": 1.0, "max": 9.0, "help": "NHANES code"},
    "ALQ121": {"label": "Alcohol Drinking Frequency", "type": "number", "default": 5.0, "min": 0.0, "max": 99.0, "help": "NHANES code"},
    "ALQ130": {"label": "Average Drinks", "type": "number", "default": 1.0, "min": 0.0, "max": 25.0, "help": "Drinks/day when drinking"},
    "MCQ300C": {"label": "Family History Diabetes Code", "type": "number", "default": 2.0, "min": 1.0, "max": 9.0, "help": "NHANES code"},
    "LBXGLU": {"label": "Fasting Glucose", "type": "number", "default": 100.0, "min": 40.0, "max": 400.0, "help": "mg/dL"},
    "LBXGH": {"label": "HbA1c", "type": "number", "default": 5.5, "min": 3.0, "max": 15.0, "help": "%"},
}

CANDIDATE_VARS = [
    "SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "INDFMPIR",
    "DIQ010", "DIQ160", "LBXGLU", "LBXGH",
    "LBXTC", "LBDHDD", "LBXTR", "LBDLDL",
    "BMXBMI", "BMXWAIST",
    "BPXOSY1", "BPXOSY2", "BPXOSY3",
    "BPXODI1", "BPXODI2", "BPXODI3",
    "PAQ605", "PAQ620", "PAQ635", "PAQ650", "PAD680",
    "SLD012", "SLQ300",
    "SMQ020", "SMD641", "SMQ040",
    "ALQ111", "ALQ121", "ALQ130",
    "MCQ300C",
]

CATEGORICAL_CANDIDATES = ["RIAGENDR", "RIDRETH3", "SMQ020", "SMQ040", "ALQ111", "ALQ121", "MCQ300C"]
NUMERIC_FORCE = ["PAD680", "SLD012", "SMD641", "ALQ130", "INDFMPIR", "LBXTC", "LBDHDD", "LBXTR", "LBDLDL", "BMXBMI", "BMXWAIST", "avg_sbp", "avg_dbp"]


def read_nhanes_xpt(file_code: str) -> pd.DataFrame:
    url = f"{BASE_URL}{file_code}.XPT"
    print(f"Downloading {file_code}...")
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    df, _ = pyreadstat.read_xport(io.BytesIO(response.content))
    df.columns = [c.upper() for c in df.columns]
    if "SEQN" not in df.columns:
        raise ValueError(f"SEQN column not found in {file_code}")
    return df


def load_nhanes() -> pd.DataFrame:
    tables = {}
    for file_code in FILES:
        try:
            tables[file_code] = read_nhanes_xpt(file_code)
        except Exception as exc:
            print(f"WARNING: failed to download/read {file_code}: {exc}")

    if not tables:
        raise RuntimeError("No NHANES tables were downloaded. Check your internet connection.")

    merged = reduce(
        lambda left, right: pd.merge(left, right, on="SEQN", how="outer"),
        tables.values()
    )
    available = [v for v in CANDIDATE_VARS if v in merged.columns]
    return merged[available].copy()


def build_diabetes_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()

    # Adult participants only
    df = df[df["RIDAGEYR"].notna() & (df["RIDAGEYR"] >= 18)].copy()

    # Average available blood pressure readings
    sbp_cols = [c for c in ["BPXOSY1", "BPXOSY2", "BPXOSY3"] if c in df.columns]
    dbp_cols = [c for c in ["BPXODI1", "BPXODI2", "BPXODI3"] if c in df.columns]
    df["avg_sbp"] = df[sbp_cols].mean(axis=1, skipna=True) if sbp_cols else np.nan
    df["avg_dbp"] = df[dbp_cols].mean(axis=1, skipna=True) if dbp_cols else np.nan

    # Create target from diagnosis, fasting glucose and HbA1c.
    # NOTEBOOK-MATCHED LOGIC:
    # The dissertation notebook uses diagnosed_diabetes = 1 if DIQ010 == 1, else 0.
    # Therefore, the non-diabetic condition is based on diagnosed_diabetes == 0,
    # together with normal glucose and normal HbA1c.
    diagnosed_diabetes = np.where(df["DIQ010"] == 1, 1, 0) if "DIQ010" in df.columns else 0

    high_glucose = df["LBXGLU"].notna() & (df["LBXGLU"] >= 126) if "LBXGLU" in df.columns else False
    high_hba1c = df["LBXGH"].notna() & (df["LBXGH"] >= 6.5) if "LBXGH" in df.columns else False

    normal_glucose = df["LBXGLU"].notna() & (df["LBXGLU"] < 100) if "LBXGLU" in df.columns else False
    normal_hba1c = df["LBXGH"].notna() & (df["LBXGH"] < 5.7) if "LBXGH" in df.columns else False

    conditions_yes = (diagnosed_diabetes == 1) | high_glucose | high_hba1c
    conditions_no = (diagnosed_diabetes == 0) & normal_glucose & normal_hba1c

    df["diabetes_target"] = np.select([conditions_yes, conditions_no], [1, 0], default=np.nan)
    df = df[df["diabetes_target"].notna()].copy()
    df["diabetes_target"] = df["diabetes_target"].astype(int)

    # Drop raw BP readings and target creation fields not used as predictors.
    drop_cols = ["SEQN", "DIQ010", "DIQ160", "BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3"]
    if not INCLUDE_LAB_TARGET_FEATURES:
        drop_cols += ["LBXGLU", "LBXGH"]

    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Replace NHANES refused / don't know style values in questionnaire features.
    # Avoid broad replacement before target construction to prevent damaging lab values.
    special_missing = {7, 9, 77, 99, 777, 999, 7777, 9999}
    for col in df.columns:
        if col != "diabetes_target" and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].replace(list(special_missing), np.nan)

    # Keep columns with <= 30% missingness, matching the dissertation notebook.
    missing_prop = df.isna().mean()
    keep_cols = missing_prop[missing_prop <= 0.30].index.tolist()
    if "diabetes_target" not in keep_cols:
        keep_cols.append("diabetes_target")
    df = df[keep_cols].copy()

    # Recode sex to readable category
    if "RIAGENDR" in df.columns:
        df["RIAGENDR"] = df["RIAGENDR"].map({1: "Male", 2: "Female"})

    # Convert selected variables to categorical if they survived missingness filtering.
    for col in CATEGORICAL_CANDIDATES:
        if col in df.columns:
            df[col] = df[col].astype("category")

    for col in NUMERIC_FORCE:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def make_one_hot_encoder():
    """Return OneHotEncoder compatible with old and new sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def train_and_save(df_model: pd.DataFrame) -> None:
    output_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(output_dir, exist_ok=True)

    # X = df_model.drop(columns=["diabetes_target"]).copy()
    # y = df_model["diabetes_target"].copy()

    # numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    # categorical_features = X.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()

    
    # ------------------------------------------------------------
# Use only top 5 variables for the prototype
# ------------------------------------------------------------

    available_top5 = [col for col in TOP_6_PROTOTYPE_FEATURES if col in df_model.columns]

    missing_top6 = [col for col in TOP_6_PROTOTYPE_FEATURES if col not in df_model.columns]
    if missing_top6:
        raise ValueError(f"These top 6 features are missing from the dataset: {missing_top6}")

    X = df_model[TOP_6_PROTOTYPE_FEATURES].copy()
    y = df_model["diabetes_target"].copy()

    # Treat MCQ300C as categorical and the rest as numeric
    numeric_features = [
        "RIDAGEYR",
        "BMXWAIST",
        "LBDHDD",
        "avg_sbp"
    ]

    categorical_features = [
        "MCQ300C"
    ]
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder())
    ])

    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Notebook-matched behaviour: convert processed matrices to dense arrays before SMOTE/model training.
    X_train_processed = X_train_processed.toarray() if hasattr(X_train_processed, "toarray") else X_train_processed
    X_test_processed = X_test_processed.toarray() if hasattr(X_test_processed, "toarray") else X_test_processed

    processed_feature_names = preprocessor.get_feature_names_out().tolist()

    # Balance training data with SMOTE
    minority_count = int(y_train.value_counts().min())
    k_neighbors = max(1, min(5, minority_count - 1))
    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_processed, y_train)

    rf_model = RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1, class_weight=None
    )
    rf_model.fit(X_train_smote, y_train_smote)

    xgb_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_smote, y_train_smote)

    log_model = LogisticRegression(max_iter=2000, random_state=42)
    log_model.fit(X_train_smote, y_train_smote)

    models = {
        "random_forest": rf_model,
        "xgboost": xgb_model,
        "logistic_regression": log_model,
    }

    metrics = []
    for name, model in models.items():
        probs = model.predict_proba(X_test_processed)[:, 1]
        preds = (probs >= 0.5).astype(int)
        metrics.append({
            "model": name,
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "auc": float(roc_auc_score(y_test, probs)),
        })

    # Global SHAP importance on a sample of test data for tree models
    X_test_df = pd.DataFrame(X_test_processed, columns=processed_feature_names)
    shap_sample = X_test_df.sample(n=min(250, len(X_test_df)), random_state=42)

    global_importance = {}
    for model_name in ["random_forest", "xgboost"]:
        explainer = shap.TreeExplainer(models[model_name])
        shap_values = explainer.shap_values(shap_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        if hasattr(shap_values, "values"):
            shap_values = shap_values.values
        if len(np.asarray(shap_values).shape) == 3:
            shap_values = np.asarray(shap_values)[:, :, 1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        global_importance[model_name] = dict(zip(processed_feature_names, mean_abs.tolist()))

    # Feature schema for UI/API
    schema = {}
    for col in X.columns.tolist():
        definition = RAW_FEATURE_DEFINITIONS.get(col, {"label": col, "type": "number", "default": 0.0})
        schema[col] = definition

    joblib.dump(preprocessor, os.path.join(output_dir, "preprocessor.joblib"))
    joblib.dump(processed_feature_names, os.path.join(output_dir, "processed_feature_names.joblib"))
    joblib.dump(X.columns.tolist(), os.path.join(output_dir, "raw_feature_names.joblib"))
    joblib.dump(models["random_forest"], os.path.join(output_dir, "random_forest_model.joblib"))
    joblib.dump(models["xgboost"], os.path.join(output_dir, "xgboost_model.joblib"))
    joblib.dump(models["logistic_regression"], os.path.join(output_dir, "logistic_regression_model.joblib"))
    joblib.dump(global_importance, os.path.join(output_dir, "global_shap_importance.joblib"))
    joblib.dump(schema, os.path.join(output_dir, "feature_schema.joblib"))

    df_model.to_csv(os.path.join(output_dir, "nhanes_model_dataset.csv"), index=False)
    pd.DataFrame(metrics).to_csv(os.path.join(output_dir, "model_metrics.csv"), index=False)

    metadata = {
        "source": "NHANES 2017-March 2020 Pre-pandemic",
        "n_rows_model_dataset": int(df_model.shape[0]),
        "n_features_raw": int(len(X.columns)),
        "raw_features": X.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "processed_feature_count": int(len(processed_feature_names)),
        "target_definition": "Diabetes = doctor diagnosis OR fasting glucose >=126 mg/dL OR HbA1c >=6.5%. Non-diabetes = no diagnosis AND glucose <100 AND HbA1c <5.7. Ambiguous/prediabetes removed.",
        "include_lab_target_features": INCLUDE_LAB_TARGET_FEATURES,
        "notebook_alignment": "Top-6 prototype version based on the strongest SHAP predictors. The full dissertation model uses the wider feature set.",
        "prototype_type": "Top 6 feature prototype",
        "top_6_features": TOP_6_PROTOTYPE_FEATURES,
        "metrics": metrics,
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nTraining complete.")
    print(f"Saved artefacts to: {output_dir}")
    print(pd.DataFrame(metrics).sort_values("auc", ascending=False))


def main() -> None:
    print("Loading NHANES data...")
    raw = load_nhanes()
    print("Raw merged subset shape:", raw.shape)

    print("Building diabetes modelling dataset...")
    df_model = build_diabetes_dataset(raw)
    print("Model dataset shape:", df_model.shape)
    print("Target counts:")
    print(df_model["diabetes_target"].value_counts())

    train_and_save(df_model)


if __name__ == "__main__":
    main()
