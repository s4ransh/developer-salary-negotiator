"""
train_india_model.py
────────────────────
Cleans the Indian job market dataset, trains a GradientBoosting pipeline
for salary prediction in INR (Lakhs Per Annum), and saves the pipeline.

Run:
    python train_india_model.py
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(__file__))

from src.india_preprocessing import (
    INDIA_CAT_FEATURES,
    INDIA_NUM_FEATURES,
    INDIA_SKILL_FEATURES,
    build_india_feature_matrix,
    load_and_clean_india,
)

DATA_PATH = "data/indian-job-market-dataset-2025.xlsx"

print("[*] Loading and cleaning Indian job market data ...")
df = load_and_clean_india(DATA_PATH)
print(f"    Rows after cleaning: {len(df):,}")

X, y = build_india_feature_matrix(df)
print(f"[*] Features : {X.shape[1]}   |   Samples : {len(X):,}")
print(f"    Target range: {y.min():.1f} LPA - {y.max():.1f} LPA\n")

# Percentile reference
meta = {
    "p25": float(np.percentile(y, 25)),
    "p50": float(np.percentile(y, 50)),
    "p75": float(np.percentile(y, 75)),
}
os.makedirs("models", exist_ok=True)
joblib.dump(meta, "models/india_salary_meta.pkl")
print(f"[*] Market percentiles (LPA): p25={meta['p25']:.1f}  p50={meta['p50']:.1f}  p75={meta['p75']:.1f}\n")

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("num",  StandardScaler(),                       INDIA_NUM_FEATURES),
        ("cat",  OneHotEncoder(handle_unknown="ignore"), INDIA_CAT_FEATURES),
        ("pass", "passthrough",                          INDIA_SKILL_FEATURES),
    ]
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor",    GradientBoostingRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        min_samples_leaf=15,
        random_state=42,
    )),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("[*] Training GradientBoostingRegressor (India) ...")
pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)
mae = mean_absolute_error(y_test, preds)
r2  = r2_score(y_test, preds)
print(f"    MAE  : {mae:.2f} LPA")
print(f"    R2   : {r2:.4f}\n")

# Feature importances
onehot_cols = list(
    pipeline.named_steps["preprocessor"]
    .named_transformers_["cat"]
    .get_feature_names_out(INDIA_CAT_FEATURES)
)
all_feature_names = INDIA_NUM_FEATURES + onehot_cols + INDIA_SKILL_FEATURES
importances = pd.Series(
    pipeline.named_steps["regressor"].feature_importances_,
    index=all_feature_names,
).sort_values(ascending=False)

print("[*] Top-10 Feature Importances (India):")
print(importances.head(10).to_string())
print()

joblib.dump(pipeline, "models/india_salary_pipeline.pkl")
joblib.dump({"all_features": all_feature_names}, "models/india_feature_names.pkl")

print("[OK] Pipeline saved to models/india_salary_pipeline.pkl")
print("[OK] Metadata saved to models/india_salary_meta.pkl")
print("[OK] Feature list saved to models/india_feature_names.pkl")
