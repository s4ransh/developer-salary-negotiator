"""
train_model.py
──────────────
Cleans the Glassdoor salary data, trains a GradientBoosting pipeline
with a ColumnTransformer preprocessor, then saves the full pipeline
as models/salary_equity_pipeline.pkl.

Run:
    python train_model.py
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

# ── project root on path ──────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from src.data_preprocessing import (
    CAT_FEATURES,
    NUM_FEATURES,
    SKILL_FEATURES,
    build_feature_matrix,
    load_and_clean,
)

# ── 1. Load & clean ───────────────────────────────────────────────────────────
DATA_PATHS = [
    "data/raw_survey_data.csv",   # salary_data_cleaned
    "data/eda_data.csv",          # eda_data (same schema)
]

print("[*] Loading and cleaning data ...")
dfs = []
for p in DATA_PATHS:
    if os.path.exists(p):
        dfs.append(load_and_clean(p))
        print(f"    OK  {p}")

df = pd.concat(dfs, ignore_index=True).drop_duplicates()
print(f"    Total rows after cleaning: {len(df):,}\n")

# ── 2. Build feature matrix ───────────────────────────────────────────────────
X, y = build_feature_matrix(df)
print(f"[*] Features : {X.shape[1]}   |   Samples : {len(X):,}")
print(f"    Target range: ${y.min():.1f}K - ${y.max():.1f}K\n")

# ── 3. Save percentile reference for app ─────────────────────────────────────
meta = {
    "p25": float(np.percentile(y, 25)),
    "p50": float(np.percentile(y, 50)),
    "p75": float(np.percentile(y, 75)),
}
os.makedirs("models", exist_ok=True)
joblib.dump(meta, "models/salary_meta.pkl")
print(f"[*] Market percentiles (K): p25={meta['p25']:.1f}  p50={meta['p50']:.1f}  p75={meta['p75']:.1f}\n")

# ── 4. Preprocessor ───────────────────────────────────────────────────────────
preprocessor = ColumnTransformer(
    transformers=[
        ("num",  StandardScaler(),                         NUM_FEATURES),
        ("cat",  OneHotEncoder(handle_unknown="ignore"),   CAT_FEATURES),
        ("pass", "passthrough",                             SKILL_FEATURES),
    ]
)

# ── 5. Pipeline ───────────────────────────────────────────────────────────────
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor",    GradientBoostingRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        min_samples_leaf=10,
        random_state=42,
    )),
])

# ── 6. Train / evaluate ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("[*] Training GradientBoostingRegressor ...")
pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)
mae  = mean_absolute_error(y_test, preds)
r2   = r2_score(y_test, preds)
print(f"    MAE  : ${mae:.2f}K")
print(f"    R²   : {r2:.4f}\n")

# ── 7. Feature importances (top 10) ──────────────────────────────────────────
onehot_cols = list(
    pipeline.named_steps["preprocessor"]
    .named_transformers_["cat"]
    .get_feature_names_out(CAT_FEATURES)
)
all_feature_names = NUM_FEATURES + onehot_cols + SKILL_FEATURES
importances = pd.Series(
    pipeline.named_steps["regressor"].feature_importances_,
    index=all_feature_names,
).sort_values(ascending=False)

print("[*] Top-10 Feature Importances:")
print(importances.head(10).to_string())
print()

# ── 8. Export ─────────────────────────────────────────────────────────────────
joblib.dump(pipeline, "models/salary_equity_pipeline.pkl")
# Also save feature name list for the app
joblib.dump({"all_features": all_feature_names}, "models/feature_names.pkl")

print("[OK] Pipeline saved to models/salary_equity_pipeline.pkl")
print("[OK] Metadata saved to models/salary_meta.pkl")
print("[OK] Feature list saved to models/feature_names.pkl")
