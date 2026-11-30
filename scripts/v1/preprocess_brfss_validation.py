
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "brfss" / "LLCP2025.XPT"
OUTPUT = Path(__file__).resolve().parent / "results_validation"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

NUMERIC = [
    "_AGE80", "_BMI5", "PHYSHLTH", "MENTHLTH"
]

CATEGORICAL = [
    "SEXVAR", "GENHLTH", "EXERANY2", "SMOKE100",
    "BPHIGH6", "TOLDHI3", "EDUCA", "INCOME3"
]

FEATURES = NUMERIC + CATEGORICAL
TARGET = "DIABETE4"

# Keep state and survey weights as metadata, not model features.
COLUMNS = FEATURES + [TARGET, "_STATE", "_LLCPWT"]

print("Loading BRFSS 2025...")
df = pd.read_sas(DATA_PATH, format="xport")
df = df[COLUMNS].copy()

print("Original records:", len(df))

# Binary target: diagnosed diabetes vs no diabetes.
df = df[df[TARGET].isin([1.0, 3.0])].copy()
df["target"] = (df[TARGET] == 1.0).astype(np.int64)

# BRFSS special-value handling.
df["_BMI5"] = df["_BMI5"] / 100.0

for col in ["PHYSHLTH", "MENTHLTH"]:
    df[col] = df[col].replace({
        88.0: 0.0,
        77.0: np.nan,
        99.0: np.nan
    })

invalid_codes = {
    "GENHLTH": [7, 9],
    "EXERANY2": [7, 9],
    "SMOKE100": [7, 9],
    "BPHIGH6": [7, 9],
    "TOLDHI3": [7, 9],
    "EDUCA": [9],
    "INCOME3": [77, 99],
}

for col, codes in invalid_codes.items():
    df[col] = df[col].replace(codes, np.nan)

# Convert categorical codes to strings, preserving missing values.
for col in CATEGORICAL:
    df[col] = df[col].map(
        lambda value: str(int(value)) if pd.notna(value) else np.nan
    )

X = df[FEATURES]
y = df["target"].to_numpy()
states = df["_STATE"].to_numpy()
weights = df["_LLCPWT"].to_numpy()

indices = np.arange(len(df))

development_idx, test_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

# Split the remaining 80% into 70% training and 10% validation.
# 0.125 * 0.80 = 0.10 of the eligible dataset.
train_idx, val_idx = train_test_split(
    development_idx,
    test_size=0.125,
    random_state=SEED,
    stratify=y[development_idx]
)

assert len(np.intersect1d(train_idx, val_idx)) == 0
assert len(np.intersect1d(train_idx, test_idx)) == 0
assert len(np.intersect1d(val_idx, test_idx)) == 0
assert len(train_idx) + len(val_idx) + len(test_idx) == len(df)

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, NUMERIC),
    ("categorical", categorical_pipeline, CATEGORICAL)
], sparse_threshold=0)

X_train = preprocessor.fit_transform(X.iloc[train_idx])
X_val = preprocessor.transform(X.iloc[val_idx])
X_test = preprocessor.transform(X.iloc[test_idx])

X_train = np.asarray(X_train, dtype=np.float32)
X_val = np.asarray(X_val, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)

y_train = y[train_idx]
y_val = y[val_idx]
y_test = y[test_idx]

assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()
assert np.isfinite(X_test).all()

np.savez_compressed(
    OUTPUT / "brfss_processed.npz",
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test,
    state_train=states[train_idx],
    state_val=states[val_idx],
    state_test=states[test_idx],
    weight_train=weights[train_idx],
    weight_val=weights[val_idx],
    weight_test=weights[test_idx],
)

joblib.dump(preprocessor, OUTPUT / "preprocessor.joblib")

metadata = {
    "dataset": "BRFSS 2025",
    "seed": SEED,
    "target": TARGET,
    "positive_code": 1,
    "negative_code": 3,
    "numeric_features": NUMERIC,
    "categorical_features": CATEGORICAL,
    "eligible_records": int(len(df)),
    "train_records": int(len(y_train)),
    "val_records": int(len(y_val)),
    "test_records": int(len(y_test)),
    "input_dimension": int(X_train.shape[1]),
    "train_positive": int(y_train.sum()),
    "val_positive": int(y_val.sum()),
    "test_positive": int(y_test.sum()),
    "split_ratios": {"train": 0.70, "validation": 0.10, "test": 0.20},
    "preprocessing_fit_on": "train_only",
    "split_method": "stratified_random_respondent_level",
    "feature_names": preprocessor.get_feature_names_out().tolist(),
}

with open(OUTPUT / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("\nPREPROCESSING COMPLETED")
print("Eligible records:", len(df))
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)
print("Training diabetes cases:", int(y_train.sum()))
print("Validation diabetes cases:", int(y_val.sum()))
print("Testing diabetes cases:", int(y_test.sum()))
print("Input dimension:", X_train.shape[1])
print("Results saved to:", OUTPUT)
