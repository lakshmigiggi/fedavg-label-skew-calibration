"""Protocol v2 Section 3: external evaluation set E = BRFSS 2023 (LLCP2023.XPT), preprocessed with the
transformers fitted on the 2025 training data (results_validation/preprocessor.joblib), applied unchanged.
Eligibility and recodes are copied verbatim from preprocess_brfss_validation.py (v1). Nothing is fitted here.
Writes E_2023_processed.npz (X_E float32, y_E int64, state_E) and E_2023_prep_record.json; refuses to overwrite."""
import hashlib
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                       # .../brfss_2025/results_v2/data
BRFSS = HERE.parents[1]
XPT = Path(r'F:\Research_work2\dataset\brfss2023\LLCP2023XPT\LLCP2023.XPT')
XPT_SHA = '3d3bf8ef5195bde227828ddc4c90745b76e8b304f8f5b9a043b6d99895fd1615'   # protocol_v2.md Section 3
PRE = BRFSS / 'results_validation' / 'preprocessor.joblib'
META = BRFSS / 'results_validation' / 'metadata.json'
OUT = HERE / 'E_2023_processed.npz'
REC = HERE / 'E_2023_prep_record.json'
IST = timezone(timedelta(hours=5, minutes=30))

NUMERIC = ["_AGE80", "_BMI5", "PHYSHLTH", "MENTHLTH"]
CATEGORICAL = ["SEXVAR", "GENHLTH", "EXERANY2", "SMOKE100", "BPHIGH6", "TOLDHI3", "EDUCA", "INCOME3"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "DIABETE4"
COLUMNS = FEATURES + [TARGET, "_STATE"]
INVALID = {"GENHLTH": [7, 9], "EXERANY2": [7, 9], "SMOKE100": [7, 9], "BPHIGH6": [7, 9], "TOLDHI3": [7, 9],
           "EDUCA": [9], "INCOME3": [77, 99]}


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''):
            h.update(c)
    return h.hexdigest()


def main():
    if OUT.exists() or REC.exists():
        print('REFUSED: output exists'); return 2
    xsha = sha256(XPT)
    assert xsha == XPT_SHA, f'LLCP2023.XPT hash {xsha} != protocol {XPT_SHA}'
    parts = [ch[COLUMNS] for ch in pd.read_sas(XPT, format='xport', chunksize=100000)]
    df = pd.concat(parts, ignore_index=True)
    n_records = len(df)
    # ---- v1 recodes, verbatim ----
    df = df[df[TARGET].isin([1.0, 3.0])].copy()
    df["target"] = (df[TARGET] == 1.0).astype(np.int64)
    df["_BMI5"] = df["_BMI5"] / 100.0
    for col in ["PHYSHLTH", "MENTHLTH"]:
        df[col] = df[col].replace({88.0: 0.0, 77.0: np.nan, 99.0: np.nan})
    for col, codes in INVALID.items():
        df[col] = df[col].replace(codes, np.nan)
    for col in CATEGORICAL:
        df[col] = df[col].map(lambda value: str(int(value)) if pd.notna(value) else np.nan)
    # ---- unseen-code gate (protocol Section 3 feature check) ----
    pre = joblib.load(PRE)
    enc = pre.named_transformers_['categorical'].named_steps['encoder']
    for col, cats in zip(CATEGORICAL, enc.categories_):
        unseen = sorted(set(df[col].dropna().unique()) - set(cats.tolist()))
        assert not unseen, f'{col}: unseen codes {unseen}'
    X = np.asarray(pre.transform(df[FEATURES]), dtype=np.float32)
    meta = json.loads(META.read_text())
    assert list(pre.get_feature_names_out()) == meta['feature_names'] and X.shape[1] == meta['input_dimension'] == 38
    assert np.isfinite(X).all()
    y = df["target"].to_numpy().astype(np.int64)
    st = df["_STATE"].to_numpy()
    assert len(y) == 418492 and int(y.sum()) == 59786, (len(y), int(y.sum()))   # pre-freeze facts / protocol S3
    np.savez_compressed(OUT, X_E=X, y_E=y, state_E=st)
    rec = {'written_IST': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'), 'script_sha256': sha256(Path(__file__)),
           'source': str(XPT), 'source_sha256': xsha, 'records': n_records, 'eligible': int(len(y)),
           'preprocessor': str(PRE), 'preprocessor_sha256': sha256(PRE), 'output': str(OUT), 'output_sha256': sha256(OUT),
           'X_shape': list(X.shape), 'unseen_codes': 'none', 'fitted_on_E': False}
    REC.write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
