"""Protocol v4: decode age, BMI, sex and income from the processed features, and the v4 grouping rules.

Source variables (preprocess_brfss_validation.py, v1; E prepared with the same fitted transformer, results_v2/data/prep_E_2023.py):
  _AGE80  numeric column 0: median-imputed (median 59), then StandardScaler. Decoded age = x * scale + mean; integer
          years 18..80, 80 = 80 or older (BRFSS top code).
  _BMI5   numeric column 1: _BMI5 / 100, median-imputed (27.37), then StandardScaler. Decoded BMI rounded to 0.01.
          Missing BMI was imputed to 27.37 before scaling, so imputed rows are indistinguishable from a reported 27.37.
  SEXVAR  one-hot categorical__SEXVAR_1 (male) / _2 (female); most-frequent imputation ('2').
  INCOME3 one-hot categorical__INCOME3_<code>, codes 1..11 (1 <$10k ... 11 >=$200k); 77/99 and missing were imputed to
          the most frequent code ('7') before encoding, so imputed rows are indistinguishable from code 7.
The scaler parameters and the one-hot layout are read from preprocessor.joblib and metadata.json (never typed in).
Labels are never read here.

Grouping rules (training split only; counts of rows, no outcome) - protocol v4.1 Sections 4 and 7, clarifications 1-3:
  age5:   five contiguous groups of integer age minimising the largest deviation from N/5 (exhaustive search over cut
          points); on the real training split 18-36, 37-52, 53-64, 65-74, 75-80+.
  age3:   bands 18-44, 45-64, 65-80+ (exact on the encoded integer ages).
  bmi2:   0 = below the training-split median, 1 = at or above it; the median equals the value imputed for missing BMI
          (27.37 on the real data), so every imputed BMI is in the upper half (as written; no raw-file flags).
  income3: three contiguous groups of income codes minimising the largest deviation from N/3; on the real training
          split 1-6 / 7 / 8-11. The group containing the imputed code is labelled "... or missing" (group_labels).
  sex:    1 male, 2 female.
"""
import itertools
import json

import numpy as np

AGE3_BANDS = ((18, 44), (45, 64), (65, 80))


class Decoder:
    def __init__(self, preprocessor_path, metadata_path):
        import joblib
        pre = joblib.load(preprocessor_path)
        meta = json.loads(open(metadata_path, encoding='utf-8').read())
        self.fn = meta['feature_names']
        num = meta['numeric_features']
        sc = pre.named_transformers_['numeric'].named_steps['scaler']
        imp = pre.named_transformers_['numeric'].named_steps['imputer']
        self.age_col, self.bmi_col = self.fn.index('numeric___AGE80'), self.fn.index('numeric___BMI5')
        ia, ib = num.index('_AGE80'), num.index('_BMI5')
        self.age_mean, self.age_scale = float(sc.mean_[ia]), float(sc.scale_[ia])
        self.bmi_mean, self.bmi_scale = float(sc.mean_[ib]), float(sc.scale_[ib])
        self.bmi_impute = float(imp.statistics_[ib])
        self.sex_cols = [self.fn.index('categorical__SEXVAR_1'), self.fn.index('categorical__SEXVAR_2')]
        inc = [f for f in self.fn if f.startswith('categorical__INCOME3_')]
        self.inc_cols = [self.fn.index(f) for f in inc]
        self.inc_codes = np.array([int(f.rsplit('_', 1)[1]) for f in inc])
        cimp = pre.named_transformers_['categorical'].named_steps['imputer']
        cats = meta['categorical_features']
        self.inc_impute = int(cimp.statistics_[cats.index('INCOME3')])
        self.params = {'age_mean': self.age_mean, 'age_scale': self.age_scale, 'bmi_mean': self.bmi_mean,
                       'bmi_scale': self.bmi_scale, 'bmi_imputed_value': self.bmi_impute,
                       'income_imputed_code': self.inc_impute, 'age_column': self.age_col, 'bmi_column': self.bmi_col,
                       'sex_columns': self.sex_cols, 'income_columns': self.inc_cols,
                       'income_codes': self.inc_codes.tolist()}

    def age(self, X):
        a = X[:, self.age_col].astype(np.float64) * self.age_scale + self.age_mean
        r = np.round(a)
        if np.abs(a - r).max() > 1e-3:
            raise ValueError(f'age does not decode to integers (max deviation {np.abs(a - r).max():.2e})')
        return r.astype(np.int64)

    def bmi(self, X):
        return np.round((X[:, self.bmi_col].astype(np.float64) * self.bmi_scale + self.bmi_mean) * 100) / 100

    def sex(self, X):
        s = X[:, self.sex_cols]
        if not (np.isin(s, (0, 1)).all() and (s.sum(1) == 1).all()):
            raise ValueError('SEXVAR one-hot is not exact')
        return np.where(s[:, 0] == 1, 1, 2)

    def income(self, X):
        I = X[:, self.inc_cols]
        if not (np.isin(I, (0, 1)).all() and (I.sum(1) == 1).all()):
            raise ValueError('INCOME3 one-hot is not exact')
        return self.inc_codes[I.argmax(1)]


def contiguous_groups(values, k):
    """Cut points on the sorted distinct values into k contiguous groups minimising the largest |size - N/k|
    (ties: the first cut vector in lexicographic order). Returns list of (lo, hi) value ranges."""
    vals, cnt = np.unique(values, return_counts=True)
    N = cnt.sum()
    best = None
    for cuts in itertools.combinations(range(1, len(vals)), k - 1):
        edges = (0,) + cuts + (len(vals),)
        sizes = [int(cnt[edges[i]:edges[i + 1]].sum()) for i in range(k)]
        dev = max(abs(s - N / k) for s in sizes)
        if best is None or dev < best[0] - 1e-9:
            best = (dev, edges)
    edges = best[1]
    return [(int(vals[edges[i]]), int(vals[edges[i + 1] - 1])) for i in range(k)]


def assign(values, ranges):
    out = np.full(len(values), -1, dtype=np.int64)
    for g, (lo, hi) in enumerate(ranges):
        out[(values >= lo) & (values <= hi)] = g
    if (out < 0).any():
        raise ValueError('value outside every group range')
    return out


def training_rules(dec, X_train):
    """Group definitions from the training split (counts only)."""
    age, bmi, inc = dec.age(X_train), dec.bmi(X_train), dec.income(X_train)
    med = float(np.median(bmi))
    rules = {'age5': contiguous_groups(age, 5), 'age3': list(AGE3_BANDS), 'bmi_median': med,
             'income3': contiguous_groups(inc, 3),
             'bmi_rows_at_imputed_value': int(np.sum(np.abs(bmi - round(dec.bmi_impute, 2)) < 1e-9)),
             'bmi_median_equals_imputed_value': bool(abs(med - round(dec.bmi_impute, 2)) < 1e-9),
             'income_imputed_code': dec.inc_impute,
             'authors_clarifications': 'clarification_log_v4.md entries 1-3'}
    return rules


INCOME_LOWER = {1: 0, 2: 10, 3: 15, 4: 20, 5: 25, 6: 35, 7: 50, 8: 75, 9: 100, 10: 150, 11: 200}   # $k, INCOME3
INCOME_UPPER = {1: 10, 2: 15, 3: 20, 4: 25, 5: 35, 6: 50, 7: 75, 8: 100, 9: 150, 10: 200, 11: None}


def group_labels(rules):
    """Readable labels per variable and group id (income: the group holding the imputed code adds 'or missing';
    on the real data: '<$50k (codes 1-6)', '$50-75k (code 7) or missing', '>=$75k (codes 8-11)')."""
    def inc_label(lo, hi):
        lw, up = INCOME_LOWER[lo], INCOME_UPPER[hi]
        txt = f'<${up}k' if lw == 0 else f'>=${lw}k' if up is None else f'${lw}-{up}k'
        codes = f'code {lo}' if lo == hi else f'codes {lo}-{hi}'
        return f'{txt} ({codes})' + (' or missing' if lo <= rules['income_imputed_code'] <= hi else '')
    return {'sex': {1: 'male', 2: 'female'},
            'age3': {g: f'{lo}-{hi}' + ('+' if hi == 80 else '') for g, (lo, hi) in enumerate(rules['age3'])},
            'age5': {g: f'{lo}-{hi}' + ('+' if hi == 80 else '') for g, (lo, hi) in enumerate(rules['age5'])},
            'income3': {g: inc_label(lo, hi) for g, (lo, hi) in enumerate(rules['income3'])}}


def labels(dec, X, rules):
    """Per-row subgroup labels for a feature matrix."""
    age, bmi = dec.age(X), dec.bmi(X)
    a5 = assign(age, rules['age5'])
    b2 = (bmi >= rules['bmi_median'] - 1e-9).astype(np.int64)
    return {'age5': a5, 'bmi2': b2, 'client': 2 * a5 + b2, 'age3': assign(age, rules['age3']),
            'sex': dec.sex(X), 'income3': assign(dec.income(X), rules['income3'])}
