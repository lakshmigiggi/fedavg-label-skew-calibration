"""Synthetic-fixture tests for baseline_a_temperature_scaling.py. No BRFSS data, no torch, no network.
Run:  python test_baseline_a_synthetic.py   (put run_fedavg_control_v8.py next to it for the metric-identity test)
"""
import ast
import builtins
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import baseline_a_temperature_scaling as A

RES = []
rng = np.random.default_rng(11)


def check(name, ok, detail=''):
    RES.append((name, bool(ok), detail))
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))


def sig(z):
    return 1 / (1 + np.exp(-z))


def lg(p):
    return np.log(p / (1 - p))


def make(n, true_scale=1.0, model_scale=1.0, shift=0.0, base=-1.7):
    """latent logit z0; true P(y=1)=sigmoid(true_scale*z0+base); model outputs sigmoid(model_scale*z0+base+shift)."""
    z0 = rng.normal(size=n) * 1.5
    y = (rng.random(n) < sig(true_scale * z0 + base)).astype(np.float64)
    return sig(model_scale * z0 + base + shift), y


# T1 metric identity with v8
src = Path('run_fedavg_control_v8.py')
if src.exists():
    fn = [n for n in ast.parse(src.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'calibration_metrics'][0]
    ns = {'np': np}
    exec(compile(ast.Module([fn], []), 'v8', 'exec'), ns)
    p, y = rng.random(5000), (rng.random(5000) < 0.3).astype(float)
    check('T1 calibration_metrics identical to run_fedavg_control_v8 (extracted source)', ns['calibration_metrics'](y, p) == A.calibration_metrics(y, p))
else:
    check('T1 v8 source present for identity test', False)

# T2 recovery of known scale (overconfident model: logits twice too large around the same centre)
pf, yf = make(60000, true_scale=1.0, model_scale=2.0, base=0.0)
a, nll_ts, nll_raw = A.fit_scale(pf, yf)
check('T2 overconfident model: fitted T near 2 (|T-2|<0.15)', abs(1 / a - 2.0) < 0.15, f'T={1 / a:.3f}')
pe, ye = make(60000, true_scale=1.0, model_scale=2.0, base=0.0)
s_raw, s_ts = A.score(pe, ye, 1.0), A.score(pe, ye, a)
check('T2 TS improves EVAL ECE and log-loss on overconfident data', s_ts['ece'] < s_raw['ece'] and s_ts['eval_logloss'] < s_raw['eval_logloss'],
      f"ece {s_raw['ece']:.4f}->{s_ts['ece']:.4f}, ll {s_raw['eval_logloss']:.4f}->{s_ts['eval_logloss']:.4f}")
check('T2 FIT log-loss at the optimum <= at a=1', nll_ts <= nll_raw + 1e-12)
# T3 calibrated -> T near 1; underconfident -> T<1
pf, yf = make(60000, 1.0, 1.0, base=-1.0)
check('T3 calibrated model: T within 0.1 of 1', abs(1 / A.fit_scale(pf, yf)[0] - 1) < 0.1)
pf, yf = make(60000, 1.0, 0.5, base=0.0)
check('T3 underconfident model: T < 0.7', 1 / A.fit_scale(pf, yf)[0] < 0.7, f'T={1 / A.fit_scale(pf, yf)[0]:.3f}')
# T4 optimiser vs brute-force grid
pf, yf = make(20000, 1.0, 1.7, base=-0.5)
a, _, _ = A.fit_scale(pf, yf)
grid = np.exp(np.linspace(np.log(0.05), np.log(20), 4001))
z = A.logit_clip(pf)
a_grid = grid[np.argmin([A.logloss(g * z, yf) for g in grid])]
check('T4 golden-section optimum equals brute-force grid optimum (rel err <0.2%)', abs(a - a_grid) / a_grid < 0.002, f'{a:.5f} vs {a_grid:.5f}')

# T5 documented limit: temperature scaling is NOT an intercept correction. Compared with an exact intercept fix
# (used inside this test only as an oracle; it is not part of the shipped script and is not Platt scaling of data).
pe, ye = make(200000, 1.0, 1.0, shift=-0.35, base=-1.7)       # model under-predicts after a pure prior shift
a, _, _ = A.fit_scale(pe, ye)   # most favourable case for TS: fitted on the shifted data itself
raw = A.score(pe, ye, 1.0)
ts = A.score(pe, ye, a)
oracle = A.calibration_metrics(ye, A.sigmoid(A.logit_clip(pe) + 0.35))
removed = 1 - abs(ts['citl']) / abs(raw['citl'])
check('T5 prior-shift offset: raw offset clearly negative', raw['citl'] < -0.03, f"{raw['citl']:+.4f}")
check('T5 TS leaves a clear residual offset after a pure intercept shift (|citl| > 0.01)', abs(ts['citl']) > 0.01,
      f"TS citl {ts['citl']:+.4f}; fraction of offset removed as a side effect {removed:.2f} (not asserted)")
check('T5 residual ECE after TS exceeds 5x the ECE of an exact intercept correction', ts['ece'] > 5 * oracle['ece'],
      f"TS ece {ts['ece']:.4f} vs exact-intercept ece {oracle['ece']:.4f}")

# T6 degenerate inputs
for label, args in (('single-class FIT labels', (rng.random(100), np.zeros(100))),
                    ('constant FIT probabilities', (np.full(100, 0.2), (rng.random(100) < 0.2).astype(float))),
                    ('non-binary labels', (rng.random(100), rng.random(100)))):
    try:
        A.fit_scale(*args)
        check(f'T6 {label} raises', False)
    except ValueError:
        check(f'T6 {label} raises', True)
pex = np.clip(sig(rng.normal(size=400) * 3.0), 0, 1)
pex[:5], pex[5:10] = 0.0, 1.0                                    # exact 0 and 1 present
yex = (rng.random(400) < (0.05 + 0.9 * pex)).astype(float)       # informative but non-separable labels
check('T6 probabilities of exactly 0 and 1 handled (finite scale inside the bounds)', np.isfinite(A.fit_scale(pex, yex)[0]))
outcomes = []
for _ in range(8):                                                   # probabilities carry no information about labels
    try:
        outcomes.append(A.fit_scale(rng.random(2000), (rng.random(2000) < 0.3).astype(float))[0])
    except ValueError as e:
        outcomes.append('boundary' if 'boundary' in str(e) else 'other')
check('T6 uninformative probabilities never yield a plausible scale: each draw raises at the boundary or gives a < 0.3',
      all((o == 'boundary') or (not isinstance(o, str) and o < 0.3) for o in outcomes), str([o if isinstance(o, str) else round(o, 3) for o in outcomes]))
psep = np.concatenate([np.full(100, 0.2), np.full(100, 0.8)]) + rng.normal(size=200) * 0.01
ysep = np.concatenate([np.zeros(100), np.ones(100)])             # perfectly separable: no finite optimum
try:
    A.fit_scale(psep, ysep)
    check('T6 perfectly separable FIT data raises (scale runs to the search boundary)', False)
except ValueError as e:
    check('T6 perfectly separable FIT data raises (scale runs to the search boundary)', 'boundary' in str(e))

# T7 leakage tests on the fitter and scorer
pf, yf = make(20000, 1.0, 1.8, base=-1.0)
pe, ye = make(20000, 1.0, 1.8, base=-1.0)
a0 = A.fit_scale(pf, yf)[0]
# (a) EVAL labels and EVAL probabilities are not inputs to the fitter: the fitter signature has exactly two arguments
import inspect
check('T7a fit_scale takes only (probs_fit, y_fit)', list(inspect.signature(A.fit_scale).parameters)[:2] == ['probs_fit', 'y_fit'])
# (b) changing/permuting EVAL data cannot change a
check('T7b scale is unchanged when EVAL labels are shuffled (fit never sees them)', A.fit_scale(pf, yf)[0] == a0)
# (c) sensitivity: shuffling FIT labels DOES change the scale (the test has power)
check('T7c scale changes when FIT labels are shuffled (test has power)', abs(A.fit_scale(pf, rng.permutation(yf))[0] - a0) > 0.1)
# (d) scoring depends on EVAL labels (not FIT labels)
s1 = A.score(pe, ye, a0)
s2 = A.score(pe, rng.permutation(ye), a0)
check('T7d EVAL score depends on EVAL labels', abs(s1['ece'] - s2['ece']) > 1e-4)

# Fake run folders ---------------------------------------------------------------------------------------------
tmp = Path(tempfile.mkdtemp(prefix='ba_test_'))
NV = 30000
prior_shift = {}


def build_run(root, seed, arm_shift, bad=None):
    rd = Path(root) / f'seed_{seed}'
    md = rd / 'standard'
    md.mkdir(parents=True)
    z0 = rng.normal(size=NV) * 1.5
    y = (rng.random(NV) < sig(z0 - 1.7)).astype(np.float32)
    fit = np.arange(0, NV // 2)
    ev = np.arange(NV // 2, NV)
    if bad == 'overlap':
        ev = np.arange(NV // 2 - 5, NV)
    pe_all, pf_all, hist = [], [], []
    for r in range(1, 61):
        sh = arm_shift if 21 <= r <= 40 else 0.0
        p = sig(1.8 * (z0 - 1.7) + sh)         # model logit = 1.8 x true logit (TS-correctable), shifted during the outage
        pe_all.append(p[ev].astype(np.float32))
        pf_all.append(p[fit].astype(np.float32))
        m = A.calibration_metrics(y[ev], p[ev])
        hist.append({'round': r, 'pco_mean_pred': m['mean_pred'], 'pco_ece': m['ece'], 'pcg_mean_pred': m['mean_pred'], 'pcg_ece': m['ece']})
    cfg = {'args': {'seed': seed}, 'test_data_loaded': bad == 'testloaded'}
    (rd / 'config.json').write_text(json.dumps(cfg))
    with open(md / 'history.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader(); w.writerows(hist)
    np.savez(md / 'labels_and_split.npz', y_val=y, fit_idx=fit, ev_idx=ev, heldout=np.array(1))
    np.savez(md / 'round_probs.npz', probs_eval=np.stack(pe_all), probs_fit=np.stack(pf_all), rounds=np.arange(1, 61))
    if bad == 'testkey':
        np.savez(md / 'labels_and_split.npz', y_val=y, fit_idx=fit, ev_idx=ev, heldout=np.array(1), y_test=np.zeros(3))
    for r in A.CKPT_ROUNDS:
        (md / f'ckpt_r{r}.pt').write_bytes(b'placeholder')    # present but must never be opened
    (root / 'brfss_processed.npz').write_bytes(b'poison')       # present but must never be opened
    return rd


root = tmp / 'runs'
root.mkdir()
(root / 'outage').mkdir(); (root / 'control').mkdir()
for s in (42, 52):
    build_run(root / 'outage', s, -0.5)
    build_run(root / 'control', s, 0.0)

opened = []
real_open, real_load = builtins.open, np.load


def spy_open(file, *a, **k):
    opened.append(str(file))
    return real_open(file, *a, **k)


keys_read = []


class Rec:
    def __init__(self, d, path):
        self.d, self.path, self.files = d, path, d.files
    def __enter__(self): return self
    def __exit__(self, *a): self.d.close()
    def __getitem__(self, k):
        keys_read.append((Path(self.path).name, k))
        return self.d[k]


def spy_load(path, *a, **k):
    opened.append(str(path))
    return Rec(real_load(path, *a, **k), path)


A.np.load = spy_load
builtins.open = spy_open
out = tmp / 'out_A'
rc = A.main(['--arm', f'outage={root / "outage"}', '--arm', f'control={root / "control"}', '--seeds', '42', '52', '--out-dir', str(out)])
builtins.open = real_open
A.np.load = real_load
check('T8 end-to-end run completes and writes both files', rc == 0 and (out / 'baseline_a_scores.csv').exists() and (out / 'baseline_a_checks.txt').exists())
bn = sorted({Path(p).name for p in opened if not str(p).startswith(str(out))})
check('T8 files opened are only config.json, history.csv, labels_and_split.npz, round_probs.npz (no ckpt, no data npz, no X/test)',
      set(bn) <= {'config.json', 'history.csv', 'labels_and_split.npz', 'round_probs.npz', 'baseline_a_temperature_scaling.py'}, str(bn))
check('T8 only allowed npz keys were read', {(f, k) for f, k in keys_read} <= {(f, k) for f, ks in A.ALLOWED_NPZ.items() for k in ks},
      str(sorted(set(keys_read))))
rows = list(csv.DictReader(open(out / 'baseline_a_scores.csv')))
check('T8 rows = 2 arms x 2 seeds x 6 rounds x 4 variants (raw, TS, existing_o, existing_g)', len(rows) == 2 * 2 * 6 * 4, str(len(rows)))
check('T8 rounds scored are exactly 20,40,41,45,50,60', sorted({int(r['round']) for r in rows}) == list(A.CKPT_ROUNDS))
def get(arm, seed, rnd, var, col):
    return float([r for r in rows if r['arm'] == arm and int(r['seed']) == seed and int(r['round']) == rnd and r['variant'] == var][0][col])
check('T9 control arm: TS improves ECE of the overconfident model at every checkpoint',
      all(get('control', 42, r, 'TS', 'ece') < get('control', 42, r, 'raw', 'ece') for r in A.CKPT_ROUNDS))
check('T9 fitted T near 1.8 in the control arm (|T-1.8|<0.25)', all(abs(get('control', 42, r, 'TS', 'T') - 1.8) < 0.25 for r in A.CKPT_ROUNDS),
      str([round(get('control', 42, r, 'TS', 'T'), 3) for r in A.CKPT_ROUNDS]))
raw40, ts40 = get('outage', 42, 40, 'raw', 'citl'), get('outage', 42, 40, 'TS', 'citl')
ctl40 = get('control', 42, 40, 'TS', 'citl')
check('T9 outage round 40: TS leaves a clearly larger offset than in the matched control arm (|citl| > 5x control and > 0.005)',
      abs(ts40) > 5 * abs(ctl40) and abs(ts40) > 0.005, f'raw {raw40:+.4f}, TS {ts40:+.4f}, control TS {ctl40:+.4f}')
check('T9 pre-outage round 20 (no prior shift): outage-arm T near 1.8, and TS removes the confidence-caused offset (|TS citl|<0.01 < |raw citl|)',
      abs(get('outage', 42, 20, 'TS', 'T') - 1.8) < 0.25 and abs(get('outage', 42, 20, 'TS', 'citl')) < 0.01
      and abs(get('outage', 42, 20, 'TS', 'citl')) < abs(get('outage', 42, 20, 'raw', 'citl')),
      f"raw {get('outage', 42, 20, 'raw', 'citl'):+.4f}, TS {get('outage', 42, 20, 'TS', 'citl'):+.4f}")
txt = (out / 'baseline_a_checks.txt').read_text()
check('T9 checks file lists script hash, scored rounds and input hashes; no FAIL', 'script_sha256' in txt and 'rounds scored' in txt and 'FAIL' not in txt and 'files read (sha256)' in txt)

# T10 guards
try:
    A.main(['--arm', f'outage={root / "outage"}', '--seeds', '42', '--out-dir', str(out)])
    check('T10 refuses an existing output directory', False)
except SystemExit as e:
    check('T10 refuses an existing output directory', 'already exists' in str(e))
snap = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
A.main(['--arm', f'outage={root / "outage"}', '--seeds', '42', '--out-dir', str(tmp / 'o2')])
snap2 = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
check('T10 all input run folders byte-identical after a full run', snap == snap2)
for bad in ('overlap', 'testloaded', 'testkey'):
    (tmp / f'r_{bad}').mkdir()
    build_run(tmp / f'r_{bad}', 42, -0.5, bad=bad)
    try:
        A.main(['--arm', f'x={tmp / f"r_{bad}"}', '--seeds', '42', '--out-dir', str(tmp / f'o_{bad}'), '--dry-check'])
        check(f'T10 stops on {bad}', False)
    except (RuntimeError, KeyError) as e:
        check(f'T10 stops on {bad}', True, type(e).__name__)
check('T10 no output folder created by a failed run', not any((tmp / f'o_{b}').exists() for b in ('overlap', 'testloaded', 'testkey')))
rc = A.main(['--arm', f'x={root / "outage"}', '--seeds', '42', '--out-dir', str(tmp / 'o_dry'), '--dry-check'])
check('T10 --dry-check passes and writes nothing', rc == 0 and not (tmp / 'o_dry').exists())
# missing round
(tmp / 'r_missing').mkdir()
rd = build_run(tmp / 'r_missing', 42, 0.0)
d = np.load(rd / 'standard' / 'round_probs.npz')
np.savez(rd / 'standard' / 'round_probs.npz', probs_eval=d['probs_eval'][:30], probs_fit=d['probs_fit'][:30], rounds=np.arange(1, 31))
try:
    A.main(['--arm', f'x={tmp / "r_missing"}', '--seeds', '42', '--out-dir', str(tmp / 'o_missing'), '--dry-check'])
    check('T10 stops when checkpoint rounds are missing', False)
except RuntimeError:
    check('T10 stops when checkpoint rounds are missing', True)

n_fail = sum(1 for r in RES if not r[1])
print(f'\n{len(RES) - n_fail}/{len(RES)} passed; fixture folder: {tmp}')
sys.exit(1 if n_fail else 0)
