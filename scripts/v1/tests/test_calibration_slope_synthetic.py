"""Synthetic tests for calibration_slope.py. Uses no real data. Run: python3 -I test_calibration_slope_synthetic.py"""
import sys, json, csv, shutil, io, contextlib, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
import calibration_slope as S
import baseline_a_temperature_scaling as BA

res = []
def T(name, cond, detail=''):
    res.append(bool(cond)); print(('PASS ' if cond else 'FAIL '), name, detail)
def raises(f, exc=Exception):
    try: f()
    except exc: return True
    except BaseException: return False
    return False

def nll(t, z, y): e = t[0] + t[1]*z; return float(np.sum(np.logaddexp(0, e) - y*e))
def grad(t, z, y): mu = 1/(1+np.exp(-(t[0]+t[1]*z))); return np.array([np.sum(mu-y), np.sum((mu-y)*z)])

rng = np.random.default_rng(7)
settings = ((1.0, 0.0), (0.6, -0.3), (1.5, 0.4))
for ts, sh in settings:
    z = rng.normal(-2, 1.5, 20000); p = 1/(1+np.exp(-z))
    y = (rng.random(20000) < 1/(1+np.exp(-(sh + ts*z)))).astype(float)
    r = S.slope_fit(p, y); zz = S.logit64(p)
    ref = minimize(nll, [0, 1], args=(zz, y), jac=grad, method='BFGS', options={'gtol': 1e-9})
    T(f'S1 slope={ts} shift={sh}: (a,b) match scipy BFGS to 1e-6', r['status']=='ok' and abs(r['a']-ref.x[0])<1e-6 and abs(r['b']-ref.x[1])<1e-6,
      f"a {r['a']:.8f} vs {ref.x[0]:.8f}; b {r['b']:.8f} vs {ref.x[1]:.8f}; iters {r['iters']}")
    # analytic gradient near zero at solution (mean scale)
    g = grad([r['a'], r['b']], zz, y)
    T(f'S1b gradient at solution below tolerance', np.max(np.abs(g))/len(y) < 1e-10, f'{np.max(np.abs(g))/len(y):.2e}')
    # Hessian by finite differences of the analytic gradient
    th = np.array([r['a'], r['b']]); H = np.zeros((2,2)); h = 1e-5
    for j in range(2):
        d = np.zeros(2); d[j] = h; H[:, j] = (grad(th+d, zz, y) - grad(th-d, zz, y))/(2*h)
    cov = np.linalg.inv(H)
    T(f'S2 SEs match finite-difference Hessian', abs(np.sqrt(cov[1,1])-r['se_b'])<1e-6*max(1,r['se_b']) and abs(np.sqrt(cov[0,0])-r['se_a'])<1e-6*max(1,r['se_a']) and abs(cov[0,1]-r['cov_ab'])<1e-6,
      f"se_b {r['se_b']:.6f} vs {np.sqrt(cov[1,1]):.6f}")
    # intercept at slope 1
    r1 = S.intercept_fit(p, y)
    ref1 = minimize(lambda a: float(np.sum(np.logaddexp(0, a[0]+zz) - y*(a[0]+zz))), [0.0], method='BFGS', options={'gtol':1e-10})
    T('S3 a1 matches scipy to 1e-6', r1['status_a1']=='ok' and abs(r1['a1']-ref1.x[0])<1e-6, f"{r1['a1']:.8f} vs {ref1.x[0]:.8f}")
    T('S3b mean(sigmoid(a1+z)) == prevalence (1e-9)', abs(np.mean(1/(1+np.exp(-(r1['a1']+zz)))) - y.mean()) < 1e-9)
    # shift invariance and TS scaling (no clipping triggered: |z| < logit(1-1e-7))
    for delta in (-1.3, 0.8):
        rs = S.slope_fit(1/(1+np.exp(-(zz+delta))), y)
        T(f'S4 shift {delta}: b invariant (1e-7), a changes by -b*delta (1e-7)', abs(rs['b']-r['b'])<1e-7 and abs(rs['a']-(r['a']-r['b']*delta))<1e-7)
    A = 1.7; rt = S.slope_fit(1/(1+np.exp(-(A*zz))), y)
    T('S5 temperature A: b -> b/A (1e-7)', abs(rt['b']-r['b']/A)<1e-7, f"{rt['b']:.8f} vs {r['b']/A:.8f}")

# calibrated model: b ~ 1, a ~ 0 within 4 SE
z = rng.normal(-2, 1.5, 200000); p = 1/(1+np.exp(-z)); y = (rng.random(200000) < p).astype(float)
r = S.slope_fit(p, y)
T('S6 calibrated large sample: |b-1|<4SE and |a|<4SE', abs(r['b']-1)<4*r['se_b'] and abs(r['a'])<4*r['se_a'], f"b {r['b']:.4f}+-{r['se_b']:.4f} a {r['a']:.4f}+-{r['se_a']:.4f}")
r2 = S.slope_fit(p, y)
T('S7 determinism: identical outputs on repeat', r == r2)
# clipping: p exactly 0 and 1 are finite
pp = p.copy(); pp[:5] = 0.0; pp[5:10] = 1.0
r = S.slope_fit(pp, y); T('S8 p=0 and p=1 handled (finite, ok)', r['status']=='ok' and np.isfinite(r['b']))
# failure and degenerate cases
y1 = np.ones(100); pz = rng.random(100)
T('F1 one class -> status one_class, NaN, no imputation', S.slope_fit(pz, y1)['status']=='one_class' and np.isnan(S.slope_fit(pz, y1)['b']) and S.intercept_fit(pz, y1)['status_a1']=='one_class')
yb = (rng.random(100)<.3).astype(float)
T('F2 constant predictions -> status constant_z', S.slope_fit(np.full(100,.2), yb)['status']=='constant_z' and S.intercept_fit(np.full(100,.2), yb)['status_a1']=='constant_z')
zs = np.linspace(-3,3,200); ysep = (zs>0).astype(float)
rs = S.slope_fit(1/(1+np.exp(-zs)), ysep)
T('F3 perfect separation -> status nonconverged (or singular), NaN', rs['status']=='separation' and np.isnan(rs['b']) and S.intercept_fit(1/(1+np.exp(-zs)), ysep)['status_a1'] in ('ok','separation','nonconverged'), rs['status'])
T('F4 NaN probability raises', raises(lambda: S.slope_fit(np.r_[pz[:-1], np.nan], yb, ), ValueError))
T('F5 p>1 raises', raises(lambda: S.slope_fit(pz+1.0, yb), ValueError))
T('F6 non-binary label raises', raises(lambda: S.slope_fit(pz, np.r_[yb[:-1], 2.0]), ValueError))
T('F7 length mismatch raises', raises(lambda: S.slope_fit(pz[:-1], yb), ValueError))
T('F8 empty input raises', raises(lambda: S.slope_fit(np.array([]), np.array([])), ValueError))
T('F9 2-D input raises', raises(lambda: S.slope_fit(pz.reshape(10,10), yb.reshape(10,10)), ValueError))

# ---- CLI on a synthetic run folder
W = HERE.parent if False else Path('/tmp/claude-0/-home-claude/7680b5cf-0428-504e-a5df-a6558c4d1ee8/scratchpad/vt/slope_fx')
shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True)
NV, NF = 3000, 1500
r0 = np.random.default_rng(3); yv = (r0.random(NV)<.15).astype(np.float32); perm = r0.permutation(NV)
fit_idx, ev_idx = np.sort(perm[:NF]), np.sort(perm[NF:])
def mk(arm, seed=92, shift=0.0, tamper=None):
    d = W/arm/f'seed_{seed}'; s = d/'standard'; s.mkdir(parents=True)
    cfg = {'args': {'seed': seed, 'no_test': True}, 'test_data_loaded': False}
    rr = np.random.default_rng(seed); zv = rr.normal(-2,1.2,(60,NV)) + (shift if arm=='outage' else 0)
    pv = (1/(1+np.exp(-zv))).astype(np.float32)
    (d/'config.json').write_text(json.dumps(cfg))
    np.savez(s/'round_probs.npz', probs_eval=pv[:,ev_idx], probs_fit=pv[:,fit_idx], rounds=np.arange(1,61))
    np.savez(s/'labels_and_split.npz', y_val=yv, fit_idx=fit_idx, ev_idx=ev_idx, heldout=np.array(True))
    if tamper: tamper(d, s)
    return d
def run(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try: rc = S.main(args)
        except SystemExit as e: rc = e.code
        except BaseException as e: rc = type(e).__name__
    return rc
mk('outage', shift=0.7); mk('control')
base = lambda out, root=W: ['--alpha','0.5','--arm',f'outage={root}/outage','--arm',f'control={root}/control','--seeds','92','--out-dir',str(out),'--module-dir','/home/claude']
o1, o2 = W/'o1', W/'o2'
T('C1 CLI runs on clean fixture', run(base(o1))==0)
T('C2 three output files written', all((o1/f).exists() for f in ('slope_scores.csv','slope_report.txt','slope_checks.txt')))
rows = list(csv.DictReader(open(o1/'slope_scores.csv')))
T('C3 row counts: 2 arms x (60 raw + 6 TS)', len(rows)==2*(60+6), str(len(rows)))
T('C4 all fixture rows ok', all(r['status']=='ok' and r['status_a1']=='ok' for r in rows))
run(base(o2)); T('C5 reproducible: identical slope_scores.csv on rerun', (o1/'slope_scores.csv').read_bytes()==(o2/'slope_scores.csv').read_bytes())
T('C6 refuses an existing out-dir', run(base(o1))!=0 and (o1/'slope_scores.csv').read_bytes()==(o2/'slope_scores.csv').read_bytes())
# TS row: slope equals raw slope / A at same round (A in ts_A)
tr = [r for r in rows if r['variant']=='TS' and r['arm']=='control' and r['round']=='40'][0]
rw = [r for r in rows if r['variant']=='raw' and r['arm']=='control' and r['round']=='40'][0]
T('C7 TS slope = raw slope / A (1e-5; clipping at 1e-7 negligible)', abs(float(tr['b'])-float(rw['b'])/float(tr['ts_A']))<1e-5, f"{tr['b']} vs {float(rw['b'])/float(tr['ts_A'])}")
# failure cases for inputs
def case(name, tamper, arm='control', expect_nonzero=True, modules='/home/claude'):
    shutil.rmtree(W/'bad', ignore_errors=True)
    (W/'bad').mkdir()
    for a_ in ('outage','control'):
        shutil.copytree(W/a_, W/'bad'/a_)
    tamper(W/'bad'/arm/'seed_92', W/'bad'/arm/'seed_92'/'standard')
    out = W/f'bad_out_{name}'
    rc = run(['--alpha','0.5','--arm',f'outage={W}/bad/outage','--arm',f'control={W}/bad/control','--seeds','92','--out-dir',str(out),'--module-dir',modules])
    T(f'X {name}: refused, nothing written', rc!=0 and not out.exists(), f'rc={rc}')
def t_testloaded(d,s): c=json.loads((d/'config.json').read_text()); c['test_data_loaded']=True; (d/'config.json').write_text(json.dumps(c))
def t_testkey(d,s): z=dict(np.load(s/'round_probs.npz')); z['probs_test']=np.zeros(3); np.savez(s/'round_probs.npz',**z)
def t_nan(d,s): z=dict(np.load(s/'round_probs.npz')); z['probs_eval'][10,0]=np.nan; np.savez(s/'round_probs.npz',**z)
def t_shape(d,s): z=dict(np.load(s/'round_probs.npz')); z['probs_eval']=z['probs_eval'][:,:-1]; np.savez(s/'round_probs.npz',**z)
def t_rounds(d,s): z=dict(np.load(s/'round_probs.npz')); z['rounds']=np.arange(2,62); np.savez(s/'round_probs.npz',**z)
def t_overlap(d,s): z=dict(np.load(s/'labels_and_split.npz')); z['ev_idx']=z['fit_idx'].copy(); np.savez(s/'labels_and_split.npz',**z)
def t_split_arm(d,s): z=dict(np.load(s/'labels_and_split.npz')); z['y_val']=1-z['y_val']; np.savez(s/'labels_and_split.npz',**z)
def t_seed(d,s): c=json.loads((d/'config.json').read_text()); c['args']['seed']=7; (d/'config.json').write_text(json.dumps(c))
def t_missing(d,s): (s/'round_probs.npz').unlink()
for nm, fn in (('test_data_loaded',t_testloaded),('test_key_in_npz',t_testkey),('nan_probs',t_nan),('shape_mismatch',t_shape),('rounds_not_1_60',t_rounds),
               ('fit_eval_overlap',t_overlap),('labels_differ_across_arms',t_split_arm),('seed_mismatch',t_seed),('missing_file',t_missing)):
    case(nm, fn)
# changed baseline module is refused
shutil.rmtree(W/'mod', ignore_errors=True); (W/'mod').mkdir(); shutil.copy('/home/claude/baseline_a_temperature_scaling.py', W/'mod'); (W/'mod'/'baseline_a_temperature_scaling.py').write_text((W/'mod'/'baseline_a_temperature_scaling.py').read_text()+'\n# tampered\n')
rc = run(base(W/'o_mod')+['--module-dir', str(W/'mod')]); T('X changed baseline module refused', rc!=0 and not (W/'o_mod').exists(), f'rc={rc}')
T('X duplicate arm refused', run(['--alpha','0.5','--arm',f'outage={W}/outage','--arm',f'outage={W}/outage','--seeds','92','--out-dir',str(W/'o_dup'),'--module-dir','/home/claude'])!=0)
T('X duplicate seed refused', run(base(W/'o_ds')+['--seeds','92','92'])!=0)
# a constant-prediction round is reported as a status row, not dropped
def t_const(d,s):
    z=dict(np.load(s/'round_probs.npz')); z['probs_eval'][5,:]=0.2; np.savez(s/'round_probs.npz',**z)
shutil.rmtree(W/'cst', ignore_errors=True); shutil.copytree(W/'control', W/'cst'/'control'); t_const(W/'cst'/'control'/'seed_92', W/'cst'/'control'/'seed_92'/'standard')
rc = run(['--alpha','0.5','--arm',f'control={W}/cst/control','--seeds','92','--out-dir',str(W/'o_cst'),'--module-dir','/home/claude'])
rr = [r for r in csv.DictReader(open(W/'o_cst'/'slope_scores.csv')) if r['round']=='6' and r['variant']=='raw'][0]
T('C8 constant-prediction round kept as status constant_z with empty values', rc==0 and rr['status']=='constant_z' and rr['b']=='nan')
print(); print(res.count(False), 'failed of', len(res)); sys.exit(1 if res.count(False) else 0)
