"""Synthetic tests for e1_federated_calibration_confirm.py. No real data. Run: python3 -I test_e1_confirm_synthetic.py"""
import sys, json, csv, shutil, io, contextlib, hashlib, itertools, importlib.util, math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
SCR = Path('/tmp/claude-0/-home-claude/7680b5cf-0428-504e-a5df-a6558c4d1ee8/scratchpad/e1c')
import e1_federated_calibration_confirm as E
import baseline_a_temperature_scaling as BA
spec = importlib.util.spec_from_file_location('e1_orig', SCR/'e1_original.py'); O = importlib.util.module_from_spec(spec); spec.loader.exec_module(O)

res = []
def T(name, cond, detail=''):
    res.append(bool(cond)); print(('PASS ' if cond else 'FAIL '), name, detail)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# ---------------------------------------------------------------- stub for the unavailable analyze_baseline_a_paired.py
STUB = '''
import numpy as np, itertools, math
def paired_stats(x, n_boot, seed):
    x = np.asarray(x, float); n = len(x); m = float(x.mean()); sd = float(x.std(ddof=1)) if n > 1 else float('nan')
    se = sd / math.sqrt(n) if n > 1 else float('nan')
    rng = np.random.default_rng(seed); bm = rng.choice(x, (n_boot, n)).mean(1)
    obs = abs(m); cnt = 0; tot = 0
    for s in itertools.product([-1, 1], repeat=n):
        tot += 1; cnt += abs(float(np.mean(np.array(s) * np.abs(x)))) >= obs - 1e-15
    return dict(n=n, mean=m, sd=sd, t_lo=m - 2 * se, t_hi=m + 2 * se, boot_lo=float(np.quantile(bm, .025)), boot_hi=float(np.quantile(bm, .975)),
                n_pos=int((x > 0).sum()), n_neg=int((x < 0).sum()), p_signflip=cnt / tot)
def holm(ps):
    ps = list(ps); order = np.argsort(ps); out = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out
'''
MOD = SCR/'modules'; shutil.rmtree(MOD, ignore_errors=True); MOD.mkdir(parents=True)
shutil.copy(HERE/'baseline_a_temperature_scaling.py', MOD); (MOD/'analyze_baseline_a_paired.py').write_text(STUB)
for M in (E, O):
    M.EXPECTED_SHA = {'baseline_a_temperature_scaling.py': sha(MOD/'baseline_a_temperature_scaling.py'),
                      'analyze_baseline_a_paired.py': sha(MOD/'analyze_baseline_a_paired.py')}

# ---------------------------------------------------------------- fixture
NV, NF = 6000, 3000
def build(root, seeds, rates_by_seed=None, absent=(1, 2, 3, 4), tweak=None, alpha='0.5', placebo=False):
    root = Path(root); shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
    bmod = BA
    sched = root/'sch'/'s.json'; sched.parent.mkdir(); present = [k for k in range(10) if k not in absent]
    sched.write_text(json.dumps({str(r): present for r in range(21, 41)}))
    ba_rows, dh, files = [], {}, {}
    for seed in seeds:
        rates = (rates_by_seed or {}).get(seed, [0.2]*10)
        sizes = [2000]*10; pos = [int(round(s*r)) for s, r in zip(sizes, rates)]
        rr = [float(np.float32(p/s)) for p, s in zip(pos, sizes)]
        r0 = np.random.default_rng(seed); yv = (r0.random(NV) < 0.2).astype(np.float32); perm = r0.permutation(NV)
        fit_idx, ev_idx = np.sort(perm[:NF]), np.sort(perm[NF:])
        pe = (1/(1+np.exp(-r0.normal(-1.5, 1.1, (60, NV))))).astype(np.float32)
        pe_o = pe.copy(); pe_o[20:40] = (1/(1+np.exp(-(np.log(pe_o[20:40]/(1-pe_o[20:40])) - 0.4)))).astype(np.float32)
        for arm in ('outage', 'control'):
            d = root/arm/f'seed_{seed}'; s = d/'standard'; s.mkdir(parents=True)
            P = pe_o if arm == 'outage' else pe
            pf_, pev_ = P[:, fit_idx].copy(), P[:, ev_idx]
            cfg = {'args': {'seed': seed, 'no_test': True, 'schedule_file': ('sch\\s.json' if arm == 'outage' else None)},
                   'test_data_loaded': False, 'partition_file': f'results_alpha\\a{alpha}\\brfss_client_partitions_seed{seed}.npz',
                   'partition_sha256': 'abc', 'client_sizes': sizes, 'client_positive_rate': rr,
                   'schedule_sha256': sha(sched) if arm == 'outage' else None}
            (d/'config.json').write_text(json.dumps(cfg))
            hist = []
            for r in range(1, 61):
                av = present if (arm == 'outage' and 21 <= r <= 40) else list(range(10))
                hist.append({'round': r, 'available_clients': ' '.join(map(str, av))})
            with open(s/'history.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['round', 'available_clients']); w.writeheader(); w.writerows(hist)
            if tweak: pf_ = tweak(seed, arm, fit_idx, yv, pf_, rr, sizes)
            np.savez(s/'round_probs.npz', probs_eval=pev_, probs_fit=pf_, rounds=np.arange(1, 61))
            np.savez(s/'labels_and_split.npz', y_val=yv, fit_idx=fit_idx, ev_idx=ev_idx, heldout=np.array(True))
            y_fit, y_ev = yv[fit_idx].astype(np.float64), yv[ev_idx].astype(np.float64)
            for R in E.ROUNDS:
                pfR, peR = pf_[R-1].astype(np.float64), pev_[R-1].astype(np.float64)
                raw = bmod.score(peR, y_ev, 1.0)
                ba_rows.append({'arm': arm, 'seed': seed, 'round': R, 'variant': 'raw', 'a_inv_T': 1.0, **raw})
                A = bmod.fit_scale(pfR, y_fit)[0]; ba_rows.append({'arm': arm, 'seed': seed, 'round': R, 'variant': 'TS', 'a_inv_T': A, **bmod.score(peR, y_ev, A)})
                if R == 40: dh.setdefault(seed, {})[arm] = raw['citl']
    with open(root/'ba_scores.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['arm', 'seed', 'round', 'variant', 'a_inv_T', 'citl', 'ece', 'brier', 'eval_logloss'], extrasaction='ignore')
        w.writeheader(); w.writerows(ba_rows)
    cols = ['contrast', 'variant', 'metric', 'round', 'mean', 't_lo', 't_hi', 'boot_lo', 'boot_hi', 'n', 'note', 'per_seed']
    def row(c, v, m, vals): return {'contrast': c, 'variant': v, 'metric': m, 'round': 40, 'mean': 0.5, 't_lo': 0, 't_hi': 1, 'boot_lo': 0, 'boot_hi': 1,
                                    'n': len(seeds), 'note': '', 'per_seed': ';'.join(f'{s}:{x!r}' for s, x in zip(seeds, vals))}
    prow = [row(E.SHARE_CONTRAST, 'TS', 'citl', [0.60+0.01*i for i in range(len(seeds))]),
            row(E.SHARE_CONTRAST, 'existing_o', 'citl', [0.9]*len(seeds)), row(E.SHARE_CONTRAST, 'existing_g', 'citl', [0.95]*len(seeds)),
            row('D_H = outage - control', 'raw', 'citl', [dh[s]['outage']-dh[s]['control'] for s in seeds])]
    with open(root/'ba_paired.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(prow)
    return root
def args(root, out, seeds, alpha='0.5', extra=()):
    return ['--alpha', alpha, '--arm', f'outage={root}/outage', '--arm', f'control={root}/control', '--baseline-a-scores', str(root/'ba_scores.csv'),
            '--baseline-a-paired', str(root/'ba_paired.csv'), '--project-root', str(root), '--seeds', *map(str, seeds), '--out-dir', str(out),
            '--module-dir', str(MOD), '--allow-nonconfirmatory-seeds', *extra]
def run(M, argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try: rc = M.main(argv)
        except SystemExit as e: rc = e.code if e.code is not None else 0
        except BaseException as e: rc = f'{type(e).__name__}: {e}'[:200]
    return rc

# ---------------------------------------------------------------- unit tests
t = np.array([[9, 10], [10, 9], [10, 10], [11, 10], [100, 0], [0, 100], [50, 50], [10, 11], [30, 30], [10, 10]])
T('U1 eligible_shards boundary: 9/10 no, 10/9 no, 10/10 yes, 11/10 yes', list(E.eligible_shards(t)) == [False, False, True, True, False, False, True, True, True, True])
try: E.eligible_shards(np.zeros((9, 2))); ok = False
except ValueError: ok = True
T('U2 eligible_shards rejects wrong shape', ok)
rng = np.random.default_rng(0); n = 400; y = (rng.random(n) < .3).astype(float); p = 1/(1+np.exp(-rng.normal(-1, 1, n))); member = (np.arange(n) % 4).astype(np.int8)
A, ak, info = E.fedtemp_fit(p, y, member, [0, 1, 2, 3], BA.fit_scale, np.array([True, True, False, True] + [False]*6))
ref = [BA.fit_scale(p[member == k], y[member == k])[0] for k in (0, 1, 3)]
T('U3 FedTemp = unweighted mean over eligible participants only (shard 2 ineligible)', A == float(np.mean(ref)) and info['eligible'] == [0, 1, 3] and info['used'] == [0, 1, 3])
A, ak, info = E.fedtemp_fit(p, y, member, [2], BA.fit_scale, np.array([True, True, False, True] + [False]*6))
T('U4 no eligible participant -> NaN, no imputation', math.isnan(A) and ak == [] and info['eligible'] == [])
pp = p.copy(); pp[member == 1] = np.where(y[member == 1] == 1, 0.999, 0.001)
A, ak, info = E.fedtemp_fit(pp, y, member, [0, 1, 2, 3], BA.fit_scale, np.ones(10, bool))
T('U5 eligible shard with boundary fit is excluded and counted', info['excluded'] == [1] and info['used'] == [0, 2, 3] and 'boundary' in info['reasons'][0][1] and A == float(np.mean([BA.fit_scale(pp[member == k], y[member == k])[0] for k in (0, 2, 3)])))
T('U6 same()/differs() NaN semantics', E.same(float('nan'), float('nan')) and not E.same(float('nan'), 1.0) and not E.differs(float('nan'), float('nan')) and E.differs(float('nan'), 1.0) and not E.differs(1.0, 1.0 + 1e-13) and E.differs(1.0, 1.1))
T('U7 largest_remainder unchanged vs original', all(np.array_equal(E.largest_remainder(tt, w), O.largest_remainder(tt, w)) for tt, w in ((100, [1, 1, 1]), (7, [3, 2, 2]), (1000, np.arange(1, 11)))))
T('U8 original script file is untouched (sha256 374d72b6...)', sha(SCR/'e1_original.py') == '374d72b64d70f41493e39792aba6650fc990cbec48d8ab1a59d7124fe56b90f6')

# ---------------------------------------------------------------- regression: all eligible -> identical to original
W = SCR/'fx'; shutil.rmtree(W, ignore_errors=True); W.mkdir()
seeds = [92, 102, 112]
root = build(W/'all_elig', seeds)
rc_o = run(O, ['--arm', f'outage={root}/outage', '--arm', f'control={root}/control', '--baseline-a-scores', str(root/'ba_scores.csv'), '--baseline-a-paired', str(root/'ba_paired.csv'),
               '--project-root', str(root), '--seeds', *map(str, seeds), '--out-dir', str(W/'o_orig'), '--module-dir', str(MOD)])
rc_c = run(E, args(root, W/'o_conf', seeds))
T('R0 both scripts run on the all-eligible fixture', rc_o == 0 and rc_c == 0, f'orig {rc_o} confirm {rc_c}')
if rc_o == 0 and rc_c == 0:
    ro, rcn = list(csv.DictReader(open(W/'o_orig'/'e1_scores.csv'))), list(csv.DictReader(open(W/'o_conf'/'e1_scores.csv')))
    common = [c for c in E.SCORE_COLS if c in O.SCORE_COLS]
    T('R1 identical row count and identical values in every original column (all shards eligible)', len(ro) == len(rcn) and all(a[c] == b[c] for a, b in zip(ro, rcn) for c in common))
    po, pc = list(csv.DictReader(open(W/'o_orig'/'e1_paired_effects.csv'))), list(csv.DictReader(open(W/'o_conf'/'e1_paired_effects.csv')))
    T('R2 paired-effects file identical except the note column', len(po) == len(pc) and all(a[c] == b[c] for a, b in zip(po, pc) for c in E.OUT_COLS if c != 'note'))
    T('R3 all-eligible: every FedTemp row has n_eligible == n_participants, nothing excluded', all(r['n_eligible'] == r['n_participants'] and r['excluded_ids'] == '' for r in rcn if r['variant'].startswith('FedTemp')))
    el = list(csv.DictReader(open(W/'o_conf'/'e1_eligibility.csv')))
    T('R4 eligibility csv: 3 seeds x 10 clients, all eligible', len(el) == 30 and all(r['eligible'] == '1' for r in el))
    T('R5 checks file all PASS, records script hash and rule', 'FAIL' not in (W/'o_conf'/'e1_checks.txt').read_text() and 'min_elig_pos=10' in (W/'o_conf'/'e1_checks.txt').read_text() and sha(HERE/'e1_federated_calibration_confirm.py') in (W/'o_conf'/'e1_checks.txt').read_text())

# ---------------------------------------------------------------- mixed eligibility (client 0 has ~1% of positives)
rates = {s: [0.01] + [0.2]*9 for s in seeds}
root = build(W/'mixed', seeds, rates)
rc = run(E, args(root, W/'o_mixed', seeds)); T('M0 runs with an ineligible shard', rc == 0, str(rc))
if rc == 0:
    el = list(csv.DictReader(open(W/'o_mixed'/'e1_eligibility.csv')))
    # independent largest-remainder recomputation of FIT targets
    ok = True
    for s in seeds:
        r0 = np.random.default_rng(s); yv = (r0.random(NV) < 0.2).astype(np.float32); perm = r0.permutation(NV); yf = yv[np.sort(perm[:NF])]
        sizes = np.full(10, 2000); pos = np.array([int(round(2000*0.01))] + [int(round(2000*0.2))]*9)
        for c in (0, 1):
            tot = int((yf == c).sum()); wgt = (sizes - pos) if c == 0 else pos
            quota = tot*wgt/wgt.sum(); base = np.floor(quota).astype(int); rem = tot - base.sum()
            for i in sorted(range(10), key=lambda i: (-(quota[i]-base[i]), i))[:rem]: base[i] += 1
            for k in range(10):
                row = [r for r in el if int(r['seed']) == s and int(r['client']) == k][0]
                ok &= int(row['fit_negatives' if c == 0 else 'fit_positives']) == base[k]
        for k in range(10):
            row = [r for r in el if int(r['seed']) == s and int(r['client']) == k][0]
            ok &= (row['eligible'] == '1') == (int(row['fit_positives']) >= 10 and int(row['fit_negatives']) >= 10)
    T('M1 eligibility csv equals an independent largest-remainder recomputation and the >=10/>=10 rule', ok)
    T('M2 client 0 ineligible in every seed (about 1% of positives -> < 10 FIT positives)', all(r['eligible'] == '0' for r in el if r['client'] == '0'))
    sc = list(csv.DictReader(open(W/'o_mixed'/'e1_scores.csv')))
    a_all = [r for r in sc if r['variant'] == 'FedTemp_all' and r['arm'] == 'outage' and r['round'] == '40']
    a_pre = [r for r in sc if r['variant'] == 'FedTemp_present' and r['arm'] == 'outage' and r['round'] == '40']
    T('M3 FedTemp_all uses 9 eligible of 10; FedTemp_present uses 6 eligible of 6 (client 0 is present and ineligible -> 5 of 6)',
      all(r['n_eligible'] == '9' and r['n_participants'] == '10' for r in a_all) and all(r['n_participants'] == '6' and r['n_eligible'] == '5' and r['eligible_ids'] == '5 6 7 8 9' for r in a_pre),
      f"{[ (r['n_eligible'], r['n_participants'], r['eligible_ids']) for r in a_pre]}")
    # FedTemp A equals an independent mean of Baseline A fit_scale on the eligible shards
    mem = np.load(W/'o_mixed'/'e1_assignment_seed92.npz')['fit_member']
    r0 = np.random.default_rng(92); yv = (r0.random(NV) < 0.2).astype(np.float32); perm = r0.permutation(NV); fi = np.sort(perm[:NF])
    pf = np.load(root/'control'/'seed_92'/'standard'/'round_probs.npz')['probs_fit'][39].astype(np.float64)
    refA = float(np.mean([BA.fit_scale(pf[mem == k], yv[fi][mem == k])[0] for k in range(1, 10)]))
    got = [float(r['A']) for r in sc if r['variant'] == 'FedTemp_all' and r['arm'] == 'control' and r['round'] == '40' and r['seed'] == '92'][0]
    T('M4 FedTemp_all A equals the independent unweighted mean over the 9 eligible shards (exact)', got == refA, f'{got!r} vs {refA!r}')
    T('M5 FedBin rows have no eligibility fields (uses all shards)', all(r['n_eligible'] == '' for r in sc if r['variant'].startswith('FedBin')))
    T('M6 report lists eligibility section [6] and the eligible-set limitation', '[6] FedTemp eligibility' in (W/'o_mixed'/'e1_report.txt').read_text() and 'different eligible sets' in (W/'o_mixed'/'e1_report.txt').read_text())

# ---------------------------------------------------------------- boundary exclusion inside a run
def tw_boundary(seed, arm, fit_idx, yv, pf_, rr, sizes):
    if seed != 92: return pf_
    mem, _ = E.assign_fit(yv[fit_idx].astype(np.float64), E.class_counts_from_config({'client_sizes': sizes, 'client_positive_rate': rr}), seed)
    pf_ = pf_.copy(); m = mem == 7
    pf_[:, m] = np.where(yv[fit_idx][m] == 1, 0.999, 0.001)[None, :]
    return pf_
root = build(W/'bound', seeds, tweak=tw_boundary)
rc = run(E, args(root, W/'o_bound', seeds)); T('B0 runs with a boundary-fit shard', rc == 0, str(rc))
if rc == 0:
    sc = list(csv.DictReader(open(W/'o_bound'/'e1_scores.csv')))
    r = [x for x in sc if x['variant'] == 'FedTemp_all' and x['arm'] == 'outage' and x['round'] == '40' and x['seed'] == '92'][0]
    T('B1 boundary shard 7 is excluded, counted, reason recorded; n_used = n_eligible - 1', r['excluded_ids'] == '7' and r['n_used'] == '9' and r['n_eligible'] == '10' and 'boundary' in r['exclusion_reasons'], str(r['exclusion_reasons']))
    r2 = [x for x in sc if x['variant'] == 'FedTemp_all' and x['arm'] == 'outage' and x['round'] == '40' and x['seed'] == '102'][0]
    T('B2 other seeds unaffected', r2['excluded_ids'] == '' and r2['n_used'] == '10')

# ---------------------------------------------------------------- no usable participant -> missing (one seed, then all seeds)
r_low = [0.5]*4 + [0.0]*0
def rates_for(low_seeds): return {s: ([0.2] + [0.5]*4 + [0.002]*5 if s in low_seeds else [0.2]*10) for s in seeds}
# absent = clients 1-4 (rate 0.5); present = 0 (0.2), 5-9 (0.002). Make client 0 tiny too so no present client is eligible.
def rates_for(low_seeds): return {s: ([0.001] + [0.5]*4 + [0.001]*5 if s in low_seeds else [0.2]*10) for s in seeds}
root = build(W/'miss1', seeds, rates_for({112}))
rc = run(E, args(root, W/'o_miss1', seeds)); T('N0 runs when one seed has no eligible present participant', rc == 0, str(rc))
if rc == 0:
    sc = list(csv.DictReader(open(W/'o_miss1'/'e1_scores.csv')))
    r = [x for x in sc if x['variant'] == 'FedTemp_present' and x['arm'] == 'outage' and x['round'] == '40' and x['seed'] == '112'][0]
    T('N1 FedTemp_present is missing (NaN) with n_used 0, not imputed', r['n_used'] == '0' and r['A'] == 'nan' and r['citl'] == 'nan' and r['n_eligible'] == '0', str((r['A'], r['citl'])))
    r = [x for x in sc if x['variant'] == 'FedTemp_all' and x['arm'] == 'outage' and x['round'] == '40' and x['seed'] == '112'][0]
    T('N2 FedTemp_all of the same seed is still defined', r['A'] != 'nan' and int(r['n_used']) > 0)
    pe = list(csv.DictReader(open(W/'o_miss1'/'e1_paired_effects.csv')))
    c2 = [x for x in pe if x['contrast'].startswith('PRIMARY C2') and x['variant'] == 'FedTemp'][0]
    T('N3 PRIMARY C2 uses the 2 finite seeds, and says 1 seed was missing', c2['n'] == '2' and 'missing seeds (non-finite, not imputed): 1' in c2['note'], c2['note'])
    T('N4 per_seed keeps the NaN visible', 'nan' in c2['per_seed'])
    shr = [x for x in pe if x['contrast'] == E.SHARE_CONTRAST and x['variant'] == 'FedTemp_present'][0]
    T('N5 share row for FedTemp_present: n = 2 and note records the missing seed', shr['n'] == '2' and 'missing seeds' in shr['note'])
    T('N6 the run still checks present==all elsewhere (checks file has no FAIL)', 'FAIL' not in (W/'o_miss1'/'e1_checks.txt').read_text())
root = build(W/'missall', seeds, rates_for(set(seeds)))
rc = run(E, args(root, W/'o_missall', seeds)); T('N7 runs when NO seed has an eligible present participant', rc == 0, str(rc))
if rc == 0:
    pe = list(csv.DictReader(open(W/'o_missall'/'e1_paired_effects.csv')))
    c2 = [x for x in pe if x['contrast'].startswith('PRIMARY C2') and x['variant'] == 'FedTemp'][0]
    T('N8 all seeds missing -> contrast reported with n = 0 and NaN statistics (no crash, no imputation)', c2['n'] == '0' and c2['mean'] == 'nan' and c2['p_signflip'] == 'nan', str(c2['n']))

# ---------------------------------------------------------------- refusals
def refuse(name, argv, must_not_exist):
    rc = run(E, argv); T(f'X {name}: refused', rc != 0 and not Path(must_not_exist).exists(), f'rc={rc}')
root = W/'all_elig'
refuse('alpha 0.3 not allowed', args(root, W/'x1', seeds, alpha='0.3'), W/'x1')
refuse('alpha mismatch with partition_file folder', args(root, W/'x2', seeds, alpha='0.2'), W/'x2')
refuse('development seed 172', ['--alpha', '0.5', '--arm', f'outage={root}/outage', '--arm', f'control={root}/control', '--baseline-a-scores', str(root/'ba_scores.csv'),
        '--baseline-a-paired', str(root/'ba_paired.csv'), '--project-root', str(root), '--seeds', '172', '--out-dir', str(W/'x3'), '--module-dir', str(MOD)], W/'x3')
refuse('non-confirmatory seed 42 without the test flag', ['--alpha', '0.5', '--arm', f'outage={root}/outage', '--arm', f'control={root}/control', '--baseline-a-scores', str(root/'ba_scores.csv'),
        '--baseline-a-paired', str(root/'ba_paired.csv'), '--project-root', str(root), '--seeds', '42', '--out-dir', str(W/'x4'), '--module-dir', str(MOD)], W/'x4')
refuse('duplicate seeds', args(root, W/'x5', [92, 92]), W/'x5')
refuse('placebo arm', ['--alpha', '0.5', '--arm', f'placebo={root}/outage', '--arm', f'control={root}/control', '--baseline-a-scores', str(root/'ba_scores.csv'),
        '--baseline-a-paired', str(root/'ba_paired.csv'), '--project-root', str(root), '--seeds', '92', '--out-dir', str(W/'x6'), '--module-dir', str(MOD), '--allow-nonconfirmatory-seeds'], W/'x6')
rc = run(E, args(root, W/'o_conf', seeds)); T('X existing out-dir refused', rc != 0)
shutil.rmtree(W/'badmod', ignore_errors=True); shutil.copytree(MOD, W/'badmod'); (W/'badmod'/'baseline_a_temperature_scaling.py').write_text((MOD/'baseline_a_temperature_scaling.py').read_text()+'\n#x\n')
refuse('changed baseline module', args(root, W/'x7', seeds)[:-3] + ['--module-dir', str(W/'badmod'), '--allow-nonconfirmatory-seeds'], W/'x7')
def mutated(name, fn, needle=None):
    r_ = W/f'mut_{name}'; shutil.copytree(root, r_)
    fn(r_)
    out = W/f'xo_{name}'; rc = run(E, args(r_, out, seeds)); T(f'X {name}: stops, nothing written', rc != 0 and not out.exists(), f'rc={rc}'[:140])
def m_testloaded(r): p = r/'control'/'seed_92'/'config.json'; c = json.loads(p.read_text()); c['test_data_loaded'] = True; p.write_text(json.dumps(c))
def m_hist(r):
    p = r/'outage'/'seed_92'/'standard'/'history.csv'; rows = list(csv.DictReader(open(p))); rows[39]['available_clients'] = '0 1 2 3 4 5 6 7 8 9'
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['round', 'available_clients']); w.writeheader(); w.writerows(rows)
def m_split(r):
    p = r/'outage'/'seed_92'/'standard'/'labels_and_split.npz'; z = dict(np.load(p)); z['ev_idx'] = z['ev_idx'][::-1].copy(); np.savez(p, **z)
def m_rawba(r):
    rows = list(csv.DictReader(open(r/'ba_scores.csv')))
    for x in rows:
        if x['arm'] == 'control' and x['seed'] == '92' and x['round'] == '40' and x['variant'] == 'raw': x['citl'] = '0.5'
    with open(r/'ba_scores.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def m_dh(r):
    rows = list(csv.DictReader(open(r/'ba_paired.csv')))
    for x in rows:
        if x['variant'] == 'raw': x['per_seed'] = '92:0.5;102:0.5;112:0.5'
    with open(r/'ba_paired.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def m_rate(r):
    for arm in ('outage', 'control'):
        p = r/arm/'seed_92'/'config.json'; c = json.loads(p.read_text()); c['client_positive_rate'][3] = 0.1234567; p.write_text(json.dumps(c))
def m_testkey(r): p = r/'control'/'seed_92'/'standard'/'round_probs.npz'; z = dict(np.load(p)); z['probs_test'] = np.zeros(2); np.savez(p, **z)
def m_sched(r): (r/'sch'/'s.json').write_text(json.dumps({str(x): [0, 1, 2, 3, 4] for x in range(21, 41)}))
for nm, fn in (('test_data_loaded', m_testloaded), ('history_vs_schedule', m_hist), ('split_differs', m_split), ('baseline_a_raw_mismatch', m_rawba),
               ('copied_DH_mismatch', m_dh), ('unreconstructable_rate', m_rate), ('test_key', m_testkey), ('schedule_hash', m_sched)):
    mutated(nm, fn)
print(); print(res.count(False), 'failed of', len(res)); sys.exit(1 if res.count(False) else 0)
