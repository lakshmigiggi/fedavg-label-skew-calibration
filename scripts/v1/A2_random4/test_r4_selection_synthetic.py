"""Synthetic-only validation of r4_selection.py (Amendment A2, task 5). It never draws with the real DOMAIN.

Checks: integer compatibility of the key, equivalence to numpy.random.default_rng(list), deterministic regeneration
(also in a fresh process), valid indices, injective alpha coding and distinct (alpha, seed) keys for the 24 real cells
(compared as integer KEYS only; no draw is made for them), the real-domain guard, and distributional SANITY checks
with test domain tags. Distributional checks are software sanity checks, not proofs of statistical independence.
Writes nothing; prints a report. Exit code 0 only if every check passes.
"""
import inspect
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r4_selection as S  # noqa: E402

TEST_DOMAIN_A = int.from_bytes(b'TEST-R4A', 'big')
TEST_DOMAIN_B = int.from_bytes(b'TEST-R4B', 'big')
RES = []


def check(name, ok, detail=''):
    RES.append((bool(ok), name, detail))


def main():
    # --- constants and integer compatibility
    check('DOMAIN equals int.from_bytes(b"BRFSS-R4","big") = 4778959478285226548', S.DOMAIN == 4778959478285226548)
    check('DOMAIN fits in an unsigned 64-bit word', 0 <= S.DOMAIN < 2 ** 64)
    check('test domains differ from the real DOMAIN', TEST_DOMAIN_A != S.DOMAIN and TEST_DOMAIN_B != S.DOMAIN)
    ss = np.random.SeedSequence([TEST_DOMAIN_A, 200, 92])
    check('SeedSequence keeps the integer key exactly', list(ss.entropy) == [TEST_DOMAIN_A, 200, 92], str(ss.entropy))
    for bad in (-1, 1.5, '92', True):
        try:
            S.entropy_key(TEST_DOMAIN_A, 200, bad)
            check(f'key rejects {bad!r}', False)
        except TypeError:
            check(f'key rejects {bad!r}', True)
    # --- subset table
    check('210 subsets', len(S.SUBSETS) == 210)
    check('subsets unique, size 4, ids 0..9, sorted, lexicographic',
          len(set(S.SUBSETS)) == 210 and all(len(set(t)) == 4 and list(t) == sorted(t) and 0 <= min(t) and max(t) <= 9
                                              for t in S.SUBSETS) and S.SUBSETS == sorted(S.SUBSETS)
          and S.SUBSETS == list(combinations(range(10), 4)))
    # --- generator construction
    g1 = S.make_generator(TEST_DOMAIN_A, 500, 112)
    g2 = np.random.default_rng([TEST_DOMAIN_A, 500, 112])
    check('explicit PCG64(SeedSequence(key)) equals default_rng(key) (same 1000 draws)',
          np.array_equal(g1.integers(0, 210, 1000), g2.integers(0, 210, 1000)))
    check('bit generator is PCG64', type(S.make_generator(TEST_DOMAIN_A, 1, 1).bit_generator).__name__ == 'PCG64')
    # --- determinism and validity on synthetic keys
    keys = [(d, a, s) for d in (TEST_DOMAIN_A, TEST_DOMAIN_B) for a in (200, 500, 1000) for s in S.SEEDS]
    first = [S.select_index(*k) for k in keys]
    second = [S.select_index(*k) for k in keys]
    check('deterministic regeneration in-process (48 synthetic keys)', first == second)
    code = ('import sys; sys.path.insert(0, r"%s"); import r4_selection as S; '
            'print(",".join(str(S.select_index(d,a,s)) for d,a,s in %r))' % (HERE, keys))
    out = subprocess.run([sys.executable, '-I', '-B', '-c', code], capture_output=True, text=True)
    fresh = [int(x) for x in out.stdout.strip().split(',')] if out.returncode == 0 else None
    check('deterministic regeneration in a fresh interpreter process', fresh == first, out.stderr[-200:])
    check('all synthetic indices valid (0..209)', all(0 <= i < 210 for i in first))
    check('select_subset returns SUBSETS[select_index]',
          all(S.select_subset(*k) == S.SUBSETS[i] for k, i in zip(keys, first)))
    # --- real-cell keys: distinctness only (no draw)
    real_keys = [tuple(S.entropy_key(S.DOMAIN, S.ALPHA_CODE[a], s)) for a in ('0.2', '0.5', '1') for s in S.SEEDS]
    check('alpha coding injective (200, 500, 1000)', len(set(S.ALPHA_CODE.values())) == 3)
    check('24 real (alpha, seed) keys are pairwise distinct', len(set(real_keys)) == 24)
    states = {}
    for a in (200, 500, 1000):
        for s in S.SEEDS:
            states[(a, s)] = tuple(np.random.SeedSequence([TEST_DOMAIN_A, a, s]).generate_state(4).tolist())
    check('distinct keys give distinct SeedSequence states (24 cells, test domain)', len(set(states.values())) == 24)
    # --- guard
    try:
        S.select_index(S.DOMAIN, 200, 92)
        check('real DOMAIN refused without allow_real', False)
    except PermissionError:
        check('real DOMAIN refused without allow_real', True)
    src = inspect.getsource(S)
    sig = list(inspect.signature(S.select_index).parameters)
    check('selection takes only (domain, alpha_code, seed[, allow_real])', sig == ['domain', 'alpha_code', 'seed', 'allow_real'])
    check('selection module performs no file input', not any(t in src for t in ('open(', 'np.load', 'read_text', 'json.load', 'csv.')))
    # --- distributional sanity checks (synthetic domain, 210,000 keys)
    n = 210000
    idx = np.array([S.select_index(TEST_DOMAIN_B, 7, s) for s in range(n)])
    counts = np.bincount(idx, minlength=210)
    chi = stats.chisquare(counts)
    check('SANITY: index counts consistent with uniform over 210 (chi-square p > 0.001)', chi.pvalue > 0.001,
          f'chi2={chi.statistic:.1f}, p={chi.pvalue:.3f}')
    member = np.zeros(10)
    for i, c in enumerate(counts):
        for j in S.SUBSETS[i]:
            member[j] += c
    incl = member / n
    check('SANITY: each client absent with frequency 0.4 +/- 0.005', np.all(np.abs(incl - 0.4) < 0.005), np.round(incl, 4).tolist())
    ref = {0, 1, 2, 3}
    ov = np.array([len(ref & set(S.SUBSETS[i])) for i in idx])
    check('SANITY: mean overlap with a fixed 4-set = 1.6 +/- 0.01 (hypergeometric)', abs(ov.mean() - 1.6) < 0.01, f'{ov.mean():.4f}')
    lag = np.corrcoef(idx[:-1], idx[1:])[0, 1]
    check('SANITY: lag-1 correlation of indices over consecutive seeds |r| < 0.01', abs(lag) < 0.01, f'{lag:.5f}')
    # alpha-code independence sanity: same seeds, different alpha codes -> agreement rate ~ 1/210
    agree = np.mean([S.select_index(TEST_DOMAIN_B, 200, s) == S.select_index(TEST_DOMAIN_B, 500, s) for s in range(20000)])
    check('SANITY: agreement between alpha codes 200 and 500 at the same seed ~ 1/210 (< 0.01)', agree < 0.01, f'{agree:.5f}')

    print(f'numpy {np.__version__} | python {sys.version.split()[0]}')
    for ok, name, detail in RES:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f'  [{detail}]' if detail else ''))
    nf = sum(1 for ok, _, _ in RES if not ok)
    print(f'\n{len(RES)} checks, {nf} failed')
    return 0 if nf == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
