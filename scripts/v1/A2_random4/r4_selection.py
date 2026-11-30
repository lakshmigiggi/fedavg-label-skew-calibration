"""Amendment A2 random-four (R) selection rule: reference implementation (frozen with the amendment by SHA-256).

The rule depends ONLY on three integers (domain tag, alpha code, seed). It reads no file and accepts no partition,
label, prevalence, size, schedule or outcome information.

  DOMAIN      = int.from_bytes(b"BRFSS-R4", "big") = 4778959478285226548 (0x42524653532D5234)
  ALPHA_CODE  = {"0.2": 200, "0.5": 500, "1": 1000}         alpha x 1000 as an integer (injective on the three levels)
  SUBSETS     = list(itertools.combinations(range(10), 4))  210 four-client subsets, lexicographic order
  generator   = numpy.random.Generator(numpy.random.PCG64(numpy.random.SeedSequence([DOMAIN, alpha_code, seed])))
  index       = int(generator.integers(0, 210))             one draw; Generator.integers uses an unbiased bounded method
  R(alpha, s) = SUBSETS[index]

Safety: calling select_subset with the real DOMAIN raises unless allow_real=True. Only the G-R1 schedule generator
(after approval) may pass allow_real=True; tests use other domain tags and never see a real selection.
"""
import itertools

import numpy as np

DOMAIN = int.from_bytes(b'BRFSS-R4', 'big')
ALPHA_CODE = {'0.2': 200, '0.5': 500, '1': 1000}
SEEDS = (92, 102, 112, 122, 132, 142, 152, 162)
N_CLIENTS = 10
K = 4
SUBSETS = list(itertools.combinations(range(N_CLIENTS), K))


def entropy_key(domain, alpha_code, seed):
    for v in (domain, alpha_code, seed):
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise TypeError(f'key components must be non-negative Python ints, got {v!r}')
    return [domain, alpha_code, seed]


def make_generator(domain, alpha_code, seed):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy_key(domain, alpha_code, seed))))


def select_index(domain, alpha_code, seed, *, allow_real=False):
    if domain == DOMAIN and not allow_real:
        raise PermissionError('real DOMAIN refused: real R selections are generated only at G-R1 after approval')
    idx = int(make_generator(domain, alpha_code, seed).integers(0, len(SUBSETS)))
    if not 0 <= idx < len(SUBSETS):
        raise AssertionError('index out of range')
    return idx


def select_subset(domain, alpha_code, seed, *, allow_real=False):
    return SUBSETS[select_index(domain, alpha_code, seed, allow_real=allow_real)]
