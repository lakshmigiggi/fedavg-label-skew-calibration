"""Shared G-R2 definitions: frozen references, cell binding and hash checks (Amendment A2 v1.0, addendum A2-F2).

Every path and expected hash lives in a Config object, so the synthetic tests run the same code on fixture trees.
Cells are identified by (alpha, seed, partition path + SHA-256, schedule path + SHA-256), never by schedule hash alone:
two different cells may legitimately have byte-identical schedule files (A2-F2 freeze record).
"""
import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ALPHAS = ('0.2', '0.5', '1')
SEEDS = (92, 102, 112, 122, 132, 142, 152, 162)
OUTAGE_ROUNDS = tuple(range(21, 41))
CKPT_ROUNDS = (20, 40, 41, 45, 50, 60)
EXPECTED_FIXED_ARGS = ['--mode', 'standard', '--no-test', '--log-corrections', '--heldout-eval', '--save-round-arrays',
                       '--rounds', '60', '--local-epochs', '3', '--batch-size', '128', '--lr', '0.001', '--optimizer', 'adam',
                       '--freeze-round', '20', '--count-drift-sigma', '0']
FORBIDDEN = ('--force', '--legacy-rng', '--test')
RUN_FILES = ('config.json', 'standard/history.csv', 'standard/round_probs.npz', 'standard/labels_and_split.npz',
             'standard/summary.json', 'standard/round_calibration.csv', 'standard/client_round_stats.csv') + tuple(
    f'standard/ckpt_r{r}.pt' for r in CKPT_ROUNDS)


class Refuse(Exception):
    """Any unexpected state: the caller must stop (fail closed)."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


@dataclass
class Config:
    project: Path
    brfss: Path
    training_script: Path
    training_script_sha: str
    frozen_launcher: Path
    frozen_launcher_sha: str
    amendment: Path
    amendment_sha: str
    addendum: Path
    addendum_sha: str
    manifest: Path
    manifest_sha: str
    gc1_listing: Path
    gc1_listing_sha: str
    labels_sha: str
    python_exe: Path
    r_runs_root: Path          # <brfss>\results_alpha\runs_v8_random4  (out-root per alpha = r_runs_root\a<alpha>)
    log_dir: Path              # <brfss>\gr2_logs_random4
    archive_root: Path         # <brfss>\results_alpha\_gr2_incomplete
    h_root: Path
    control_root: Path
    partition_root: Path       # <brfss>\results_alpha_confirm
    schedule_root: Path        # <brfss>\results_alpha_random4
    extra: dict = field(default_factory=dict)

    def rel(self, p):
        return os.path.relpath(Path(p), self.project)


def real_config():
    here = Path(__file__).resolve().parent
    brfss = here.parent
    project = brfss.parents[1]
    gr1 = brfss / 'gr1_random4_schedules_2026-10-31'
    return Config(
        project=project, brfss=brfss,
        training_script=brfss / 'run_fedavg_control_v8.py',
        training_script_sha='67b9250980fa9a9aebb0a9ebe72b283bde9685d9b6ff23252b88b7a1419a58e9',
        frozen_launcher=brfss / 'run_confirmatory_batch.py',
        frozen_launcher_sha='5a312fb4249b3c62937db596ff5ba49fbfdb0419de17ca07334d4cc936e84fc2',
        amendment=brfss / 'amendment_A2_random4_2026-10-31' / 'amendment_A2_random4_v1.0_2026-10-31.md',
        amendment_sha='5e4b7d55ec3d895c571001bf360fd29c3e7aa85e1834cb4fe99c58cfec860d46',
        addendum=gr1 / 'addendum_A2-F2_2026-10-31.md',
        addendum_sha='b6f04e20255f6b8702389438cbb9e28a62161d393642c2860c20e3ea6760c7df',
        manifest=gr1 / 'A2-F2_manifest.csv',
        manifest_sha='12165983d87809195f247d8717eef2049dd9fbf36c81bf4b139b2490350aef2a',
        gc1_listing=brfss / 'gc1_hashes_full.txt',
        gc1_listing_sha='e8f6f086241d95ee756af6fc523c4e70028f1690d1ab1482498be2743db94a5c',
        labels_sha='fcae895e9769a413d2ebb3a04c767f7b0b267e4991fe93691b4c78998bb38dcf',
        python_exe=project / 'venv' / 'Scripts' / 'python.exe',
        r_runs_root=brfss / 'results_alpha' / 'runs_v8_random4',
        log_dir=brfss / 'gr2_logs_random4',
        archive_root=brfss / 'results_alpha' / '_gr2_incomplete',
        h_root=brfss / 'results_alpha' / 'runs_v8_confirm_outage',
        control_root=brfss / 'results_alpha' / 'runs_v8_confirm_control',
        partition_root=brfss / 'results_alpha_confirm',
        schedule_root=brfss / 'results_alpha_random4',
    )


@dataclass
class Cell:
    alpha: str
    seed: int
    partition: Path
    partition_sha: str
    schedule: Path
    schedule_sha: str
    absent: tuple
    available: list
    h_run: Path
    control_run: Path
    row: dict

    @property
    def key(self):
        return (self.alpha, self.seed)

    @property
    def tag(self):
        return f'a{self.alpha} seed {self.seed}'


def out_root(cfg, cell):
    return cfg.r_runs_root / f'a{cell.alpha}'


def seed_dir(cfg, cell):
    return out_root(cfg, cell) / f'seed_{cell.seed}'


def log_path(cfg, cell):
    return cfg.log_dir / f'random4_a{cell.alpha}_seed{cell.seed}.log'


def verify_frozen_files(cfg):
    """Hashes of protocol, addendum, manifest, G-C1 listing, training script and frozen launcher. Raises Refuse."""
    for name, p, h in (('amendment A2 v1.0', cfg.amendment, cfg.amendment_sha), ('addendum A2-F2', cfg.addendum, cfg.addendum_sha),
                       ('A2-F2 manifest', cfg.manifest, cfg.manifest_sha), ('G-C1 listing', cfg.gc1_listing, cfg.gc1_listing_sha),
                       ('training script', cfg.training_script, cfg.training_script_sha),
                       ('frozen launcher', cfg.frozen_launcher, cfg.frozen_launcher_sha)):
        if not Path(p).is_file():
            raise Refuse(f'{name} missing: {p}')
        got = sha256(p)
        if got != h:
            raise Refuse(f'{name} SHA-256 {got} != frozen {h}')


def frozen_fixed_args(cfg):
    """FIXED_ARGS read textually from the hash-checked frozen launcher (not imported, not executed)."""
    txt = Path(cfg.frozen_launcher).read_text(encoding='utf-8')
    m = re.search(r"^FIXED_ARGS = (\[.*?\])\s*$", txt, flags=re.S | re.M)
    if not m:
        raise Refuse('FIXED_ARGS not found in the frozen launcher')
    import ast
    args = ast.literal_eval(m.group(1))
    if args != EXPECTED_FIXED_ARGS:
        raise Refuse(f'frozen launcher FIXED_ARGS differ from A2.2: {args}')
    return args


def load_gc1(cfg):
    out = {}
    for line in Path(cfg.gc1_listing).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            h, p = line.strip().split('  ', 1)
            out[(Path(p).parent.name, Path(p).name)] = h.lower()
    return out


def load_cells(cfg, check_files=True):
    """Parse and bind the 24 cells of the frozen manifest. Raises Refuse on any unknown, missing, duplicate or mismatched cell."""
    with open(cfg.manifest, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    seen, cells = set(), {}
    for r in rows:
        key = (r.get('alpha'), int(r.get('seed', -1)) if str(r.get('seed', '')).lstrip('-').isdigit() else None)
        if key[0] not in ALPHAS or key[1] not in SEEDS:
            raise Refuse(f'unknown cell in manifest: {key}')
        if key in seen:
            raise Refuse(f'duplicate cell in manifest: {key}')
        seen.add(key)
        a, s = key
        part = cfg.partition_root / f'a{a}' / f'brfss_client_partitions_seed{s}.npz'
        sched = cfg.project / r['schedule_file']
        exp_sched = cfg.schedule_root / f'a{a}' / f'schedule_seed{s}_random4_k4_r21-40.json'
        if Path(os.path.normcase(os.path.abspath(sched))) != Path(os.path.normcase(os.path.abspath(exp_sched))):
            raise Refuse(f'{a}/{s}: manifest schedule path {r["schedule_file"]} is not the path bound to this cell')
        absent = tuple(int(x) for x in r['absent_R'].split())
        avail = [int(x) for x in r['available_R'].split()]
        if len(absent) != 4 or len(set(absent)) != 4 or not all(0 <= c <= 9 for c in absent) or list(absent) != sorted(absent):
            raise Refuse(f'{a}/{s}: invalid absent set {absent}')
        if avail != [c for c in range(10) if c not in absent]:
            raise Refuse(f'{a}/{s}: available set is not the complement of the absent set')
        cells[key] = Cell(a, s, part, r['partition_sha256'], sched, r['schedule_sha256'], absent, avail,
                          cfg.h_root / f'a{a}' / f'seed_{s}', cfg.control_root / f'a{a}' / f'seed_{s}', r)
    missing = [(a, s) for a in ALPHAS for s in SEEDS if (a, s) not in cells]
    if missing:
        raise Refuse(f'missing cells in manifest: {missing}')
    if check_files:
        gc1 = load_gc1(cfg)
        for c in cells.values():
            verify_cell_inputs(cfg, c, gc1)
    return [cells[(a, s)] for a in ALPHAS for s in SEEDS]


def verify_cell_inputs(cfg, c, gc1):
    """Partition and schedule bound to the cell by path AND hash; schedule content equals the frozen selection."""
    if not c.partition.is_file():
        raise Refuse(f'{c.tag}: partition missing {c.partition}')
    ph = sha256(c.partition)
    if ph != c.partition_sha or gc1.get((f'a{c.alpha}', c.partition.name)) != ph:
        raise Refuse(f'{c.tag}: partition hash {ph} does not match manifest/G-C1')
    if not c.schedule.is_file():
        raise Refuse(f'{c.tag}: schedule missing {c.schedule}')
    sh = sha256(c.schedule)
    if sh != c.schedule_sha:
        raise Refuse(f'{c.tag}: schedule hash {sh} != manifest {c.schedule_sha}')
    txt = c.schedule.read_text(encoding='ascii')
    d = json.loads(txt)
    if list(d) != [str(r) for r in OUTAGE_ROUNDS] or any(v != c.available for v in d.values()) or json.dumps(d) != txt:
        raise Refuse(f'{c.tag}: schedule content/format differs from the frozen selection')
    ccfg = json.loads((c.control_run / 'config.json').read_text(encoding='utf-8'))
    hcfg = json.loads((c.h_run / 'config.json').read_text(encoding='utf-8'))
    for nm, x in (('control', ccfg), ('H', hcfg)):
        if x.get('partition_sha256') != c.partition_sha or x['args'].get('seed') != c.seed:
            raise Refuse(f'{c.tag}: {nm} config is not bound to this partition/seed')
        if os.path.normcase(x['args'].get('partition_file', '')) != os.path.normcase(cfg.rel(c.partition)):
            raise Refuse(f'{c.tag}: {nm} config partition_file differs from the bound partition path')
    for nm, p, h in (('H round_probs', c.h_run / 'standard' / 'round_probs.npz', c.row['H_round_probs_sha256']),
                     ('H config', c.h_run / 'config.json', c.row['H_config_sha256']),
                     ('control round_probs', c.control_run / 'standard' / 'round_probs.npz', c.row['control_round_probs_sha256']),
                     ('control config', c.control_run / 'config.json', c.row['control_config_sha256'])):
        if sha256(p) != h:
            raise Refuse(f'{c.tag}: {nm} changed since A2-F2 ({p})')


def build_command(cfg, cell, fixed_args):
    cmd = [str(cfg.python_exe), cfg.rel(cfg.training_script), *fixed_args, '--seed', str(cell.seed),
           '--partition-file', cfg.rel(cell.partition), '--out-root', cfg.rel(out_root(cfg, cell)),
           '--schedule-file', cfg.rel(cell.schedule)]
    bad = [t for t in cmd if t in FORBIDDEN]
    if bad:
        raise Refuse(f'forbidden option in command: {bad}')
    return cmd


# ------------------------------------------------------------------ run-state classification (interruption policy)
def parse_log(path):
    txt = Path(path).read_text(encoding='utf-8', errors='replace')
    exits = re.findall(r'^EXIT CODE (-?\d+)\s*$', txt, flags=re.M)
    return {'text': txt, 'has_header': txt.startswith('GR2 RANDOM4 RUN LOG'), 'exits': [int(x) for x in exits]}


def outputs_complete(sd):
    if not all((sd / f).is_file() for f in RUN_FILES):
        return False
    with open(sd / 'standard' / 'history.csv', newline='', encoding='utf-8') as f:
        return sum(1 for _ in csv.DictReader(f)) == 60


def classify(cfg, cell):
    """planned | complete | interrupted | failed | ambiguous (with reason)."""
    sd, lg = seed_dir(cfg, cell), log_path(cfg, cell)
    sd_exists, lg_exists = sd.exists(), lg.exists()
    if not sd_exists and not lg_exists:
        return 'planned', ''
    if sd_exists and not lg_exists:
        return 'ambiguous', 'output folder exists without a run log'
    info = parse_log(lg)
    if not info['has_header']:
        return 'ambiguous', 'run log lacks the G-R2 header'
    if len(info['exits']) > 1:
        return 'ambiguous', 'run log has more than one EXIT CODE line'
    if len(info['exits']) == 1:
        if info['exits'][0] != 0:
            return 'failed', f'exit code {info["exits"][0]}'
        if sd_exists and outputs_complete(sd):
            return 'complete', ''
        return 'ambiguous', 'exit code 0 but outputs incomplete or missing'
    if sd_exists and (sd / 'standard' / 'summary.json').exists():
        return 'ambiguous', 'no EXIT CODE line but summary.json exists'
    return 'interrupted', 'run log has no EXIT CODE line'


def next_attempt(cfg, cell):
    pat = re.compile(rf'^a{re.escape(cell.alpha)}_seed{cell.seed}_attempt(\d+)_')
    ks = [int(m.group(1)) for p in (cfg.archive_root.iterdir() if cfg.archive_root.exists() else []) if (m := pat.match(p.name))]
    return max(ks, default=0) + 1
