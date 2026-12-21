"""Crash-test v6 on FAKE trials (random-walk heading, random fluorescence). No real TE values used."""
import os, sys, numpy as np
os.environ["COMPASS_FIT_V6_OUT"] = "/tmp/v6_dry"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_experiment_v6 as R
real, _ = R.v3.load_eb_trials()
rng = np.random.default_rng(1)
fake = []
for i, (fly, split) in enumerate([(101, 'train'), (102, 'train'), (103, 'train'), (201, 'test'), (202, 'test'), (203, 'test')]):
    for tri in range(2):
        tmpl = real[i]; T = 400
        t = np.arange(T) * 0.092
        ang = np.angle(np.exp(1j * np.cumsum(rng.normal(0, 0.15, T))))
        epg = rng.random((T, tmpl['epg'].shape[1]))
        fake.append(dict(tmpl, fly=f'Fly {fly}', trial=f'Trial{tri+1}', split=split, t=t, angle=ang, epg=epg, pen=epg.copy()))
R.v3.load_eb_trials = lambda: (fake, {f: R.v1.fly_alignment([x for x in fake if x['fly'] == f]) for f in {x['fly'] for x in fake}})
R.require_freeze = lambda: ("dry", "dry")
R.R5.SEEDS = [0, 1]; R.R5.TAU_GRID = (0.05, 0.1); R.S2_SEEDS = [0, 1]; R.S2_JSCALE = (1.0,)
force = len(sys.argv) > 1
if force:  # force Stage 2 path for crash-testing
    orig = R.run_stage1
    def rs(*a, **k):
        res = orig(*a, **k)
        return res
    R.run_stage1 = rs
    R.ORACLE_TOL = 1e9; R.NULL_ABS_MAX = 1e9
    _b = R.boot
    R.boot = lambda a, b: dict(_b(a, b), chem_better=True)
    # relax window by monkeypatching via summary gate: easiest -> call stage2 directly after main
R.main()
if force:
    trials, al = R.v3.load_eb_trials()
    tr = [t for t in trials if t['split'] == 'train']; te = [t for t in trials if t['split'] == 'test']
    blk = R.run_stage2(tr, te, al, 0.2, dict(tau=0.05, pol=1))
    print("S2 OK", blk["win"], blk["n_d7_epg_edges"], blk["n_d7_pen_edges"])
