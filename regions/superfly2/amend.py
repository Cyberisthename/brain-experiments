"""Amendment arms (male wiring / inspection rules). Imports superfly2 (unchanged) and swaps the circuit.

See PREREG_AMEND.md (frozen). Official path is CPU float64 scipy/numpy.
"""
import os, sys, time, pickle, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import superfly2 as S
import rules as RL
E, V = S.E, S.V
H = S.H
OUT = os.environ.get("OUT_DIR", os.path.join(H, "out_amend"))
os.makedirs(OUT, exist_ok=True)
MALE_CACHE = os.path.join(OUT, "male_circuit.pkl")

MALE_ARMS = {
    "SUPERFLY2_MALE",
    "SUPERFLY2_MALE_RANDWIRE",
    "SUPERFLY3_RULES",
    "SUPERFLY3_RULES_RANDWIRE",
}
RULES_ARMS = {"SUPERFLY3_RULES", "SUPERFLY3_RULES_RANDWIRE"}


def male_circuit():
    if os.path.exists(MALE_CACHE):
        return pickle.load(open(MALE_CACHE, "rb"))
    import male_circuit as MC
    blob = MC.build(0)
    # blob is W, grp, IX, CXT, info (info includes types)
    pickle.dump(blob, open(MALE_CACHE + ".tmp", "wb")); os.replace(MALE_CACHE + ".tmp", MALE_CACHE)
    return blob


def use_circuit(W, grp, IX, CXT):
    """Point empn + superfly2 globals at a different circuit (this process only)."""
    E.W0 = W; E.NN = W.shape[0]; E.GRP = grp; E.IX = {k: v.copy() for k, v in IX.items()}; E.CXT = CXT
    S.W_REAL = W; S.NN = W.shape[0]; S.IX0 = {k: v.copy() for k, v in IX.items()}
    S.DN, S.CX = S.IX0["DN"], S.IX0["CX"]; S.INPUT = np.concatenate([S.IX0["ORN"], S.IX0["VPN"]])


def job(a):
    arm, seed, kw = a
    kw = dict(kw); t = time.time()
    save = kw.pop("save", False)
    if arm not in MALE_ARMS:
        # untouched v2b comparison arms
        if save:
            S.RecEnv.TRAJ = []; S.RecEnv.STATE = None; E.Env = S.RecEnv
        r = V.run_fixed(arm, seed, arm.endswith("+TR"), S.TAU)
        r.pop("curve", None)
        r.update(arm=arm, cfg=dict(kw), sec=time.time() - t)
        if save:
            blob = dict(arm=arm, seed=seed, cfg_kw=kw, traj=S.RecEnv.TRAJ, state=S.RecEnv.STATE, result=r)
            with open(os.path.join(OUT, f"trained_{arm}_seed{seed}.pkl"), "wb") as fh:
                pickle.dump(blob, fh)
        S.uninstall()
        return r

    W, grp, IX, CXT, info = male_circuit()
    use_circuit(W, grp, IX, CXT)
    types = info.get("types")
    if types is None:
        raise RuntimeError("male_circuit info missing types")
    W = S.W_REAL
    rule_info = None
    if arm in RULES_ARMS:
        W = RL.apply(RL.RULES_LOCK, W, seed, types=types)
        rule_info = dict(getattr(RL.apply, "last_info", {}) or {})
    if arm.endswith("RANDWIRE"):
        W = S.randwire(W, np.random.default_rng(777000 + seed))
    cfg_kw = {k: kw[k] for k in ("r_cx", "dmax", "k_cx") if k in kw}
    cfg = S.make_cfg("SUPERFLY2", seed, W=W, **cfg_kw)
    if save:
        S.RecEnv.TRAJ = []; S.RecEnv.STATE = None; E.Env = S.RecEnv
    S.install(cfg)
    r = V.run_fixed(S.BASE_AGENT, seed, True, S.TAU)
    r.pop("curve", None)
    out_cfg = dict(cfg_kw)
    if arm in RULES_ARMS:
        out_cfg["rules"] = "SUPERFLY3_RULES"
        if rule_info:
            out_cfg["rules_info"] = rule_info
    if "N" in info:
        out_cfg["N"] = int(info["N"]); out_cfg["nnz_male"] = int(info["nnz"])
    r.update(arm=arm, cfg=out_cfg, sec=time.time() - t)
    if save:
        blob = dict(arm=arm, seed=seed, cfg_kw=out_cfg, traj=S.RecEnv.TRAJ, state=S.RecEnv.STATE, result=r)
        with open(os.path.join(OUT, f"trained_{arm}_seed{seed}.pkl"), "wb") as fh:
            pickle.dump(blob, fh)
    S.uninstall()
    return r
