"""Super Fly 2 = EMPN v2b agent (imported, NOT edited) + replicated-helpful ingredients.

Wraps /workspace/flybrain/regions/empn/empn_v2b.py:run_fixed by monkeypatching
E.Fly (the fly circuit simulator) and V._feat (readout blocks) inside each worker.
Ingredients (see LESSONS.md / PREREG.md):
  L1 depth-from-input conduction delays (deeper from ORN/VPN input = longer delay)
  L3 per-module time constant (CX slower) + CX specialist readout block (block-normalised)
  L2 E/I kept: real circuit has Dale signs; RANDWIRE twin keeps per-neuron sign+degree
  L4/L5 v2b learner fixes, block-normalised features (inherited)
Base agent: EMPN+SCNC+MGM+TR (== EMPN+SCNC+ALL3+TR behaviourally; CTB/CVB inert).
"""
import os, sys, json, time, pickle
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
EMPN = "/workspace/flybrain/regions/empn"
sys.path.insert(0, EMPN)
import numpy as np, scipy.sparse as sp
from scipy.sparse import csgraph
from scipy.sparse.linalg import eigs
import empn as E
import empn_v2b as V

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "out"); os.makedirs(OUT, exist_ok=True)
TAU = 0.85                     # locked in v2b
BASE_AGENT = "EMPN+SCNC+MGM+TR"
K_CX = 32                      # CX specialist readout dims
W_REAL = E.W0                  # already scaled x0.95 by empn.py
NN = W_REAL.shape[0]
IX0 = {k: v.copy() for k, v in E.IX.items()}
DN, CX = IX0["DN"], IX0["CX"]
INPUT = np.concatenate([IX0["ORN"], IX0["VPN"]])
_orig_feat = V._feat
_orig_Fly = E.Fly


def spec_radius(W):
    return float(abs(eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=20000, tol=1e-6)[0]))


def ff_depth(W):
    """Hop distance from the sensory input set (ORN+VPN) along pre->post edges.
    W is [post, pre]; adjacency for csgraph is A[pre, post]."""
    A = (W.T.tocsr() != 0).astype(float)
    n = A.shape[0]
    src = sp.csr_matrix((np.ones(len(INPUT)), (np.zeros(len(INPUT), int), INPUT)), shape=(1, n + 1))
    G = sp.vstack([sp.hstack([A, sp.csr_matrix((n, 1))]), src]).tocsr()
    d = csgraph.shortest_path(G, directed=True, unweighted=True, indices=[n])[0][:n] - 1
    fin = np.isfinite(d)
    d[~fin] = d[fin].max() + 1
    return d


def delays_from_depth(depth, dmax, rng):
    """Rank by depth (random tie-break), equal-size bins -> delay 1..dmax; deeper = longer."""
    key = depth + rng.uniform(0, 1e-3, len(depth))
    rank = np.argsort(np.argsort(key))
    return 1 + (rank * dmax // len(depth)).astype(int)


def randwire(W, rng):
    """Degree- and Dale-preserving shuffle: permute the postsynaptic end of edges
    within each presynaptic-sign class. Keeps each neuron's out-degree, out-weights,
    sign, and total in-degree; destroys who-talks-to-whom. Re-scaled to W's |lambda|max."""
    C = W.tocoo()
    post, pre, w = C.row.copy(), C.col.copy(), C.data.copy()
    for s in (1.0, -1.0):
        m = np.where(np.sign(w) == s)[0]
        post[m] = rng.permutation(post[m])
    R = sp.csr_matrix((w, (post, pre)), shape=W.shape)
    R.sum_duplicates()
    return (R * (spec_radius(W) / spec_radius(R))).tocsr()


def make_cfg(arm, seed, r_cx=0.7, dmax=3, k_cx=K_CX, W=None):
    rng = np.random.default_rng(777000 + seed)       # separate from agent RNG
    if W is None:
        W = W_REAL if arm != "SUPERFLY2_RANDWIRE" else randwire(W_REAL, rng)
    retain = np.full(NN, 0.5); retain[CX] = r_cx
    Wk = None
    if dmax > 1:
        d = delays_from_depth(ff_depth(W), dmax, rng)
        Wc = W.tocsc()
        Wk = []
        for k in range(1, dmax + 1):
            cols = np.where(d == k)[0]
            M = sp.csc_matrix(W.shape); mask = np.zeros(NN, bool); mask[cols] = True
            D = sp.diags(mask.astype(float))
            Wk.append((Wc @ D).tocsr())
    proj = rng.standard_normal((k_cx, len(CX))) / np.sqrt(len(CX)) if k_cx else None
    return dict(W=W, Wk=Wk, retain=retain, proj=proj, dmax=dmax, k_cx=k_cx)


class SF2Fly(_orig_Fly):
    CFG = None

    def __init__(self, g):
        c = SF2Fly.CFG
        self.W, self.Wk, self.r, self.proj = c["W"], c["Wk"], c["retain"], c["proj"]
        self.dmax = c["dmax"]
        super().__init__(g)              # same RNG draws as empn.Fly (Wi, b, calibration)

    def reset(self):
        self.x = np.zeros(NN)
        self.hist = [self.x] * max(1, self.dmax)

    def step(self, o, reward_in=0.0, threat_in=0.0, extra=None):
        u = self.Wi @ o + self.b
        if extra is not None: u = u + extra
        if reward_in: u[IX0["PAM"]] += reward_in
        if threat_in: u[IX0["PPL"]] += threat_in; u[IX0["OA"]] += threat_in
        for _ in range(6):
            if self.Wk is None:
                inp = self.W @ self.x
            else:
                inp = self.Wk[0] @ self.hist[0]
                for k in range(1, self.dmax):
                    inp = inp + self.Wk[k] @ self.hist[k]
            self.x = self.r * self.x + (1 - self.r) * np.tanh(inp + u)
            if self.Wk is not None:
                self.hist = [self.x] + self.hist[:-1]
        raw = self.x[DN]
        if self.proj is not None:
            raw = np.concatenate([raw, self.proj @ self.x[CX]])
        f = np.clip((raw - self.mu) / self.sd, -5, 5)
        if self.proj is not None:
            f = np.concatenate([f[:len(DN)] / np.sqrt(len(DN)), f[len(DN):] / np.sqrt(self.proj.shape[0])])
        else:
            f = f / np.sqrt(len(DN))
        return np.concatenate([f, [1.0]])


def _feat_sf2(phi, o, z=None):
    """v2b block-normalised readout + separate CX specialist block (L3)."""
    k = SF2Fly.CFG["k_cx"] if SF2Fly.CFG else 0
    if not k:
        return _orig_feat(phi, o, z)
    phi = np.asarray(phi, float)
    dn, cxb = phi[:len(DN)], phi[len(DN):-1]
    parts = [dn / (np.linalg.norm(dn) + 1e-6), cxb / (np.linalg.norm(cxb) + 1e-6)]
    if z is not None:
        zz = np.asarray(z, float); parts.append(zz / (np.linalg.norm(zz) + 1e-6))
    oo = np.asarray(o, float); parts.append(oo / (np.linalg.norm(oo) + 1e-6))
    parts.append(np.array([1.0]))
    return np.concatenate(parts)


class RecEnv(E.Env):
    """Records eval-episode trajectories and grabs run_fixed's trained state at the end."""
    TRAJ = None; STATE = None

    def reset(self, ep):
        o = super().reset(ep)
        self._ep = ep
        if ep >= E.NTRAIN * V.NTRAIN_MUL:
            RecEnv.TRAJ.append(dict(ep=ep, food=self.food, loom=bool(self.loom), door=bool(self.door),
                                    odour=bool(self.odour), pos=[self.pos], why=None, actions=[]))
        return o

    def step(self, a):
        o, r, done, why = super().step(a)
        if getattr(self, "_ep", -1) >= E.NTRAIN * V.NTRAIN_MUL and RecEnv.TRAJ:
            T = RecEnv.TRAJ[-1]; T["pos"].append(self.pos); T["actions"].append(int(a))
            if done:
                T["why"] = why
                if self._ep == E.NTRAIN * V.NTRAIN_MUL + E.NEVAL - 1:
                    f = sys._getframe(1).f_locals
                    RecEnv.STATE = {k: f[k] for k in ("Wq", "tbu", "scnc", "rew", "risk", "model", "seen",
                                                      "Nsa", "visits", "habit", "Rbar", "agent", "seed") if k in f}
        return o, r, done, why


def install(cfg):
    """Patch empn modules in THIS process only."""
    SF2Fly.CFG = cfg
    E.Fly = SF2Fly
    V._feat = _feat_sf2
    ix = dict(IX0)
    # v2b sizes Wq as len(E.IX["DN"])+12; widen by the CX block (only use of IX["DN"] in run_fixed)
    ix["DN"] = np.arange(len(DN) + (cfg["k_cx"] or 0))
    E.IX = ix


def uninstall():
    SF2Fly.CFG = None; E.Fly = _orig_Fly; V._feat = _orig_feat; E.IX = dict(IX0); E.Env = _origEnv


_origEnv = E.Env


def job(a):
    arm, seed, kw = a
    t = time.time()
    save = kw.pop("save", False)
    if save:
        RecEnv.TRAJ = []; RecEnv.STATE = None; E.Env = RecEnv
    if arm.startswith("SUPERFLY2"):
        cfg = make_cfg(arm, seed, **kw)
        install(cfg)
        r = V.run_fixed(BASE_AGENT, seed, True, TAU)
    else:  # comparison arms: untouched v2b code
        r = V.run_fixed(arm, seed, arm.endswith("+TR"), TAU)
    r.pop("curve", None)
    r.update(arm=arm, cfg=kw, sec=time.time() - t)
    if save:
        blob = dict(arm=arm, seed=seed, cfg_kw=kw, traj=RecEnv.TRAJ, state=RecEnv.STATE, result=r)
        with open(os.path.join(OUT, f"trained_{arm}_seed{seed}.pkl"), "wb") as fh:
            pickle.dump(blob, fh)
    uninstall()
    return r
