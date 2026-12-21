"""CHEMFLY: chemical fly compass model on real FlyWire v783 CX wiring.
Rate model (spec CHEM_MODEL_SPEC.md §1-4): fast receptor-specific synapses folded into tau_n,
per-presynaptic slow metabotropic gates (mAChR-B, mAChR-A, mGluR, GABA-B), DA field driven by |omega|
(Dop1R1/Dop1R2 gain), local octopamine field from EL gating ER->EPG plasticity, glia/adenosine
fatigue state driven by walking speed. Vectorised over a batch of configs (columns).
Arms are built by build_arm(name, seed); see PREREG.md §4."""
from __future__ import annotations
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
_BOX_NET = HERE / "data" / "chemfly_net_v783.npz"
_BOX_RNA = Path("/workspace/flybrain/data_sources/te2020_rnaseq_gse155329/cx_receptor_panel_cpm.csv")


def _resolve_file(filename, env_var, box_path):
    """Path-only lookup: env, script dir, /kaggle/input/**, then the original box path."""
    cands = []
    env = os.environ.get(env_var, "").strip()
    if env:
        p = Path(env)
        cands.append(p)
        cands.append(p / filename)
    here = Path(__file__).resolve().parent
    cands.extend([here / filename, here / "data" / filename])
    kin = Path("/kaggle/input")
    if kin.exists():
        cands.extend(sorted(kin.glob(f"**/{filename}")))
    cands.append(Path(box_path))
    seen = set()
    for p in cands:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    raise FileNotFoundError(
        f"{filename} not found (tried env {env_var}, script dir, /kaggle/input/**, {box_path})"
    )


def _rna_path():
    return _resolve_file("cx_receptor_panel_cpm.csv", "CHEMFLY_RNA", _BOX_RNA)


def _net_path():
    return _resolve_file("chemfly_net_v783.npz", "CHEMFLY_NET", _BOX_NET)

FAMS = ["EPG", "PEN_a", "PEN_b", "Delta7", "PEG", "EL", "ER"]
COLUMNAR = {"EPG": "EPG", "PEN_a": "PEN2", "PEN_b": "PEN2", "Delta7": "D7", "PEG": "PEG"}
NONVISUAL_ER = ("ER5", "ER6")

# ---- fixed structural constants (chosen on synthetic inputs only, before freeze) ----
G = {  # block gain (post, pre) applied to row-normalised synapse counts
    ("EPG", "EPG"): 0.5, ("EPG", "PEN_a"): 1.0, ("EPG", "PEN_b"): 1.0, ("EPG", "Delta7"): 4.0,
    ("EPG", "PEG"): 0.5, ("EPG", "EL"): 1.0, ("EPG", "ER"): 0.5,
    ("PEN_a", "EPG"): 1.0, ("PEN_b", "EPG"): 1.0, ("PEN_a", "Delta7"): 0.5, ("PEN_b", "Delta7"): 0.5,
    ("PEN_a", "PEN_a"): 0.2, ("PEN_a", "PEN_b"): 0.2, ("PEN_b", "PEN_a"): 0.2, ("PEN_b", "PEN_b"): 0.2,
    ("PEN_a", "PEG"): 0.2, ("PEN_b", "PEG"): 0.2, ("PEN_a", "ER"): 0.3, ("PEN_b", "ER"): 0.3,
    ("Delta7", "EPG"): 2.0, ("Delta7", "Delta7"): 0.5, ("Delta7", "PEG"): 0.2,
    ("PEG", "EPG"): 1.0, ("PEG", "Delta7"): 0.5, ("PEG", "PEG"): 0.2, ("PEG", "PEN_a"): 0.2,
    ("PEG", "PEN_b"): 0.2, ("PEG", "ER"): 0.3,
    ("EL", "EPG"): 1.0, ("EL", "PEN_a"): 0.5, ("EL", "PEN_b"): 0.5, ("EL", "PEG"): 0.2, ("EL", "ER"): 0.5,
    ("EL", "EL"): 0.2,
    ("ER", "ER"): 1.0, ("ER", "EPG"): 0.3, ("ER", "EL"): 0.3, ("ER", "PEN_a"): 0.2, ("ER", "PEN_b"): 0.2,
    ("ER", "PEG"): 0.2,
}
BIAS = {"EPG": 0.5, "PEN_a": 0.0, "PEN_b": 0.0, "Delta7": 0.0, "PEG": 0.0, "EL": 0.0, "ER": 0.6}
A0 = 0.8
ROW_NORM = "neuron"
TAU_N = 0.05
# chemistry defaults (spec §7)
SLOW = {  # class: (tau_r, tau_d, strength alpha)
    "mAChRB": (0.2, 1.0, 0.5), "mAChRA": (0.2, 1.0, 0.3), "mGluR": (0.1, 1.0, 0.5), "GABAB": (0.05, 0.6, 0.3)}
SLOW_THETA = 0.2
K_SH = 0.3
TAU_DA, K_DA, ALPHA_DA, BETA_DA = 1.0, 1.0, 0.5, 1.0
TAU_OA = 0.5
PEN_CAP = 2.0
GATE = "tanh"   # v8: bounded velocity gate 1 + side*tanh(k*pol*omega) (v7 used "linear": max(0, 1 + side*k*pol*omega))
ETA0 = 1.0 / 60.0          # 1/s: ~1 min of full pairing e-folds an ER->EPG weight
TAU_W = 30 * 60.0
TAU_A, GAMMA_A = 120.0, 0.2
VIS_AMP, VIS_KAPPA = 1.0, 2.0


def f_sat(u):
    return np.maximum(0.0, np.tanh(u))


def receptor_table():
    d = pd.read_csv(_rna_path()).set_index("symbol")
    cols = ["EPG", "D7", "PEN2", "PEG"]
    genes = {"nAChR": ["nAChRbeta1"], "GluCl": ["GluClalpha"], "iGluR": ["GluRIA", "GluRIB", "KaiR1D"],
             "Rdl": ["Rdl"], "mAChRB": ["mAChR-B"], "mAChRA": ["mAChR-A"], "mGluR": ["mGluR"],
             "GABAB": ["GABA-B-R1", "GABA-B-R2", "GABA-B-R3"], "Dop1R1": ["Dop1R1"], "Dop1R2": ["Dop1R2"]}
    rho = {}
    for k, gl in genes.items():
        v = d.loc[gl, cols + ["R4d_lowcell"]].sum(0)
        ref = float(v[cols].max())
        r = (v / ref).clip(upper=2.0)
        rho[k] = {"EPG": r["EPG"], "Delta7": r["D7"], "PEN_a": r["PEN2"], "PEN_b": r["PEN2"], "PEG": r["PEG"],
                  "ER": r["R4d_lowcell"], "EL": float(r[cols].mean())}
    # iGluR shares the GluCl reference (net glutamate sign = iGluR - GluCl on one scale)
    ref = float(d.loc[genes["GluCl"], cols].sum(0).max())
    v = d.loc[genes["iGluR"], cols + ["R4d_lowcell"]].sum(0) / ref
    rho["iGluR"] = {"EPG": v["EPG"], "Delta7": v["D7"], "PEN_a": v["PEN2"], "PEN_b": v["PEN2"], "PEG": v["PEG"],
                    "ER": min(v["R4d_lowcell"], 2.0), "EL": float(v[cols].mean())}
    return {k: {t: float(x) for t, x in m.items()} for k, m in rho.items()}


def load_net():
    z = np.load(_net_path(), allow_pickle=True)
    return {k: z[k] for k in z.files}


def scramble_rho(rho, seed):
    """Permute each receptor gene's values across the 4 sequenced columnar types (EPG, D7, PEN, PEG)."""
    rng = np.random.default_rng(20261116 + 7919 * seed)
    out = {}
    keys = ["EPG", "Delta7", "PEN", "PEG"]
    for g, m in rho.items():
        vals = [m["EPG"], m["Delta7"], m["PEN_a"], m["PEG"]]
        perm = rng.permutation(4)
        nv = dict(zip(keys, [vals[i] for i in perm]))
        out[g] = dict(m, EPG=nv["EPG"], Delta7=nv["Delta7"], PEN_a=nv["PEN"], PEN_b=nv["PEN"], PEG=nv["PEG"])
    return out


def rewire(net, seed):
    """Degree-preserving rewiring within each (pre family, post family) block: permute post endpoints."""
    rng = np.random.default_rng(20261116 + 104729 * seed)
    fam = net["fam"]; pre = net["pre"].copy(); post = net["post"].copy(); cnt = net["count"].copy()
    for a in FAMS:
        for b in FAMS:
            e = np.where((fam[pre] == a) & (fam[post] == b))[0]
            if len(e) > 1:
                post[e] = post[e][rng.permutation(len(e))]
    ok = pre != post
    df = pd.DataFrame(dict(pre=pre[ok], post=post[ok], n=cnt[ok])).groupby(["pre", "post"], as_index=False).n.sum()
    n2 = dict(net); n2.update(pre=df.pre.to_numpy(np.int32), post=df.post.to_numpy(np.int32), count=df.n.to_numpy(float))
    return n2


N_WEDGE = 16


def aggregate_wedges(net):
    """Coarse-grain the real neuron-level wiring to wedge units: every non-ER cell is binned by its
    preferred angle (EPG: EPG-EPG Laplacian angle; PEN/PEG/Delta7/EL: mean angle of their presynaptic EPGs)
    into 16 bins, split by side for PEN/PEG. ER cells stay single units (they carry the plastic visual map).
    Unit-to-unit weight = total synapses / number of cells in the receiving unit. Cells without an angle
    (no EPG input after the compartment rule) are dropped and counted."""
    fam = net["fam"].astype(str); phi = net["phi"].astype(float); side = net["side"].astype(str)
    ctype = net["cell_type"].astype(str)
    N = len(fam)
    key = []
    for i in range(N):
        if fam[i] == "ER":
            key.append(("ER", ctype[i], i))
        elif not np.isfinite(phi[i]):
            key.append(None)
        else:
            b = int(np.floor(((phi[i] % (2 * np.pi)) / (2 * np.pi)) * N_WEDGE)) % N_WEDGE
            sd = side[i] if fam[i] in ("PEN_a", "PEN_b", "PEG") else "-"
            key.append((fam[i], sd, b))
    units = sorted({k for k in key if k is not None}, key=lambda k: (FAMS.index(k[0]), str(k[1]), k[2]))
    uid = {k: j for j, k in enumerate(units)}
    g = np.array([uid[k] if k is not None else -1 for k in key])
    nU = len(units)
    ncell = np.bincount(g[g >= 0], minlength=nU).astype(float)
    pre, post, cnt = net["pre"], net["post"], net["count"].astype(float)
    ok = (g[pre] >= 0) & (g[post] >= 0) & (g[pre] != g[post])
    df = pd.DataFrame(dict(pre=g[pre[ok]], post=g[post[ok]], n=cnt[ok])).groupby(["pre", "post"], as_index=False).n.sum()
    df["n"] = df.n / ncell[df.post.to_numpy()]
    ufam = np.array([k[0] for k in units])
    uphi = np.full(nU, np.nan)
    for j in range(nU):
        m = g == j
        if ufam[j] != "ER":
            uphi[j] = np.angle(np.mean(np.exp(1j * phi[m])))
    uside = np.array([k[1] if k[0] != "ER" else "-" for k in units])
    uct = np.array([k[1] if k[0] == "ER" else k[0] for k in units])
    out = dict(net)
    out.update(fam=ufam, phi=uphi, side=uside, cell_type=uct, pre=df.pre.to_numpy(np.int32), post=df.post.to_numpy(np.int32),
               count=df.n.to_numpy(float), n_cells=ncell, n_dropped=int((g < 0).sum()))
    return out


def circulant_net(un):
    """Translation-average the wedge-binned real wiring: for every (post unit-group, pre unit-group) block the
    16x16 bin-to-bin weight matrix is replaced by its circulant projection K[d] = mean_b W[(b+d)%16, b].
    Keeps the real angular offset profile of each projection (PEN shift, Delta7 spread, EL/EPG locality) and
    the real block masses; removes bin-to-bin heterogeneity that pins the bump. ER cells: their outputs onto
    ring groups / inputs from ring groups are spread uniformly over the 16 bins (ER arbours cover the ring)."""
    fam = un["fam"]; side = un["side"]; ct = un["cell_type"]; phi = un["phi"]
    pre, post, w = un["pre"], un["post"], un["count"]
    nU = len(fam)
    grp = []
    for j in range(nU):
        grp.append(("ER", ct[j], j) if fam[j] == "ER" else (fam[j], side[j]))
    ring_groups = sorted({g for g in grp if g[0] != "ER"}, key=lambda g: (FAMS.index(g[0]), g[1]))
    er_units = [j for j in range(nU) if fam[j] == "ER"]
    binof = np.full(nU, -1)
    for j in range(nU):
        if fam[j] != "ER":
            binof[j] = int(np.floor(((phi[j] + np.pi) % (2 * np.pi)) / (2 * np.pi) * N_WEDGE)) % N_WEDGE
    # new unit list: 16 bins per ring group, then ER cells
    new = [(g, b) for g in ring_groups for b in range(N_WEDGE)] + [("ER", j) for j in er_units]
    nid = {k: i for i, k in enumerate(new)}
    M = len(new)
    Wd = np.zeros((M, M))
    gi = {g: i for i, g in enumerate(ring_groups)}
    for a, b_, x in zip(pre, post, w):
        ga, gb = grp[a], grp[b_]
        if ga[0] != "ER" and gb[0] != "ER":
            Wd[nid[(gb, binof[b_])], nid[(ga, binof[a])]] += x
        elif ga[0] == "ER" and gb[0] != "ER":
            for bb in range(N_WEDGE):
                Wd[nid[(gb, bb)], nid[("ER", a)]] += x / N_WEDGE
        elif ga[0] != "ER" and gb[0] == "ER":
            for bb in range(N_WEDGE):
                Wd[nid[("ER", b_)], nid[(ga, bb)]] += x / N_WEDGE
        else:
            Wd[nid[("ER", b_)], nid[("ER", a)]] += x
    # circulant projection of ring->ring blocks, then mirror symmetrisation: block (post, pre) is averaged with
    # its left/right mirror (post', pre') reflected in angle, K(d) <- (K(d) + K'(-d)) / 2. Unsided blocks are
    # their own mirror (=> symmetric kernel, no built-in drift); PEN L/R keep equal and opposite real shifts.
    Ks = {}
    for gpost in ring_groups:
        for gpre in ring_groups:
            rp = [nid[(gpost, b)] for b in range(N_WEDGE)]; rq = [nid[(gpre, b)] for b in range(N_WEDGE)]
            B = Wd[np.ix_(rp, rq)]
            Ks[(gpost, gpre)] = np.array([np.mean([B[(b + d) % N_WEDGE, b] for b in range(N_WEDGE)]) for d in range(N_WEDGE)])
    mir = lambda g: (g[0], {"left": "right", "right": "left"}.get(g[1], g[1]))
    for (gpost, gpre), K in Ks.items():
        Km = Ks.get((mir(gpost), mir(gpre)), np.zeros(N_WEDGE))
        Ksym = 0.5 * (K + Km[(-np.arange(N_WEDGE)) % N_WEDGE])
        rp = [nid[(gpost, b)] for b in range(N_WEDGE)]; rq = [nid[(gpre, b)] for b in range(N_WEDGE)]
        Wd[np.ix_(rp, rq)] = np.array([[Ksym[(i - j) % N_WEDGE] for j in range(N_WEDGE)] for i in range(N_WEDGE)])
    ii, jj = np.nonzero(Wd)
    out = dict(un)
    out.update(fam=np.array([k[0][0] if k[0] != "ER" else "ER" for k in new]),
               side=np.array([k[0][1] if k[0] != "ER" else "-" for k in new]),
               cell_type=np.array([k[0][0] if k[0] != "ER" else ct[k[1]] for k in new]),
               phi=np.array([2 * np.pi * (k[1] + 0.5) / N_WEDGE - np.pi if k[0] != "ER" else np.nan for k in new]),
               pre=jj.astype(np.int32), post=ii.astype(np.int32), count=Wd[ii, jj])
    return out


ARM_DEFAULT = dict(labels="chem", rho="real", d7pen_sign=None, slow=True, da=True, oa=True, glia=True,
                   plastic=True, visual=True, d7_flip=False, mod_time="real", nuisance=None)


def arm_spec(name):
    s = dict(ARM_DEFAULT)
    if name == "CHEMFLY": pass
    elif name == "OLD_LABELS": s.update(labels="old", slow=False, da=False, oa=False, glia=False, plastic=False)
    elif name == "EM_LABELS": s.update(labels="em")
    elif name == "SCRAMBLED_RECEPTORS": s.update(rho="scrambled")
    elif name == "SIGN_FLIP": s.update(d7_flip=True)
    elif name == "D7PEN_PLUS": s.update(d7pen_sign=+0.5)
    elif name == "KO_DA": s.update(da=False)
    elif name == "KO_OA": s.update(oa=False)
    elif name == "KO_mAChRB": s.update(slow="no_mAChRB")
    elif name == "KO_GABAB": s.update(slow="no_GABAB")
    elif name == "KO_mGluR": s.update(slow="no_mGluR")
    elif name == "KO_GLIA": s.update(glia=False)
    elif name == "TIME_SHUFFLED_MOD": s.update(mod_time="shuffled")
    elif name == "CONSTANT_MOD": s.update(mod_time="constant")
    elif name == "RANDOM_WIRING": s.update(wiring="random")
    elif name == "PARAM_NUISANCE": s.update(labels="old", slow=False, da=False, oa=False, glia=False,
                                            plastic=False, nuisance=True)
    elif name == "NO_VISUAL": s.update(visual=False)
    else: raise ValueError(name)
    s["name"] = name
    return s


class Model:
    """Built once per (arm, seed); simulate() is batched over configs (pol, c)."""

    def __init__(self, arm, seed=0):
        self.spec = s = arm_spec(arm) if isinstance(arm, str) else arm
        net = load_net()
        if s.get("wiring") == "random":
            net = rewire(net, seed)
        net = circulant_net(aggregate_wedges(net))
        rho = receptor_table()
        if s["rho"] == "scrambled":
            rho = scramble_rho(rho, seed)
        self.rho = rho
        fam = net["fam"].astype(str); self.fam = fam
        ctype = net["cell_type"].astype(str)
        N = len(fam); self.N = N
        pre, post, cnt = net["pre"], net["post"], net["count"].astype(float)
        # row-normalise within block: mean (over receiving post cells) of block row-sums = 1
        wn = np.zeros(len(cnt))
        for a in FAMS:
            for b in FAMS:
                e = (fam[pre] == a) & (fam[post] == b)
                if not e.any():
                    continue
                rows = np.bincount(post[e], weights=cnt[e], minlength=N)
                if ROW_NORM == "neuron":   # homeostatic scaling: every receiving cell's input per block sums to G
                    wn[e] = G.get((b, a), 0.0) * cnt[e] / rows[post[e]]
                else:
                    wn[e] = G.get((b, a), 0.0) * cnt[e] / rows[rows > 0].mean()
        # transmitter of each presynaptic family
        if s["labels"] == "chem":
            tx = {"EPG": "ACh", "PEN_a": "ACh", "PEN_b": "ACh", "PEG": "ACh", "Delta7": "Glu", "ER": "GABA", "EL": "OA"}
        elif s["labels"] == "em":   # EM top_nt calls (EL = GABA), receptor chemistry otherwise identical
            tx = {"EPG": "ACh", "PEN_a": "ACh", "PEN_b": "ACh", "PEG": "ACh", "Delta7": "Glu", "ER": "GABA", "EL": "GABA"}
        else:
            tx = {"EPG": "ACh", "PEN_a": "ACh", "PEN_b": "ACh", "PEG": "ACh", "Delta7": "Glu", "ER": "GABA", "EL": "GABA"}
        tpost = fam[post]; tpre = fam[pre]
        fast = np.zeros(len(cnt)); cl = np.zeros(len(cnt))
        slow = {k: np.zeros(len(cnt)) for k in SLOW}
        r = lambda g: np.array([rho[g][t] for t in tpost])
        txe = np.array([tx[t] for t in tpre])
        if s["labels"] == "old":
            fast[txe == "ACh"] = 1.0
            fast[txe == "GABA"] = -1.0; cl[txe == "GABA"] = 1.0
            fast[txe == "Glu"] = -0.5; cl[txe == "Glu"] = 0.5
        else:
            m = txe == "ACh"; fast[m] = r("nAChR")[m]
            slow["mAChRB"][m] = -r("mAChRB")[m]; slow["mAChRA"][m] = r("mAChRA")[m]
            m = txe == "GABA"; fast[m] = -r("Rdl")[m]; cl[m] = r("Rdl")[m]; slow["GABAB"][m] = -r("GABAB")[m]
            m = txe == "Glu"; fast[m] = r("iGluR")[m] - r("GluCl")[m]; cl[m] = r("GluCl")[m]
            slow["mGluR"][m] = -r("mGluR")[m]
            if s["d7pen_sign"] is not None:
                mm = m & np.isin(tpost, ["PEN_a", "PEN_b"])
                fast[mm] = s["d7pen_sign"] * r("GluCl")[mm]; cl[mm] = 0.0
        if s["d7_flip"]:
            mm = (tpre == "Delta7") & np.isin(tpost, ["EPG", "PEN_a", "PEN_b"])
            fast[mm] = -fast[mm]; cl[mm] = 0.0
            for k in slow:
                slow[k][mm] = -slow[k][mm]
        # nuisance: 6 static block gains on random (post, pre) blocks, scaled by c at run time
        self.nuis_mult = None
        if s["nuisance"]:
            rng = np.random.default_rng(20261116 + 3571 * seed)
            blocks = sorted({(a, b) for a, b in zip(tpre, tpost)})
            pick = rng.choice(len(blocks), 6, replace=False)
            u = rng.uniform(-0.5, 0.5, 6)
            nm = np.zeros(len(cnt))
            for j, p in enumerate(pick):
                a, b = blocks[p]
                nm[(tpre == a) & (tpost == b)] = u[j]
            self.nuis_mult = nm
        if s["slow"] is not True:
            for k in list(slow):
                if s["slow"] is False or s["slow"] == f"no_{k}":
                    slow[k][:] = 0.0
        # ER->EPG edges are handled by the plastic dense block
        self.is_epg = fam == "EPG"; self.is_er = fam == "ER"
        self.epg_idx = np.where(self.is_epg)[0]; self.er_idx = np.where(self.is_er)[0]
        erepg = (tpre == "ER") & (tpost == "EPG")
        pos_e = {int(g): i for i, g in enumerate(self.epg_idx)}; pos_r = {int(g): i for i, g in enumerate(self.er_idx)}
        P0 = np.zeros((len(self.epg_idx), len(self.er_idx)))
        for e in np.where(erepg)[0]:
            P0[pos_e[int(post[e])], pos_r[int(pre[e])]] += wn[e] * (-fast[e])  # magnitude of inhibition
        self.P0 = P0
        self.P0_cl = np.zeros_like(P0)
        for e in np.where(erepg)[0]:
            self.P0_cl[pos_e[int(post[e])], pos_r[int(pre[e])]] += wn[e] * cl[e]
        keep = ~erepg
        mk = lambda v: sp.csr_matrix((wn[keep] * v[keep], (post[keep], pre[keep])), shape=(N, N))
        self.W_fast = mk(fast); self.W_cl = mk(cl)
        self.W_slow = {k: mk(v) for k, v in slow.items()}
        self.slow_on = {k: bool(np.any(v != 0)) for k, v in slow.items()}
        self.nuis_W = mk(fast * self.nuis_mult) if self.nuis_mult is not None else None
        self.has_el_fast = s["labels"] != "chem"
        # geometry
        self.phi = net["phi"].astype(float)
        side = net["side"].astype(str)
        self.pen = np.isin(fam, ["PEN_a", "PEN_b"])
        self.pen_side = np.where(side == "left", 1.0, np.where(side == "right", -1.0, 0.0)) * self.pen
        self.bias = np.array([BIAS[t] for t in fam])
        # receptor gain masks for DA
        self.da_mask = np.zeros(N)
        if s["da"]:
            for t in FAMS:
                self.da_mask[fam == t] = rho["Dop1R1"][t] - rho["Dop1R2"][t]
            self.da_mask[fam == "ER"] = 0.0; self.da_mask[fam == "EL"] = 0.0
        self.el_idx = np.where(fam == "EL")[0]
        # local OA wedge kernel EL -> EPG
        dphi = self.phi[self.epg_idx][:, None] - np.nan_to_num(self.phi[self.el_idx])[None, :]
        Kw = np.exp((np.cos(dphi) - 1.0) / 0.5); self.K_oa = Kw / Kw.sum(1, keepdims=True)
        # visual receptive fields of ER cells (seeded; not in connectome)
        rngv = np.random.default_rng(20261116 + 17)
        self.psi = rngv.uniform(0, 2 * np.pi, len(self.er_idx))
        self.vis_ok = ~np.isin(ctype[self.er_idx], NONVISUAL_ER)

    # --------------------------------------------------------------
    def simulate(self, omega, dt, k, pol, c, theta0=0.0, speed=None, stripe=None, mod_shift=0, da_const=None,
                 noise_sigma=0.0, rng=None, warm=None, return_state=False, vis_scale=None):
        """omega (T,) rad/s; k,pol,c (B,). speed (T,) normalised walking speed or None; stripe (T,) cue angle
        (rad) or None (darkness). vis_scale (T,) optional multiplier on visual drive (0=off). Returns EPG rates (T,B,nEPG)."""
        s = self.spec
        om = np.nan_to_num(np.asarray(omega, float), nan=0.0)
        T = len(om)
        k = np.asarray(k, float); pol = np.asarray(pol, float); c = np.asarray(c, float)
        B = len(k)
        N = self.N
        nsub = max(1, int(math.ceil(dt / (TAU_N / 4.0)))); h = dt / nsub
        a_n = 1.0 - math.exp(-h / TAU_N)
        # behaviour-driven modulator drives
        drive_da = np.abs(om)
        spd = np.ones(T) if speed is None else np.nan_to_num(np.asarray(speed, float), nan=1.0)
        if s["mod_time"] == "shuffled" and mod_shift:
            drive_da = np.roll(drive_da, mod_shift); spd = np.roll(spd, mod_shift)
        # state (N,B)
        R = np.zeros((N, B))
        R[self.epg_idx] = (A0 * np.maximum(0.0, np.cos(self.phi[self.epg_idx] - theta0)))[:, None]
        pen_i = np.where(self.pen)[0]
        R[pen_i] = (0.5 * A0 * np.nan_to_num(np.maximum(0.0, np.cos(self.phi[pen_i] - theta0))))[:, None]
        Y = {kk: np.zeros((N, B)) for kk in SLOW}; Msl = {kk: np.zeros((N, B)) for kk in SLOW}
        DA = np.zeros(B) if da_const is None else np.full(B, da_const)
        OA = np.zeros((len(self.el_idx), B))
        A = np.ones(B)
        P = np.repeat(self.P0[None], B, 0)       # (B, nE, nR) magnitudes of ER->EPG inhibition
        Pcl_ratio = np.divide(self.P0_cl, self.P0, out=np.zeros_like(self.P0), where=self.P0 > 0)
        out = np.empty((T, B, len(self.epg_idx)))
        ea = {kk: (1 - math.exp(-h / v[0]), 1 - math.exp(-h / v[1])) for kk, v in SLOW.items()}
        a_da = 1 - math.exp(-h / TAU_DA); a_oa = 1 - math.exp(-h / TAU_OA); a_A = 1 - math.exp(-h / TAU_A)
        vis_drive = np.zeros((len(self.er_idx), 1))
        cv = c[None, :]
        nuis_gain = None
        if self.nuis_W is not None:
            nuis_gain = cv
        for t in range(T):
            v = (k * pol * om[t])[None, :]
            if stripe is not None and s["visual"] and np.isfinite(stripe[t]):
                sc = 1.0 if vis_scale is None else float(np.nan_to_num(vis_scale[t], nan=0.0))
                vis_drive = (VIS_AMP * sc * np.exp(VIS_KAPPA * (np.cos(stripe[t] - self.psi) - 1.0)) * self.vis_ok)[:, None]
            elif stripe is None:
                vis_drive = np.zeros((len(self.er_idx), 1))
            for _ in range(nsub):
                u = self.W_fast @ R
                if nuis_gain is not None:
                    u = u + (self.nuis_W @ R) * nuis_gain
                gcl = self.W_cl @ R
                for kk in SLOW:
                    if self.slow_on[kk]:
                        u = u + SLOW[kk][2] * cv * (self.W_slow[kk] @ Msl[kk])
                # plastic ER -> EPG inhibition (glia scales it)
                rer = R[self.er_idx]                                   # (nR,B)
                inh = np.einsum("bij,jb->ib", P, rer)                  # (nE,B)
                gfac = (1.0 - GAMMA_A * A * cv[0]) if s["glia"] else np.ones(B)
                u[self.epg_idx] -= inh * gfac[None, :]
                gcl[self.epg_idx] += np.einsum("bij,jb->ib", P * Pcl_ratio[None], rer)
                # velocity gating of EPG->PEN input (v5 rule): handled by scaling PEN input
                if pen_i.size:
                    u[pen_i] = u[pen_i] * (np.maximum(0.0, 1.0 + self.pen_side[pen_i][:, None] * v) if GATE == "linear"
                                            else 1.0 + self.pen_side[pen_i][:, None] * np.tanh(v))
                u = u + self.bias[:, None]
                u[self.er_idx] += vis_drive
                gain = 1.0 + (ALPHA_DA * cv * self.da_mask[:, None] * (DA / (DA + K_DA))[None, :] if s["da"] else 0.0)
                Z = gain * u
                tgt = f_sat(Z)
                tgt[pen_i] = np.clip(Z[pen_i], 0.0, PEN_CAP)
                tgt = tgt / (1.0 + K_SH * np.maximum(gcl, 0.0))
                if s["glia"]:
                    tgt[self.epg_idx] *= (1.0 - GAMMA_A * A * c)[None, :]
                R = R + a_n * (tgt - R)
                # slow gates
                hR = np.maximum(0.0, R - SLOW_THETA)
                for kk in SLOW:
                    if self.slow_on[kk]:
                        ar, ad = ea[kk]
                        Y[kk] += ar * (hR - Y[kk]); Msl[kk] += ad * (Y[kk] - Msl[kk])
                # modulators
                if s["da"] and da_const is None:
                    DA = DA + a_da * (drive_da[t] - DA)
                if s["glia"]:
                    A = A + a_A * ((1.0 if s["mod_time"] == "constant" else spd[t]) - A)
                if s["oa"] and s["labels"] == "chem":
                    OA = OA + a_oa * (R[self.el_idx] - OA)
                if s["plastic"] and s["oa"] and s["labels"] == "chem":
                    oa_e = self.K_oa @ OA                                 # (nE,B) local OA at each EPG
                    if s["mod_time"] == "constant":
                        oa_e = np.repeat(oa_e.mean(0, keepdims=True), len(self.epg_idx), 0)
                    eta = ETA0 * cv[0] * (1.0 + (BETA_DA * DA / (DA + K_DA) if s["da"] else 0.0))
                    dP = -(eta[:, None, None] * oa_e.T[:, :, None] * rer.T[:, None, :]) * P + (self.P0[None] - P) / TAU_W
                    P = np.maximum(P + h * dP, 0.0)
            if noise_sigma and rng is not None:
                R[self.epg_idx] = np.maximum(R[self.epg_idx] + noise_sigma * rng.normal(size=(len(self.epg_idx), B)), 0.0)
            out[t] = R[self.epg_idx].T
        if return_state:
            return out, dict(P=P, DA=DA, A=A)
        return out

    def pva(self, X):
        a = np.maximum(X, 0.0)
        z = (a * np.exp(1j * self.phi[self.epg_idx])).sum(-1)
        return np.angle(z), np.abs(z) / (a.sum(-1) + 1e-12)
