"""Locked SUPERFLY3_RULES (PREREG_AMEND.md). No knobs, no tuning."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigs

# Copied from the frozen amendment prereg. Do not change after freeze.
RULES_LOCK = {
    "name": "SUPERFLY3_RULES",
    "er_er_scale": 0.5,
    "rho": 0.95,
    "er_type_prefix": "ER",
    "loosen_within_type": False,
    "reciprocity": "unmodified real male (not maximized, not cut)",
    "density": "full male CX (not density-matched, not increased)",
    "male_specific_paths": "not added or amplified as a memory feature",
    "weights": "signed type-structured male weights preserved except ER->ER scaled",
    "inhibition": "real sign placement kept; no flip or drop",
}


def spec_radius(W):
    return float(abs(eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=20000, tol=1e-6)[0]))


def er_mask(types, n_total):
    """True on male CX indices whose cell type starts with ER."""
    m = np.zeros(n_total, dtype=bool)
    t = np.asarray(types).astype(str)
    pref = RULES_LOCK["er_type_prefix"]
    m[:len(t)] = np.fromiter((x.startswith(pref) for x in t), dtype=bool, count=len(t))
    return m


def apply(rules, W, seed, types=None):
    """Apply the locked ER->ER weakening, then rescale to rho=0.95.

    `rules` may be a dict (values must match RULES_LOCK on scale/rho) or a truthy flag.
    `seed` is accepted for the amend.py hook but is unused: this rule is deterministic.
    `types` is the male CX type array, aligned with circuit indices 0..nM-1.
    """
    if types is None:
        raise ValueError("SUPERFLY3_RULES needs male CX types to find the ER ring")
    scale = float(RULES_LOCK["er_er_scale"])
    rho = float(RULES_LOCK["rho"])
    if isinstance(rules, dict):
        if "er_er_scale" in rules and float(rules["er_er_scale"]) != scale:
            raise ValueError(f"er_er_scale locked at {scale}, got {rules['er_er_scale']}")
        if "rho" in rules and float(rules["rho"]) != rho:
            raise ValueError(f"rho locked at {rho}, got {rules['rho']}")
    C = W.tocoo()
    post, pre, w = C.row, C.col, C.data.copy()
    er = er_mask(types, W.shape[0])
    mask = er[post] & er[pre]
    info = dict(
        n_er=int(er.sum()),
        n_er_er_edges=int(mask.sum()),
        er_er_weight_sum_before=float(w[mask].sum()) if mask.any() else 0.0,
        er_er_scale=scale,
        rho=rho,
        seed_ignored=int(seed),
    )
    w[mask] *= scale
    info["er_er_weight_sum_after"] = float(w[mask].sum()) if mask.any() else 0.0
    R = sp.csr_matrix((w, (post, pre)), shape=W.shape)
    R.sum_duplicates()
    rad = spec_radius(R)
    info["radius_before_rescale"] = float(rad)
    R = (R * (rho / rad)).tocsr()
    info["radius_after_rescale"] = rho
    apply.last_info = info
    return R
