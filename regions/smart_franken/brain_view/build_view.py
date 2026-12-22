"""Build point clouds for the brain viewer from public soma coordinates.

Fly points are FlyWire v783 somas. Brightness is a leaky reservoir driven
through the public signed connectivity, not a recording from a living fly.
Fish points are Fish1 soma positions colored by the MECE atlas. Hindbrain
rhombomere 3 brightness comes from the local Fish1 module simulation.

Raw tables stay outside git. This script writes the compact viewer files.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FLY_ANN = Path(r"C:\Users\Docker\AppData\Local\Temp\flydata\ann.tsv")
FLY_CONN = Path(r"C:\Users\Docker\AppData\Local\Temp\flydata\Connectivity_783.parquet")
FISH_SOMA = Path(r"C:\Users\Docker\AppData\Local\Temp\fish1\somas.parquet")
FISH_MOD = ROOT / "regions" / "frankenstein" / "data" / "fish_module.npz"

FLY_REGIONS = [
    "optic",
    "mushroom body",
    "central complex",
    "antennal / olfactory",
    "sensory",
    "descending / motor",
    "central",
]
FISH_REGIONS = [
    "unlabeled",
    "retina",
    "forebrain",
    "ganglia",
    "spinal cord",
    "midbrain",
    "hindbrain",
]
MB_CLASSES = {
    "Kenyon_Cell",
    "MBON",
    "DAN",
    "ALPN",
    "ALLN",
    "ALIN",
    "ALON",
    "MBIN",
    "MB-C1",
}
FRAMES = 72
LEAK = 0.2
RHO = 0.9


def fly_region(super_class: str, cell_class: str) -> int:
    cc = "" if not isinstance(cell_class, str) else cell_class
    sc = "" if not isinstance(super_class, str) else super_class
    if cc == "CX":
        return 2
    if cc in MB_CLASSES or cc.startswith("MB"):
        return 1
    if sc in {"optic", "visual_projection", "visual_centrifugal"} or cc.startswith(
        ("ME", "LO", "LA", "LOP")
    ):
        return 0
    if sc in {"sensory", "sensory_ascending"} or cc in {"olfactory", "mechanosensory"}:
        return 4 if cc not in {"olfactory"} else 3
    if cc == "olfactory" or "AL" in cc:
        return 3
    if sc in {"descending", "motor", "ascending"}:
        return 5
    return 6


def spectral_scale(W: sp.csr_matrix, rho: float) -> sp.csr_matrix:
    n = W.shape[0]
    rng = np.random.default_rng(0)
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v) + 1e-12
    radius = 0.0
    for _ in range(25):
        v = W @ v
        radius = float(np.linalg.norm(v))
        v /= radius + 1e-12
    return (W * (rho / (radius + 1e-12))).tocsr()


def row_normalize(W: sp.csr_matrix) -> sp.csr_matrix:
    """Scale each target cell so its incoming absolute weights sum to 1."""
    mag = W.copy()
    mag.data = np.abs(mag.data)
    row = np.asarray(mag.sum(axis=1)).ravel()
    scale = np.ones_like(row, dtype=np.float64)
    nz = row > 0
    scale[nz] = 1.0 / row[nz]
    return (sp.diags(scale) @ W).tocsr()


def simulate(W: sp.csr_matrix, drive_idx: np.ndarray, frames: int, seed: int, gain: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = W.shape[0]
    win = np.zeros(n)
    if len(drive_idx):
        win[drive_idx] = 1.5
    x = np.zeros(n)
    out = np.empty((frames, n), dtype=np.float32)
    for t in range(frames):
        # Two pulses so the wave starts in the driven cells and then fades.
        phase = t % 24
        u = 1.0 if phase < 8 else 0.0
        y = np.tanh(gain * (W @ x) + win * u)
        x = 0.55 * x + 0.45 * y
        out[t] = np.abs(x)
    return out


def pack_u8(activity: np.ndarray) -> np.ndarray:
    scale = np.percentile(activity, 99.0)
    if scale <= 0:
        scale = 1.0
    return np.clip(activity / scale * 255.0, 0, 255).astype(np.uint8)


def stratified(region: np.ndarray, keep_all: set[int], caps: dict[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen = []
    for r in np.unique(region):
        idx = np.flatnonzero(region == r)
        if int(r) in keep_all or len(idx) <= caps.get(int(r), len(idx)):
            chosen.append(idx)
        else:
            chosen.append(rng.choice(idx, caps[int(r)], replace=False))
    return np.sort(np.concatenate(chosen))


def write_cloud(path: Path, xyz: np.ndarray, region: np.ndarray, activity: np.ndarray) -> None:
    n = xyz.shape[0]
    frames = activity.shape[0]
    with path.open("wb") as f:
        f.write(np.asarray([n, frames], dtype=np.uint32).tobytes())
        f.write(xyz.astype(np.float32).tobytes())
        f.write(region.astype(np.uint8).tobytes())
        f.write(activity.astype(np.uint8).tobytes())


def build_fly() -> dict:
    ann = pd.read_csv(
        FLY_ANN,
        sep="\t",
        low_memory=False,
        usecols=["root_id", "soma_x", "soma_y", "soma_z", "pos_x", "pos_y", "pos_z", "super_class", "cell_class"],
    )
    ann = ann.drop_duplicates("root_id")
    x = ann["soma_x"].fillna(ann["pos_x"])
    y = ann["soma_y"].fillna(ann["pos_y"])
    z = ann["soma_z"].fillna(ann["pos_z"])
    ok = x.notna() & y.notna() & z.notna()
    ann = ann.loc[ok].copy()
    xyz = np.column_stack([x[ok], y[ok], z[ok]]).astype(np.float64)
    # FlyWire voxels are 4 x 4 x 40 nm. Convert to micrometers and center.
    xyz_um = np.column_stack([xyz[:, 0] * 0.004, xyz[:, 1] * 0.004, xyz[:, 2] * 0.040])
    xyz_um -= xyz_um.mean(axis=0)
    region = np.array(
        [fly_region(sc, cc) for sc, cc in zip(ann["super_class"], ann["cell_class"])],
        dtype=np.uint8,
    )
    ids = ann["root_id"].astype(np.int64).to_numpy()
    index = {int(r): i for i, r in enumerate(ids)}

    conn = pd.read_parquet(
        FLY_CONN,
        columns=["Presynaptic_ID", "Postsynaptic_ID", "Excitatory x Connectivity"],
    )
    pre = conn["Presynaptic_ID"].map(index)
    post = conn["Postsynaptic_ID"].map(index)
    keep = pre.notna() & post.notna()
    W = sp.csr_matrix(
        (
            conn.loc[keep, "Excitatory x Connectivity"].to_numpy(dtype=np.float64),
            (post[keep].to_numpy(dtype=np.int64), pre[keep].to_numpy(dtype=np.int64)),
        ),
        shape=(len(ids), len(ids)),
    )
    W.sum_duplicates()
    # Row-normalized display gain. The scored reservoir uses a spectral-radius
    # scale, which leaves this graph almost silent outside the driven cells.
    W = row_normalize(W)
    drive = np.flatnonzero(region == 4)
    rng = np.random.default_rng(3)
    if len(drive) > 1500:
        drive = rng.choice(drive, 1500, replace=False)
    activity = simulate(W, drive, FRAMES, seed=11, gain=2.35)
    packed = pack_u8(activity)

    pick = stratified(
        region,
        keep_all={1, 2, 5},
        caps={0: 16000, 3: 4000, 4: 5000, 6: 12000},
        seed=4,
    )
    write_cloud(HERE / "fly_cloud.bin", xyz_um[pick], region[pick], packed[:, pick])
    counts = {FLY_REGIONS[i]: int((region[pick] == i).sum()) for i in range(len(FLY_REGIONS))}
    region_trace = []
    for t in range(FRAMES):
        region_trace.append(
            [float(activity[t, region == i].mean()) if np.any(region == i) else 0.0 for i in range(len(FLY_REGIONS))]
        )
    return {
        "name": "FlyWire female brain",
        "source": "FlyWire v783 soma positions and signed connectivity",
        "n_source": int(len(ids)),
        "n_shown": int(len(pick)),
        "edges_used": int(W.nnz),
        "frames": FRAMES,
        "regions": FLY_REGIONS,
        "shown_counts": counts,
        "region_activity": region_trace,
        "units": "micrometers, centered",
        "activity": "Sensory cells receive a pulse. Brightness is a display simulation on the real FlyWire wiring, with gain raised so the spread into other areas is visible. This is not a live recording.",
    }


def build_fish() -> dict:
    somas = pd.read_parquet(FISH_SOMA)
    x = somas["x_8nm"].astype(float) * 0.008
    y = somas["y_8nm"].astype(float) * 0.008
    z = somas["z_30nm"].astype(float) * 0.030
    xyz = np.column_stack([x, y, z])
    xyz -= np.nanmean(xyz, axis=0)
    mece = somas["mece0"].fillna(0).astype(int).clip(0, 6).to_numpy()
    region = mece.astype(np.uint8)
    ids = somas["hires_id_agglo"].fillna(0).astype(np.int64).to_numpy()

    activity = np.zeros((FRAMES, len(somas)), dtype=np.float32)
    if FISH_MOD.exists():
        zmod = np.load(FISH_MOD, allow_pickle=True)
        W = sp.csr_matrix(
            (zmod["W_data"], zmod["W_indices"], zmod["W_indptr"]),
            shape=tuple(zmod["W_shape"]),
        )
        W = spectral_scale(W, RHO)
        roots = zmod["root_id"].astype(np.int64)
        layer = zmod["layer"].astype(str)
        drive = np.flatnonzero(layer == "L4")
        sim = simulate(W, drive, FRAMES, seed=5)
        where = {int(r): i for i, r in enumerate(ids) if int(r) != 0}
        for j, root in enumerate(roots):
            i = where.get(int(root))
            if i is not None:
                activity[:, i] = sim[:, j]
    packed = pack_u8(activity)
    # Keep every simulated rhombomere-3 cell, then sample the rest of the larva.
    simulated = np.flatnonzero(activity.max(axis=0) > 0)
    rest = np.flatnonzero(activity.max(axis=0) == 0)
    rng = np.random.default_rng(8)
    take = rng.choice(rest, size=min(36000, len(rest)), replace=False)
    pick = np.sort(np.concatenate([simulated, take]))
    write_cloud(HERE / "fish_cloud.bin", xyz[pick], region[pick], packed[:, pick])
    counts = {FISH_REGIONS[i]: int((region[pick] == i).sum()) for i in range(len(FISH_REGIONS))}
    region_trace = []
    for t in range(FRAMES):
        region_trace.append(
            [float(activity[t, region == i].mean()) if np.any(region == i) else 0.0 for i in range(len(FISH_REGIONS))]
        )
    return {
        "name": "Fish1 larval zebrafish",
        "source": "Fish1 public soma table, MECE atlas labels, rhombomere-3 module",
        "n_source": int(len(somas)),
        "n_shown": int(len(pick)),
        "n_simulated": int(len(simulated)),
        "frames": FRAMES,
        "regions": FISH_REGIONS,
        "shown_counts": counts,
        "region_activity": region_trace,
        "units": "micrometers, centered",
        "activity": "Only rhombomere 3 cells have a simulated wiring trace. Other cells stay at their atlas color.",
    }


def main() -> None:
    meta = {"fly": build_fly(), "fish": build_fish()}
    (HERE / "clouds.json").write_text(json.dumps(meta), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "region_activity"} for k, v in meta.items()}, indent=2))


if __name__ == "__main__":
    main()
