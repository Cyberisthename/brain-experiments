"""Add extra animal pieces to the Frankenstein graft and re-score.

Pieces added from public downloads:
  worm       Cook 2019 adult hermaphrodite
  finch      SyConn j0251 Area X subsample
  male_cx    Janelia MaleCNS class==CX
  ciona      Ryan 2016 ascidian tadpole CNS
  male_worm  Cook 2019 adult male
  dauer      Yim 2024 dauer-stage worm
  platy      Verasztó 2025 Platynereis whole-body larva
  retina     Helmstaedter 2013 mouse IPL (top 1000)
  wit_l1     Witvliet 2021 C. elegans L1
  male_mb    MaleCNS mushroom body (KC/MBON/DAN)
  fly_mb     FlyWire v783 female mushroom body (KC/MBON/DAN/ALPN)
  fish       Fish1 rhombomere 3 hindbrain
  macaque    Loomba L2/3 S1 EM patch, high-degree agglomerates

Compares FRANKEN (fly+mouse+human), MEGA (franken + extras), and ER_MEGA
(size-matched random twin of MEGA). Fixed delays 1..5, leak 0.2.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "compress"))
sys.path.insert(0, str(HERE))

import fast_kernels as K  # noqa: E402
import smart_franken as S  # noqa: E402

DATA = ROOT / "regions" / "frankenstein" / "data"
OUT = HERE / "out_mega"
OUT.mkdir(exist_ok=True)
JF = OUT / "runs.jsonl"

BASE = ("mouse", "human", "fly_cx")
EXTRA = (
    "worm",
    "finch",
    "male_cx",
    "ciona",
    "male_worm",
    "dauer",
    "platy",
    "retina",
    "wit_l1",
    "male_mb",
    "fly_mb",
    "fish",
    "macaque",
)
ARMS = ["FRANKEN_FIXED", "MEGA_FIXED", "ER_MEGA"]
TASKS = ["MC", "NARMA", "PC_HARD"]
SEEDS = list(range(8))
TUNE_SEEDS = [90, 91, 92]
ALPHAS = [1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0]


def load_mod(name: str):
    path = DATA / f"{name}_module.npz"
    z = np.load(path, allow_pickle=True)
    W = sp.csr_matrix((z["W_data"], z["W_indices"], z["W_indptr"]), shape=tuple(z["W_shape"]))
    return W.tocsr(), z["sign"].astype(np.int8), z["layer"].astype(str)


def build(arm: str, seed: int):
    rng = np.random.default_rng(seed + 101)
    names = BASE if arm == "FRANKEN_FIXED" else BASE + EXTRA
    blocks = []
    for name in names:
        W, sign, layer = load_mod(name)
        if arm == "ER_MEGA":
            W = S.er_match(W, sign, rng)
        blocks.append((name, S.scale(W, 1.0), layer))
    return S.graft(blocks, seed)


_STATE = {}


def states(arm, task, seed):
    key = (arm, task, seed)
    if key not in _STATE:
        W, drive = build(arm, seed)
        U, Y = S.task_xy(task, seed)
        if task == "PC_HARD":
            rng = np.random.default_rng(seed + 333)
            k = max(1, int(round(S.PC_HARD_CUE * len(drive))))
            drive_idx = rng.choice(drive, size=min(k, len(drive)), replace=False)
        else:
            drive_idx = drive
        X = S.run_states(W, seed, drive_idx, np.asarray(U))
        _STATE[key] = (X, Y)
    return _STATE[key]


def eval_one(arm, task, seed, alpha):
    X, Y = states(arm, task, seed)
    return S.nrmse_or_score(task, X, Y, alpha)


def main():
    if JF.exists():
        JF.unlink()
    sizes = {n: int(load_mod(n)[0].shape[0]) for n in BASE + EXTRA}
    print("sizes", sizes, "mega", sum(sizes.values()), flush=True)
    t0 = time.time()
    chosen = {}
    rows = []
    for arm in ARMS:
        for task in TASKS:
            best_alpha, best_score = ALPHAS[0], None
            for alpha in ALPHAS:
                scores = [eval_one(arm, task, seed, alpha) for seed in TUNE_SEEDS]
                mean = float(np.mean(scores))
                print(f"tune {arm} {task} alpha={alpha} mean={mean:.4f}", flush=True)
                if best_score is None or S.better(task, mean, best_score):
                    best_score, best_alpha = mean, alpha
            chosen[f"{arm}:{task}"] = best_alpha
            for seed in TUNE_SEEDS:
                _STATE.pop((arm, task, seed), None)
            for seed in SEEDS:
                score = eval_one(arm, task, seed, best_alpha)
                row = {"arm": arm, "task": task, "seed": seed, "alpha": best_alpha, "score": score}
                rows.append(row)
                with JF.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"eval {arm} {task} seed={seed} {score:.4f}", flush=True)
                # Full state matrices are hundreds of MB at this graft size.
                _STATE.pop((arm, task, seed), None)
    summary = {
        "sizes": sizes,
        "chosen_alpha": chosen,
        "rows": rows,
        "elapsed_sec": time.time() - t0,
        "pieces_added": list(EXTRA),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("done", summary["elapsed_sec"], flush=True)


if __name__ == "__main__":
    main()
