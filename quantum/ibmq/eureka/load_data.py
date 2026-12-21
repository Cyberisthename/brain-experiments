#!/usr/bin/env python3
"""Frozen loaders for EUREKA. Raw counts only — never prior held metrics as labels."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SEED = 20261103
QDR = Path("/workspace/ibmq/qdr")
AUTOCARTO = Path("/workspace/ibmq/autocarto")
QEC = Path("/workspace/ibmq/qec_map")
QCE = Path("/workspace/ibmq/qce_v1")

# Prereg splits
RAMSEY_TRAIN = np.array([0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0])
RAMSEY_VAL = np.array([7.0, 30.0])
RAMSEY_TEST = np.array([60.0, 100.0])

PROC_TRAIN = np.array([0.0, 2.0, 5.0, 10.0, 20.0, 40.0])
PROC_VAL = np.array([7.0])
PROC_TEST = np.array([30.0, 60.0])

ZZ_TRAIN = np.array([0.0, 5.0, 10.0, 20.0, 40.0])
ZZ_VAL = np.array([7.0])
ZZ_TEST = np.array([30.0])


def p0_from_counts(counts: dict) -> float:
    total = sum(counts.values())
    if total <= 0:
        return float("nan")
    n0 = sum(v for k, v in counts.items() if str(k)[-1] == "0" or str(k)[0] == "0")
    # IBM bitstrings: measure one clbit → keys '0'/'1'
    n0 = sum(v for k, v in counts.items() if str(k).replace(" ", "")[-1] == "0")
    return n0 / total


def n0_n(counts: dict) -> tuple[int, int]:
    total = int(sum(counts.values()))
    n0 = sum(v for k, v in counts.items() if str(k).replace(" ", "")[-1] == "0")
    return int(n0), total


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _series_from_counts(counts: dict, kind: str, delays: np.ndarray) -> dict:
    """kind in {'ramsey','echo'}; delays list; returns arrays for those delays present."""
    by: dict[tuple[str, float], dict] = {}
    for cid, c in counts.items():
        if not cid.startswith(kind + "_"):
            continue
        parts = cid.split("_")
        # kind_basis_tNN_split
        basis = parts[1]
        t = float(parts[2][1:])
        split_tag = parts[3]  # train/held — we re-split by delay, ignore tag for loading
        by.setdefault(t, {})[basis] = c

    ts, p0x, p0y, n0x, n0y, nx, ny = [], [], [], [], [], [], []
    for t in delays:
        bases = None
        for tt, b in by.items():
            if abs(tt - float(t)) < 1e-9:
                bases = b
                break
        if not bases or "X" not in bases:
            continue
        n0_x, n_x = n0_n(bases["X"])
        px = n0_x / n_x
        if "Y" in bases:
            n0_y, n_y = n0_n(bases["Y"])
            py = n0_y / n_y
        else:
            n0_y, n_y, py = 0, 0, float("nan")
        ts.append(float(t))
        p0x.append(px)
        p0y.append(py)
        n0x.append(n0_x)
        n0y.append(n0_y)
        nx.append(n_x)
        ny.append(n_y)
    p0x_a = np.asarray(p0x, float)
    p0y_a = np.asarray(p0y, float)
    return {
        "t_us": np.asarray(ts, float),
        "p0x": p0x_a,
        "p0y": p0y_a,
        "n0x": np.asarray(n0x, int),
        "n0y": np.asarray(n0y, int),
        "nx": np.asarray(nx, int),
        "ny": np.asarray(ny, int),
        "ex": 2 * p0x_a - 1,
        "ey": 2 * p0y_a - 1,
    }


def load_ramsey_echo() -> dict:
    counts = load_json(QDR / "data" / "counts_A_ramsey.json")
    out = {}
    for kind in ("ramsey", "echo"):
        out[kind] = {
            "train": _series_from_counts(counts, kind, RAMSEY_TRAIN),
            "val": _series_from_counts(counts, kind, RAMSEY_VAL),
            "test": _series_from_counts(counts, kind, RAMSEY_TEST),
            # full prior-held union for audit only
            "all_held_legacy": _series_from_counts(
                counts, kind, np.array([7.0, 30.0, 60.0, 100.0])
            ),
        }
    return out


def load_zz() -> dict:
    counts = load_json(QDR / "data" / "counts_C_zz.json")
    by: dict[tuple[int, float], dict] = {}
    for cid, c in counts.items():
        # zz_n{0|1}_{X|Y}_t{t}_{split}
        parts = cid.split("_")
        nstate = int(parts[1][1:])
        basis = parts[2]
        t = float(parts[3][1:])
        by.setdefault((nstate, t), {})[basis] = c

    def pack(delays):
        rows = []
        for nstate in (0, 1):
            ts, p0x, p0y, n0x, n0y, nx, ny = [], [], [], [], [], [], []
            for t in delays:
                bases = None
                for (ns, tt), b in by.items():
                    if ns == nstate and abs(tt - float(t)) < 1e-9:
                        bases = b
                        break
                if not bases or "X" not in bases:
                    continue
                a, n = n0_n(bases["X"])
                px = a / n
                if "Y" in bases:
                    ay, ny_ = n0_n(bases["Y"])
                    py = ay / ny_
                else:
                    ay, ny_, py = 0, 0, float("nan")
                ts.append(float(t))
                p0x.append(px)
                p0y.append(py)
                n0x.append(a)
                n0y.append(ay)
                nx.append(n)
                ny.append(ny_)
            p0x_a = np.asarray(p0x, float)
            p0y_a = np.asarray(p0y, float)
            rows.append(
                {
                    "neighbor": nstate,
                    "t_us": np.asarray(ts, float),
                    "p0x": p0x_a,
                    "p0y": p0y_a,
                    "n0x": np.asarray(n0x, int),
                    "n0y": np.asarray(n0y, int),
                    "nx": np.asarray(nx, int),
                    "ny": np.asarray(ny, int),
                    "ex": 2 * p0x_a - 1,
                    "ey": 2 * p0y_a - 1,
                }
            )
        return {r["neighbor"]: r for r in rows}

    return {"train": pack(ZZ_TRAIN), "val": pack(ZZ_VAL), "test": pack(ZZ_TEST)}


def load_process_bloch() -> dict:
    """Estimate Bloch vectors from process tomography counts."""
    counts = load_json(QDR / "data" / "counts_B_process.json")
    # proc_{prep}_{basis}_t{t}_{split}
    by: dict[tuple[str, float], dict] = {}
    for cid, c in counts.items():
        parts = cid.split("_")
        # proc, prep, basis, tNN, split
        prep = parts[1]
        basis = parts[2]
        t = float(parts[3][1:])
        by.setdefault((prep, t), {})[basis] = c

    preps_train = ["0", "1", "+", "i"]

    def bloch_from_bases(bases: dict) -> tuple[np.ndarray, dict]:
        ex = ey = ez = float("nan")
        meta = {}
        for bname, idx in (("X", 0), ("Y", 1), ("Z", 2)):
            if bname not in bases:
                continue
            n0, n = n0_n(bases[bname])
            e = 2 * (n0 / n) - 1  # <P> = P0 - P1 = 2p0-1
            meta[bname] = {"n0": n0, "n": n, "e": e, "p0": n0 / n}
            if idx == 0:
                ex = e
            elif idx == 1:
                ey = e
            else:
                ez = e
        return np.array([ex, ey, ez], float), meta

    def pack(delays, preps):
        items = []
        for prep in preps:
            for t in delays:
                bases = None
                for (pr, tt), b in by.items():
                    if pr == prep and abs(tt - float(t)) < 1e-9:
                        bases = b
                        break
                if not bases:
                    continue
                r, meta = bloch_from_bases(bases)
                items.append({"prep": prep, "t_us": float(t), "r": r, "meta": meta})
        return items

    # ideal input Bloch
    r_in = {
        "0": np.array([0.0, 0.0, 1.0]),
        "1": np.array([0.0, 0.0, -1.0]),
        "+": np.array([1.0, 0.0, 0.0]),
        "i": np.array([0.0, 1.0, 0.0]),
        "-": np.array([-1.0, 0.0, 0.0]),
    }
    return {
        "train": pack(PROC_TRAIN, preps_train),
        "val": pack(PROC_VAL, preps_train),
        "test": pack(PROC_TEST, preps_train),
        "test_minus": pack(np.array([5.0, 20.0]), ["-"]),
        "r_in": r_in,
    }


def load_calibration_q45() -> dict:
    path = QEC / "data" / "calibration_current_fez.json"
    if not path.exists():
        path = QDR / "data" / "calibration_snapshot.json"
    cal = load_json(path)
    for q in cal.get("qubits", []):
        if q.get("index") == 45:
            return {
                "T1_us": float(q["T1"]) * 1e6 if q["T1"] < 1 else float(q["T1"]),
                "T2_us": float(q["T2"]) * 1e6 if q["T2"] < 1 else float(q["T2"]),
                "source": str(path),
                "raw_T1": q["T1"],
                "raw_T2": q["T2"],
            }
    # snapshot format may already be us
    snap = load_json(QDR / "data" / "calibration_snapshot.json")
    # try nested
    for q in snap.get("qubits", []):
        if q.get("index") == 45 or q.get("qubit") == 45:
            t1, t2 = q.get("T1"), q.get("T2")
            if t1 is None:
                continue
            return {
                "T1_us": float(t1) * 1e6 if float(t1) < 1 else float(t1),
                "T2_us": float(t2) * 1e6 if float(t2) < 1 else float(t2),
                "source": str(QDR / "data" / "calibration_snapshot.json"),
            }
    return {"T1_us": 148.1, "T2_us": 135.9, "source": "fallback_qdr_results"}


def load_autocarto_summary() -> dict:
    """Control task: read frozen hardware eval, not re-fit from scratch unless needed."""
    p1 = AUTOCARTO / "results" / "hardware_eval_run1.json"
    if p1.exists():
        return load_json(p1)
    return {"note": "missing hardware_eval; see RESULTS.md", "h1_fail": True}


def load_qec_frozen() -> dict:
    p = QEC / "audit" / "summary_run1.json"
    if p.exists():
        return load_json(p)
    p2 = QEC / "results" / "models_audit.json"
    if p2.exists():
        return load_json(p2)
    return {}
