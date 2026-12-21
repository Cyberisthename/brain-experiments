#!/usr/bin/env python3
"""SPECTATOR-DEPHASING: fetch DONE job counts (if needed) and run locked PREREG analysis. No new QPU."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import curve_fit, least_squares

ROOT = Path("/workspace/physics/next_qpu")
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
ET = ZoneInfo("America/New_York")
JOB_ID = "dbmuo4674qds73dt0uog"
N_BOOT = 2000
SEED = 20261106
PRED_US = 53.05  # frozen telegraph from telegraph_prediction.json


def now_et() -> str:
    return datetime.now(ET).isoformat()


def normalize_counts(counts: dict, n: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for k, v in counts.items():
        kk = str(k).replace(" ", "")
        if len(kk) < n:
            kk = kk.zfill(n)
        elif len(kk) > n:
            kk = kk[-n:]
        label = kk[::-1]  # qubit 0 (q45) leftmost — same as collect_spectator
        out[label] = out.get(label, 0) + int(v)
    return out


def extract_counts(pub, n: int) -> dict[str, int]:
    raw = None
    data = pub.data
    for attr in ("meas", "c", "c0"):
        if hasattr(data, attr):
            obj = getattr(data, attr)
            if hasattr(obj, "get_counts"):
                raw = obj.get_counts()
                break
    if raw is None:
        attrs = list(data.keys()) if hasattr(data, "keys") else dir(data)
        for a in attrs:
            if str(a).startswith("_"):
                continue
            try:
                obj = getattr(data, a)
            except Exception:
                continue
            if hasattr(obj, "get_counts"):
                raw = obj.get_counts()
                break
    if raw is None:
        raise RuntimeError("no counts")
    return normalize_counts(raw, n)


def fetch_if_needed() -> dict:
    path = DATA / "counts_hw.json"
    if path.exists():
        return json.loads(path.read_text())

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise SystemExit("IBM_QUANTUM_TOKEN missing")
    from qiskit_ibm_runtime import QiskitRuntimeService

    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance="open-instance")
    meta = json.loads((DATA / "job_submit_meta.json").read_text())
    ids = meta["ids"]
    job = svc.job(JOB_ID)
    status = str(job.status())
    if "DONE" not in status.upper() and getattr(job.status(), "name", "") != "DONE":
        raise SystemExit(f"job not DONE: {status}")
    result = job.result()
    if len(result) != 36:
        raise SystemExit(f"n_pubs={len(result)} != 36")

    counts = []
    for i, cid in enumerate(ids):
        c = extract_counts(result[i], 2)
        kind = (
            "n1_ramsey"
            if cid.startswith("n1_ramsey")
            else "n0_ramsey"
            if cid.startswith("n0_ramsey")
            else "n1_echo"
            if cid.startswith("n1_echo")
            else "readout_cal"
        )
        # parse meta from id
        parts = cid.split("_")
        m = {"id": cid, "kind": kind}
        if kind in ("n1_ramsey", "n0_ramsey", "n1_echo"):
            # e.g. n1_ramsey_t20_X
            t_token = [p for p in parts if p.startswith("t") and p[1:].isdigit()][0]
            m["t_us"] = float(t_token[1:])
            m["basis"] = parts[-1]
            m["neighbor"] = 1 if kind.startswith("n1") else 0
        elif kind == "readout_cal":
            m["state"] = parts[-1]
        counts.append({"id": cid, "kind": kind, "meta": m, "counts": c, "shots": sum(c.values())})

    metrics = None
    billed = None
    try:
        metrics = job.metrics()
        (DATA / "job_metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
        billed = (metrics.get("usage") or {}).get("qpu_charge_time_seconds")
    except Exception as e:
        (DATA / "job_metrics_error.txt").write_text(f"{type(e).__name__}: {e}\n")

    u1 = dict(svc.usage())
    usage_after = {
        "usage_remaining_seconds": int(u1.get("usage_remaining_seconds") or 0),
        "usage_consumed_seconds": int(u1.get("usage_consumed_seconds") or 0),
        "usage_limit_seconds": u1.get("usage_limit_seconds"),
        "usage_period": u1.get("usage_period"),
        "usage_limit_reached": u1.get("usage_limit_reached"),
        "queried_at_et": now_et(),
        "queried_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (DATA / "usage_after.json").write_text(json.dumps(usage_after, indent=2) + "\n")
    u0 = meta.get("usage_before") or {}
    pred = meta.get("telegraph_prediction") or json.loads((DATA / "telegraph_prediction.json").read_text())

    out = {
        "job_id": JOB_ID,
        "submitted": True,
        "backend": "ibm_fez",
        "n_circuits": 36,
        "shots": 1024,
        "fetched_et": now_et(),
        "usage_before": u0,
        "usage_after": usage_after,
        "usage_delta_consumed_s": int(usage_after["usage_consumed_seconds"]) - int(u0.get("usage_consumed_seconds") or 0),
        "metrics_qpu_charge_s": billed,
        "telegraph_prediction": pred,
        "counts": counts,
        "finished_et": now_et(),
        "job_timestamps": (metrics or {}).get("timestamps") if isinstance(metrics, dict) else None,
    }
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def p0_q45(counts: dict) -> float:
    total = sum(counts.values())
    if total == 0:
        return float("nan")
    n0 = sum(v for k, v in counts.items() if str(k)[0] == "0")
    return n0 / total


def filter_spectator(counts: dict, bit: str | None) -> dict:
    """bit None = unheralded; '0'/'1' = postselect q46 (rightmost after normalize)."""
    if bit is None:
        return dict(counts)
    out = {}
    for k, v in counts.items():
        kk = str(k).zfill(2)[-2:]
        if kk[1] == bit:
            out[kk] = out.get(kk, 0) + int(v)
    return out


def series_from_counts(entries: list, kind: str, herald: str | None):
    by_t = {}
    for e in entries:
        if e["kind"] != kind:
            continue
        m = e["meta"]
        t = float(m["t_us"])
        basis = m["basis"]
        c = filter_spectator(e["counts"], herald)
        by_t.setdefault(t, {})[basis] = c
    ts, p0x, p0y, nx, ny = [], [], [], [], []
    for t in sorted(by_t):
        bases = by_t[t]
        if "X" not in bases:
            continue
        cx = bases["X"]
        px = p0_q45(cx)
        n_x = sum(cx.values())
        if "Y" in bases:
            cy = bases["Y"]
            py = p0_q45(cy)
            n_y = sum(cy.values())
        else:
            py, n_y = float("nan"), 0
        if n_x < 8:  # too thin for fit point
            continue
        ts.append(t)
        p0x.append(px)
        p0y.append(py)
        nx.append(n_x)
        ny.append(n_y)
    return {
        "t_us": np.asarray(ts, float),
        "p0x": np.asarray(p0x, float),
        "p0y": np.asarray(p0y, float),
        "nx": np.asarray(nx, int),
        "ny": np.asarray(ny, int),
        "ex": 2 * np.asarray(p0x, float) - 1,
        "ey": 2 * np.asarray(p0y, float) - 1,
    }


def ramsey_p0x(t, V0, T2s, w, phi):
    return 0.5 * (1.0 + V0 * np.exp(-t / np.maximum(T2s, 1e-9)) * np.cos(w * t + phi))


def ramsey_p0y(t, V0, T2s, w, phi):
    return 0.5 * (1.0 + V0 * np.exp(-t / np.maximum(T2s, 1e-9)) * np.sin(w * t + phi))


def fit_ramsey(ser: dict) -> dict:
    ts = ser["t_us"]
    p0x = ser["p0x"]
    p0y = ser["p0y"]
    if len(ts) < 3:
        return {"error": "too_few_points", "T2_star_us": None, "n_points": int(len(ts))}

    def resid(theta):
        V0, T2s, w, phi = theta
        rx = ramsey_p0x(ts, V0, T2s, w, phi) - p0x
        ry = ramsey_p0y(ts, V0, T2s, w, phi) - p0y
        return np.concatenate([rx, ry])

    # amp init from |Bloch|
    amp = np.sqrt(np.clip(ser["ex"], -1, 1) ** 2 + np.clip(ser["ey"], -1, 1) ** 2)
    try:
        p_amp, _ = curve_fit(
            lambda t, V0, T2s: V0 * np.exp(-np.asarray(t) / np.maximum(T2s, 1e-9)),
            ts,
            amp,
            p0=[float(amp[0]) if amp[0] > 0.05 else 0.8, 40.0],
            bounds=([0.01, 1.0], [1.5, 500.0]),
            maxfev=5000,
        )
        V0i, T2i = float(p_amp[0]), float(p_amp[1])
    except Exception:
        V0i, T2i = 0.8, 40.0

    # crude freq from X zero crossings / phase
    w0 = 0.05  # rad/us
    try:
        # FFT peak on complex Bloch
        z = ser["ex"] + 1j * ser["ey"]
        if len(ts) >= 4 and ts[-1] > ts[0]:
            # uniform-ish interpolate
            grid = np.linspace(ts[0], ts[-1], 64)
            zr = np.interp(grid, ts, ser["ex"]) + 1j * np.interp(grid, ts, ser["ey"])
            freqs = np.fft.rfftfreq(len(grid), d=(grid[1] - grid[0]))
            spec = np.abs(np.fft.rfft(zr))
            if len(freqs) > 1:
                k = int(np.argmax(spec[1:]) + 1)
                w0 = float(2 * np.pi * freqs[k])
    except Exception:
        pass

    x0 = np.array([V0i, T2i, w0, 0.0])
    try:
        sol = least_squares(resid, x0, bounds=([0.01, 1.0, -2.0, -np.pi], [1.5, 500.0, 2.0, np.pi]), max_nfev=8000)
        V0, T2s, w, phi = [float(x) for x in sol.x]
        return {
            "T2_star_us": T2s,
            "V0": V0,
            "w_rad_per_us": w,
            "phi": phi,
            "cost": float(sol.cost),
            "success": bool(sol.success),
            "n_points": int(len(ts)),
            "shots_per_point_x": [int(x) for x in ser["nx"]],
            "t_us": [float(t) for t in ts],
        }
    except Exception as e:
        return {"error": str(e), "T2_star_us": None, "n_points": int(len(ts))}


def fit_echo(ser: dict) -> dict:
    ts = ser["t_us"]
    if len(ts) < 2:
        return {"error": "too_few_points", "T2_echo_us": None}
    amp = np.sqrt(np.clip(ser["ex"], -1, 1) ** 2 + np.clip(ser["ey"], -1, 1) ** 2)

    def em(t, V0, T2):
        return V0 * np.exp(-np.asarray(t) / np.maximum(T2, 1e-9))

    try:
        ep, pcov = curve_fit(em, ts, amp, p0=[float(max(amp[0], 0.2)), 80.0], bounds=([0.01, 1.0], [1.5, 800.0]), maxfev=5000)
        se = np.sqrt(np.diag(pcov))
        return {
            "T2_echo_us": float(ep[1]),
            "V0": float(ep[0]),
            "se_T2_us": float(se[1]),
            "n_points": int(len(ts)),
            "t_us": [float(t) for t in ts],
            "amp": [float(a) for a in amp],
        }
    except Exception as e:
        return {"error": str(e), "T2_echo_us": None}


def bootstrap_T2(entries, kind, herald, n_boot=N_BOOT, seed=SEED, echo=False):
    """Resample shots within each circuit, refit; return median and 95% CI of T2."""
    # group circuits by (t, basis)
    by = {}
    for e in entries:
        if e["kind"] != kind:
            continue
        m = e["meta"]
        key = (float(m["t_us"]), m["basis"])
        by[key] = filter_spectator(e["counts"], herald)
    if not by:
        return {"T2_median": None, "ci95": [None, None], "n_ok": 0}

    rng = np.random.default_rng(seed)
    vals = []
    for b in range(n_boot):
        boot_entries = []
        for (t, basis), c in by.items():
            labels = list(c.keys())
            weights = np.array([c[k] for k in labels], dtype=float)
            n = int(weights.sum())
            if n <= 0:
                continue
            draws = rng.multinomial(n, weights / n)
            bc = {labels[i]: int(draws[i]) for i in range(len(labels)) if draws[i]}
            boot_entries.append(
                {
                    "kind": kind,
                    "meta": {"t_us": t, "basis": basis},
                    "counts": bc,
                }
            )
        # rebuild series
        ser = series_from_counts(boot_entries, kind, None)  # already filtered
        if echo:
            fit = fit_echo(ser)
            v = fit.get("T2_echo_us")
        else:
            fit = fit_ramsey(ser)
            v = fit.get("T2_star_us")
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    if len(vals) < max(50, n_boot // 10):
        return {"T2_median": None, "ci95": [None, None], "n_ok": len(vals), "vals_preview": vals[:5]}
    arr = np.asarray(vals)
    return {
        "T2_median": float(np.median(arr)),
        "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        "n_ok": int(len(vals)),
        "mean": float(np.mean(arr)),
    }


def overlaps(ci_a, ci_b) -> bool | None:
    if not ci_a or not ci_b or ci_a[0] is None or ci_b[0] is None:
        return None
    return not (ci_a[1] < ci_b[0] or ci_b[1] < ci_a[0])


def in_ci(value, ci) -> bool | None:
    if value is None or not ci or ci[0] is None:
        return None
    return ci[0] <= value <= ci[1]


def readout_cal_matrix(entries):
    """4x4? Actually 2-qubit computational prep -> measured. Return P(meas|prep) for q46 focus."""
    mats = {}
    for e in entries:
        if e["kind"] != "readout_cal":
            continue
        st = e["meta"]["state"]  # '00','01','10','11' as c45 c46
        mats[st] = e["counts"]
    # fraction q46 measured 1 when prepared 1 vs 0
    def frac_q46_1(counts):
        tot = sum(counts.values()) or 1
        return sum(v for k, v in counts.items() if str(k).zfill(2)[-1] == "1") / tot

    prep0 = {}
    prep1 = {}
    for st, c in mats.items():
        if st[1] == "0":
            prep0[st] = frac_q46_1(c)
        else:
            prep1[st] = frac_q46_1(c)
    return {
        "by_prep_state": {st: {"counts": mats[st], "frac_q46_1": frac_q46_1(mats[st])} for st in mats},
        "mean_P_meas1_given_prep0": float(np.mean(list(prep0.values()))) if prep0 else None,
        "mean_P_meas1_given_prep1": float(np.mean(list(prep1.values()))) if prep1 else None,
    }


def eta_from_fits(n1, n0) -> float | None:
    """In-job η ≈ w_n1 - w_n0 (extra Ramsey frequency)."""
    w1 = n1.get("w_rad_per_us")
    w0 = n0.get("w_rad_per_us")
    if w1 is None or w0 is None:
        return None
    return float(w1 - w0)


def decide(arms: dict) -> dict:
    """Apply PREREG §4 outcome table."""
    n0 = arms["n0_unheralded"]
    n1u = arms["n1_unheralded"]
    n1p1 = arms["n1_post_1"]
    n1p0 = arms["n1_post_0"]
    echo = arms["n1_echo"]
    # For echo vs n0 we only have n1 echo in the 36-circuit package (no n0 echo).
    # PREREG says: echo restores n1 coherence to within CI of n0 echo — but n0 echo was not measured.
    # Locked circuits only have n1 echo. Compare n1 echo T2 to n0 Ramsey T2* as a weaker proxy and flag limitation.
    ci_n0 = n0["boot"]["ci95"]
    ci_n1u = n1u["boot"]["ci95"]
    ci_n1p1 = n1p1["boot"]["ci95"]
    ci_echo = echo["boot"]["ci95"]

    effect_gone = overlaps(ci_n1u, ci_n0) and (
        n1u["fit"].get("T2_star_us") is not None
        and n0["fit"].get("T2_star_us") is not None
        and abs(n1u["fit"]["T2_star_us"] - n0["fit"]["T2_star_us"]) < 10
    )
    model_match = in_ci(PRED_US, ci_n1u)  # unheralded vs frozen ~53
    post_overlaps_n0 = overlaps(ci_n1p1, ci_n0)
    post_still_short = (
        ci_n1p1[1] is not None
        and ci_n0[0] is not None
        and ci_n1p1[1] < ci_n0[0]
    )
    post_partly = (
        n1p1["fit"].get("T2_star_us") is not None
        and n1u["fit"].get("T2_star_us") is not None
        and n0["fit"].get("T2_star_us") is not None
        and n1p1["fit"]["T2_star_us"] > n1u["fit"]["T2_star_us"] + 3
        and (ci_n1p1[1] is None or ci_n0[0] is None or ci_n1p1[1] < ci_n0[0])
    )
    # Echo restored toward n0 Ramsey (proxy; no n0 echo in package)
    echo_restored_proxy = overlaps(ci_echo, ci_n0)
    echo_worse = (
        echo["fit"].get("T2_echo_us") is not None
        and n1u["fit"].get("T2_star_us") is not None
        and echo["fit"]["T2_echo_us"] + 5 < n1u["fit"]["T2_star_us"]
    )
    n0_far_from_74 = n0["fit"].get("T2_star_us") is not None and abs(n0["fit"]["T2_star_us"] - 74.0) > 25
    wide = any(
        (c[0] is None) or (c[1] - c[0] > 80)
        for c in (ci_n0, ci_n1u, ci_n1p1)
        if c and c[0] is not None
    )

    verdict = "Inconclusive"
    reason = []
    if echo_worse or n0_far_from_74:
        verdict = "Changed device day"
        reason.append("n0 far from QDR 74 us or echo worse than Ramsey")
    elif effect_gone:
        verdict = "Effect-gone"
        reason.append("unheralded n1 overlaps n0")
    elif post_overlaps_n0 and model_match:
        verdict = "A-only"
        reason.append("postselected n1 overlaps n0 and unheralded matches ~53 us model")
    elif post_still_short and echo_restored_proxy:
        verdict = "A+B" if model_match else "B"
        reason.append("postselected still short; n1 echo overlaps n0 Ramsey (proxy for n0 echo)")
    elif post_partly and not echo_restored_proxy:
        verdict = "A+C"
        reason.append("postselection partly restores; echo does not close leftover gap")
    elif (post_still_short or (post_overlaps_n0 is False)) and not echo_restored_proxy:
        verdict = "C"
        reason.append("neither postselection nor echo restores n1 toward n0")
    elif wide:
        verdict = "Inconclusive"
        reason.append("CIs too wide")
    else:
        verdict = "Inconclusive"
        reason.append("no row cleanly matched")

    return {
        "verdict": verdict,
        "reason": reason,
        "flags": {
            "effect_gone": effect_gone,
            "model_match_53us": model_match,
            "post_overlaps_n0": post_overlaps_n0,
            "post_still_short": post_still_short,
            "post_partly": post_partly,
            "echo_restored_proxy_vs_n0_ramsey": echo_restored_proxy,
            "echo_worse_than_ramsey": echo_worse,
            "n0_far_from_74": n0_far_from_74,
            "wide_cis": wide,
        },
        "limitation": "Package has n1 echo only (no n0 echo); echo restoration uses n0 Ramsey T2* as proxy.",
    }


def main() -> int:
    hw = fetch_if_needed()
    entries = hw["counts"]
    print(f"[fetch] job={hw['job_id']} n={len(entries)} charge_s={hw.get('metrics_qpu_charge_s')}", flush=True)

    cal = readout_cal_matrix(entries)

    arms_spec = [
        ("n0_unheralded", "n0_ramsey", None, False),
        ("n1_unheralded", "n1_ramsey", None, False),
        ("n1_post_1", "n1_ramsey", "1", False),
        ("n1_post_0", "n1_ramsey", "0", False),
        ("n1_echo", "n1_echo", None, True),
        ("n1_echo_post_1", "n1_echo", "1", True),
    ]
    arms = {}
    for name, kind, herald, is_echo in arms_spec:
        ser = series_from_counts(entries, kind, herald)
        fit = fit_echo(ser) if is_echo else fit_ramsey(ser)
        print(f"[fit] {name} T2={fit.get('T2_star_us') or fit.get('T2_echo_us')} points={fit.get('n_points')}", flush=True)
        boot = bootstrap_T2(entries, kind, herald, echo=is_echo)
        print(f"[boot] {name} median={boot.get('T2_median')} ci={boot.get('ci95')} n_ok={boot.get('n_ok')}", flush=True)
        arms[name] = {"fit": fit, "boot": boot, "series_t": [float(t) for t in ser["t_us"]], "herald": herald}

    eta = eta_from_fits(arms["n1_unheralded"]["fit"], arms["n0_unheralded"]["fit"])
    decision = decide(arms)

    # heralding fractions at longest n1 delay
    long_t = 80.0
    frac_rows = []
    for e in entries:
        if e["kind"] != "n1_ramsey":
            continue
        if float(e["meta"]["t_us"]) != long_t:
            continue
        c = e["counts"]
        tot = sum(c.values()) or 1
        f1 = sum(v for k, v in c.items() if str(k).zfill(2)[-1] == "1") / tot
        frac_rows.append({"id": e["id"], "frac_q46_1": f1, "shots": tot})

    summary = {
        "experiment": "SPECTATOR-DEPHASING",
        "job_id": hw["job_id"],
        "backend": "ibm_fez",
        "qubits": [45, 46],
        "analyzed_et": now_et(),
        "metrics_qpu_charge_s": hw.get("metrics_qpu_charge_s"),
        "usage_delta_consumed_s": hw.get("usage_delta_consumed_s"),
        "usage_remaining_after_s": (hw.get("usage_after") or {}).get("usage_remaining_seconds"),
        "frozen_telegraph_prediction_us": PRED_US,
        "in_job_eta_rad_per_us": eta,
        "readout_cal": cal,
        "arms": {
            k: {
                "T2_us": v["fit"].get("T2_star_us") if "T2_star_us" in v["fit"] else v["fit"].get("T2_echo_us"),
                "fit": v["fit"],
                "bootstrap": v["boot"],
                "herald": v["herald"],
            }
            for k, v in arms.items()
        },
        "n1_t80_herald_frac": frac_rows,
        "decision": decision,
        "prereg_sha256": json.loads((ROOT / "prereg_lock.json").read_text())["prereg_sha256"],
        "qdr_reference_us": {"n0": 74.0, "n1": 42.7},
    }
    (DATA / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")

    # RESULTS.md
    def fmt_arm(a):
        t2 = a["T2_us"]
        ci = a["bootstrap"]["ci95"]
        if t2 is None:
            return "fit failed"
        lo, hi = ci
        return f"{t2:.1f} µs (95% CI {lo:.1f}–{hi:.1f}, boot n={a['bootstrap']['n_ok']})"

    lines = []
    lines.append("# SPECTATOR-DEPHASING — Results")
    lines.append("")
    lines.append(f"**Verdict: {decision['verdict']}**")
    lines.append("")
    lines.append(f"Analyzed {summary['analyzed_et']} (America/New_York). Job `{hw['job_id']}` on ibm_fez q45+q46.")
    lines.append(f"QPU charge {hw.get('metrics_qpu_charge_s')} s; usage delta consumed {hw.get('usage_delta_consumed_s')} s; remaining after {summary['usage_remaining_after_s']} s.")
    lines.append("")
    lines.append("## T2 / T2* fits (bootstrap 95% CI, 2000 resamples)")
    lines.append(f"- n0 Ramsey (unheralded): {fmt_arm(summary['arms']['n0_unheralded'])}")
    lines.append(f"- n1 Ramsey (unheralded): {fmt_arm(summary['arms']['n1_unheralded'])}")
    lines.append(f"- n1 Ramsey postselect q46=1: {fmt_arm(summary['arms']['n1_post_1'])}")
    lines.append(f"- n1 Ramsey postselect q46=0: {fmt_arm(summary['arms']['n1_post_0'])}")
    lines.append(f"- n1 Hahn echo (unheralded): {fmt_arm(summary['arms']['n1_echo'])}")
    lines.append(f"- n1 Hahn echo postselect q46=1: {fmt_arm(summary['arms']['n1_echo_post_1'])}")
    lines.append("")
    lines.append("## Model checks")
    lines.append(f"- Frozen telegraph prediction (pre-submit): {PRED_US:.2f} µs")
    lines.append(f"- In-job η (w_n1 − w_n0): {eta if eta is not None else 'n/a'} rad/µs")
    lines.append(f"- QDR prior: n0=74.0 µs, n1=42.7 µs")
    lines.append(f"- Decision flags: {json.dumps(decision['flags'])}")
    lines.append(f"- Reason: {'; '.join(decision['reason'])}")
    lines.append(f"- Limitation: {decision['limitation']}")
    lines.append("")
    lines.append("## Integrity")
    lines.append("- No new QPU submit from this analysis")
    lines.append("- No NEURON / JARVIS changes")
    lines.append("- No quantum-advantage claim")
    lines.append(f"- Prereg sha256: `{summary['prereg_sha256']}`")
    lines.append("")
    lines.append("Artifacts: `data/counts_hw.json`, `data/analysis.json`, `data/job_metrics.json`")
    (ROOT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"verdict": decision["verdict"], "arms_T2": {k: summary["arms"][k]["T2_us"] for k in summary["arms"]}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
