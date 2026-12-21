#!/usr/bin/env python3
"""Analyze existing IBM job with corrected metrics. Token never written to disk."""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path("/workspace/ibmq")
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, "/workspace/chatbot/quantacap/src")

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime import QiskitRuntimeService

JOB_ID = "dbkva79kdqps739394r0"
BOOT_N = 2000
RNG = np.random.default_rng(20261103)

CHSH_ANGLES = {
    "A": 0.0,
    "A'": math.pi / 2.0,
    "B": math.pi / 4.0,
    "B'": -math.pi / 4.0,
}
CHSH_PAIRS = {
    "AB": ("A", "B"),
    "AB'": ("A", "B'"),
    "A'B": ("A'", "B"),
    "A'B'": ("A'", "B'"),
}
RY_ANGLES = [0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4]

# Must match submit order in run_compare.py
META = (
    [("bell", 2048, 2)]
    + [("ghz3", 2048, 3)]
    + [(f"chsh_{lab}", 1024, 2) for lab in CHSH_PAIRS]
    + [(f"ry_{i}", 1024, 1) for i in range(len(RY_ANGLES))]
    + [("hadamard_rng", 2048, 1)]
)


def normalize_counts(counts: dict, n_qubits: int, reverse: bool = True) -> dict[str, int]:
    """Map Qiskit little-endian bitstrings to big-endian labels (q0 leftmost)."""
    out: Counter = Counter()
    for k, v in counts.items():
        kk = str(k).replace(" ", "")
        if len(kk) < n_qubits:
            kk = kk.zfill(n_qubits)
        elif len(kk) > n_qubits:
            kk = kk[-n_qubits:]
        label = kk[::-1] if reverse else kk
        out[label] += int(v)
    return dict(out)


def counts_to_probs(counts: dict[str, int], n: int) -> dict[str, float]:
    total = sum(counts.values()) or 1
    return {format(i, f"0{n}b"): counts.get(format(i, f"0{n}b"), 0) / total for i in range(2**n)}


def tvd(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def bootstrap_tvd_ci(
    counts_a: dict[str, int],
    counts_b: dict[str, int],
    n: int,
    n_boot: int = BOOT_N,
    seed: int = 0,
) -> dict:
    """Bootstrap CI for TVD between two empirical distributions (resample both).
    If counts_a is treated as fixed theoretical probs, pass theoretical via probs_fixed.
    """
    rng = np.random.default_rng(seed)
    labels = [format(i, f"0{n}b") for i in range(2**n)]
    na = sum(counts_a.values())
    nb = sum(counts_b.values())
    pa = np.array([counts_a.get(l, 0) / max(na, 1) for l in labels])
    pb = np.array([counts_b.get(l, 0) / max(nb, 1) for l in labels])
    point = 0.5 * float(np.abs(pa - pb).sum())
    if na == 0 or nb == 0:
        return {"tvd": point, "ci95": [None, None], "n_boot": 0}
    boots = []
    for _ in range(n_boot):
        sa = rng.multinomial(na, pa)
        sb = rng.multinomial(nb, pb)
        boots.append(0.5 * float(np.abs(sa / na - sb / nb).sum()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"tvd": point, "ci95": [float(lo), float(hi)], "n_boot": n_boot}


def bootstrap_tvd_vs_fixed(
    fixed_probs: dict[str, float],
    counts_b: dict[str, int],
    n: int,
    n_boot: int = BOOT_N,
    seed: int = 0,
) -> dict:
    """TVD of empirical counts vs a fixed reference distribution; bootstrap resamples counts only."""
    rng = np.random.default_rng(seed)
    labels = [format(i, f"0{n}b") for i in range(2**n)]
    nb = sum(counts_b.values())
    pf = np.array([fixed_probs.get(l, 0.0) for l in labels], dtype=float)
    pf = pf / pf.sum() if pf.sum() > 0 else pf
    pb = np.array([counts_b.get(l, 0) / max(nb, 1) for l in labels])
    point = 0.5 * float(np.abs(pf - pb).sum())
    if nb == 0:
        return {"tvd": point, "ci95": [None, None], "n_boot": 0}
    boots = []
    for _ in range(n_boot):
        sb = rng.multinomial(nb, pb)
        boots.append(0.5 * float(np.abs(pf - sb / nb).sum()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"tvd": point, "ci95": [float(lo), float(hi)], "n_boot": n_boot}


def sample_ideal_counts(probs: dict[str, float], shots: int, n: int, seed: int) -> dict[str, int]:
    labels = [format(i, f"0{n}b") for i in range(2**n)]
    p = np.array([probs.get(l, 0.0) for l in labels], dtype=float)
    p = p / p.sum()
    draws = np.random.default_rng(seed).multinomial(shots, p)
    return {labels[i]: int(draws[i]) for i in range(len(labels))}


def correlation_from_probs(probs: dict[str, float]) -> float:
    return (
        probs.get("00", 0)
        + probs.get("11", 0)
        - probs.get("01", 0)
        - probs.get("10", 0)
    )


def bell_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def ghz3_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(0, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    return qc


def chsh_circuit(angle_a: float, angle_b: float) -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(-angle_a, 0)
    qc.ry(-angle_b, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def ry_sweep_circuit(theta: float) -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    qc.ry(theta, 0)
    qc.measure(0, 0)
    return qc


def hadamard_rng_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def statevector_probs(qc: QuantumCircuit) -> dict[str, float]:
    qc2 = qc.remove_final_measurements(inplace=False)
    sv = Statevector.from_instruction(qc2)
    probs_arr = np.real_if_close(sv.probabilities())
    n = qc2.num_qubits
    # Statevector.probabilities() uses little-endian indexing by default in recent qiskit?
    # Actually probabilities() returns P(|q_{n-1}...q0>) with q0 as LSB = index bit 0.
    # Our label format(i) is big-endian q0 leftmost = MSB.
    # So convert: for index i (LSB=q0), label = reverse of format(i, bits).
    out = {}
    for i in range(2**n):
        le = format(i, f"0{n}b")  # MSB = q_{n-1}
        # In Qiskit, basis index bit k corresponds to qubit k (little-endian):
        # index = sum q_k * 2^k, so format(i) with standard binary has LSB on the right = q0.
        # Our convention: label[0]=q0, label[-1]=q_{n-1} => reverse of format's usual MSB-left.
        # format(i,'0nb') is MSB left = bit (n-1). So bit0 (rightmost char) = q0.
        # Our label wants q0 leftmost => reverse.
        label = le[::-1]
        out[label] = float(probs_arr[i])
    return out


def user_circuit_counts(kind: str, shots: int, theta: float | None = None) -> dict[str, int]:
    from quantacap.quantum.backend import create_circuit
    from quantacap.quantum.gates import H, CNOT, RY

    if kind == "bell":
        c = create_circuit(2, backend="statevector", seed=424242)
        xp = c.xp
        c.add(H(xp=xp), [0])
        c.add(CNOT(xp=xp), [0, 1])
        n = 2
    elif kind == "ghz3":
        c = create_circuit(3, backend="statevector", seed=424242)
        xp = c.xp
        c.add(H(xp=xp), [0])
        c.add(CNOT(xp=xp), [0, 1])
        c.add(CNOT(xp=xp), [0, 2])
        n = 3
    elif kind == "ry":
        c = create_circuit(1, backend="statevector", seed=424242)
        xp = c.xp
        c.add(RY(theta, xp=xp), [0])
        n = 1
    else:
        raise ValueError(kind)
    raw = dict(c.measure(shots=shots))
    # quantacap measure returns bitstrings with q0 as leftmost (from format(idx)) matching index MSB?
    # From smoke test: Bell gave {'11':53,'00':47} — correct entangled outcomes.
    # probs were [0.5,0,0,0.5] for |00>,|01>,|10>,|11> in standard index order.
    # measure uses same indexing: format(i) big-endian style where index bit0 is rightmost in string.
    # Wait: format(0,'02b')='00', format(1)='01', format(2)='10', format(3)='11'
    # If psi index 0=|00>, 3=|11> with q0 as first qubit in kron (usual), format has q0 as MSB=left.
    # Smoke: {'11','00'} — so labels are already q0-left. GOOD — same as our convention.
    out = {format(i, f"0{n}b"): 0 for i in range(2**n)}
    for k, v in raw.items():
        if isinstance(k, int):
            lab = format(k, f"0{n}b")
        else:
            lab = str(k).zfill(n)[-n:]
        if lab in out:
            out[lab] += int(v)
    return out


def extract_bitarray_counts(pub_res) -> dict:
    data = pub_res.data
    bitarray = None
    for name in ("meas", "c", "cr"):
        if hasattr(data, name):
            bitarray = getattr(data, name)
            break
    if bitarray is None:
        for name in dir(data):
            if name.startswith("_"):
                continue
            attr = getattr(data, name)
            if hasattr(attr, "get_counts"):
                bitarray = attr
                break
    if bitarray is None:
        raise RuntimeError(f"No BitArray; fields={[x for x in dir(data) if not x.startswith('_')]}")
    return bitarray.get_counts()


def monobit_nist(bits: str) -> dict:
    """NIST SP 800-22 Frequency (Monobit) test."""
    n = len(bits)
    s = sum(1 if b == "1" else -1 for b in bits)
    sobs = abs(s) / math.sqrt(n)
    # erfc approx via math
    p = math.erfc(sobs / math.sqrt(2))
    return {"n": n, "S_n": s, "p_value": p, "pass_p_ge_0.01": p >= 0.01}


def runs_nist(bits: str) -> dict:
    """NIST SP 800-22 Runs test."""
    n = len(bits)
    ones = bits.count("1")
    pi = ones / n
    if abs(pi - 0.5) >= 2 / math.sqrt(n):
        return {
            "n": n,
            "pi": pi,
            "p_value": None,
            "pass_p_ge_0.01": False,
            "note": "prerequisite monobit-like proportion failed; runs test not applicable",
        }
    v = 1 + sum(1 for i in range(1, n) if bits[i] != bits[i - 1])
    numer = abs(v - 2 * n * pi * (1 - pi))
    denom = 2 * math.sqrt(2 * n) * pi * (1 - pi)
    p = math.erfc(numer / denom) if denom > 0 else 0.0
    return {"n": n, "pi": pi, "V_n": v, "p_value": p, "pass_p_ge_0.01": p >= 0.01}


def serial_corr(bits: str, lag: int = 1) -> float:
    x = np.array([1 if b == "1" else 0 for b in bits], dtype=float)
    if len(x) <= lag:
        return float("nan")
    a, b = x[:-lag], x[lag:]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main():
    print("Loading job", JOB_ID)
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=os.environ["IBM_QUANTUM_TOKEN"],
        instance="open-instance",
    )
    job = service.job(JOB_ID)
    backend = job.backend()
    result = job.result()
    metrics_job = job.metrics()
    usage = None
    try:
        usage = job.usage()
    except Exception:
        pass

    qpu_seconds = None
    if isinstance(metrics_job, dict):
        u = metrics_job.get("usage", {})
        qpu_seconds = u.get("qpu_charge_time_seconds")
        if qpu_seconds is None and "details" in u:
            pass

    # Hardware counts
    hw_counts = {}
    for i, (name, shots, nq) in enumerate(META):
        raw = extract_bitarray_counts(result[i])
        hw_counts[name] = normalize_counts(raw, nq, reverse=True)
        # sanity: total shots
        tot = sum(hw_counts[name].values())
        print(f"hw {name}: shots={tot} keys={sorted(hw_counts[name])[:8]}")

    # Ideal circuits / probs (same conventions)
    circuits = {
        "bell": bell_circuit(),
        "ghz3": ghz3_circuit(),
    }
    for lab, (ak, bk) in CHSH_PAIRS.items():
        circuits[f"chsh_{lab}"] = chsh_circuit(CHSH_ANGLES[ak], CHSH_ANGLES[bk])
    for i, th in enumerate(RY_ANGLES):
        circuits[f"ry_{i}"] = ry_sweep_circuit(th)
    circuits["hadamard_rng"] = hadamard_rng_circuit()

    ideal_probs = {name: statevector_probs(circuits[name]) for name, _, _ in META}

    # Verify Bell ideal is ~50/50 on 00/11
    print("ideal bell", ideal_probs["bell"])
    print("ideal ghz", ideal_probs["ghz3"])

    # User simulator at IDENTICAL shot counts
    user_counts = {
        "bell": user_circuit_counts("bell", 2048),
        "ghz3": user_circuit_counts("ghz3", 2048),
    }
    for i, th in enumerate(RY_ANGLES):
        user_counts[f"ry_{i}"] = user_circuit_counts("ry", 1024, theta=th)

    from quantacap.experiments.chsh import run_chsh
    from quantacap.experiments.chsh_ybit import run_chsh_y

    plain = run_chsh(shots=1024, depol=0.0, seed=424242, backend="statevector")
    ybit = run_chsh_y(
        shots=1024,
        depol=0.0,
        seed=424242,
        seed_id="ibmq.compare",
        lam=0.85,
        eps=0.02,
        delta=0.03,
        graph_nodes=512,
        graph_out=3,
        graph_gamma=0.87,
        backend="statevector",
    )
    for lab in CHSH_PAIRS:
        # plain/ybit counts already use format(outcome,'02b') matching index order
        user_counts[f"chsh_{lab}"] = {
            format(i, "02b"): int(plain["counts"][lab].get(format(i, "02b"), 0))
            for i in range(4)
        }
        # fix totals if missing
        # actually rebuild from dict
        user_counts[f"chsh_{lab}"] = {
            k: int(v) for k, v in plain["counts"][lab].items()
        }
        # ensure all keys
        for i in range(4):
            user_counts[f"chsh_{lab}"].setdefault(format(i, "02b"), 0)

    ybit_counts = {}
    for lab in CHSH_PAIRS:
        ybit_counts[lab] = {k: int(v) for k, v in ybit["counts"][lab].items()}
        for i in range(4):
            ybit_counts[lab].setdefault(format(i, "02b"), 0)

    # Sampling-noise baseline: ideal multinomial at same shots
    sample_counts = {}
    for name, shots, nq in META:
        sample_counts[name] = sample_ideal_counts(ideal_probs[name], shots, nq, seed=hash(name) % (2**31))

    # Noise-aware Aer from backend
    print("Building/running noise model sims...")
    try:
        noise_model = NoiseModel.from_backend(backend)
        (OUT / "noise_model_meta.json").write_text(
            json.dumps(
                {
                    "backend": backend.name,
                    "noise_model_basis_gates": list(noise_model.basis_gates),
                    "to_dict_keys": list(noise_model.to_dict().keys()),
                },
                indent=2,
            )
        )
        # Refresh full noise model file if missing/old
        if not (OUT / "noise_model.json").exists() or (OUT / "noise_model.json").stat().st_size < 1000:
            (OUT / "noise_model.json").write_text(json.dumps(noise_model.to_dict(), default=str))
        noisy_sim = AerSimulator(noise_model=noise_model)
        noisy_counts = {}
        for name, shots, nq in META:
            tqc = transpile(circuits[name], backend, optimization_level=1)
            res = noisy_sim.run(tqc, shots=shots, seed_simulator=12345).result()
            noisy_counts[name] = normalize_counts(res.get_counts(), nq, reverse=True)
        print("noisy aer done")
    except Exception as e:
        print("noise sim failed", type(e).__name__, str(e)[:400])
        noisy_counts = {}
        noise_model = None

    # Refresh calibration with working property access
    props = backend.properties()
    cal = {
        "backend": backend.name,
        "num_qubits": backend.num_qubits,
        "last_update": str(props.last_update_date),
        "captured_at": datetime.now().astimezone().isoformat(),
        "job_id": JOB_ID,
        "qubits": [],
    }
    for q in range(min(12, backend.num_qubits)):
        entry = {"q": q}
        for key, fn in [("T1", props.t1), ("T2", props.t2), ("readout_error", props.readout_error), ("frequency", props.frequency)]:
            try:
                entry[key] = fn(q)
            except Exception as e:
                entry[key] = f"err:{type(e).__name__}"
        cal["qubits"].append(entry)
    # gate errors for first few ECR/CZ/SX
    cal["gates_sample"] = []
    for g in props.gates[:40]:
        try:
            cal["gates_sample"].append(
                {"gate": g.gate, "qubits": list(g.qubits), "params": {p.name: p.value for p in g.parameters}}
            )
        except Exception:
            pass
    (OUT / "calibration.json").write_text(json.dumps(cal, indent=2, default=str))

    def four_way(name: str, nq: int, shots: int, user_c: dict[str, int] | None) -> dict:
        hw = hw_counts[name]
        ideal_p = ideal_probs[name]
        samp = sample_counts[name]
        block = {
            "shots": shots,
            "n_qubits": nq,
            "hardware_probs": counts_to_probs(hw, nq),
            "ideal_probs": ideal_p,
            "tvd_vs_hardware": {},
        }
        # ideal (fixed) vs hw
        block["tvd_vs_hardware"]["ideal_statevector"] = bootstrap_tvd_vs_fixed(ideal_p, hw, nq, seed=11)
        # sampling baseline vs hw (both empirical)
        block["tvd_vs_hardware"]["sampling_noise_baseline"] = bootstrap_tvd_ci(samp, hw, nq, seed=12)
        # noisy aer vs hw
        if name in noisy_counts:
            block["tvd_vs_hardware"]["noisy_aer"] = bootstrap_tvd_ci(noisy_counts[name], hw, nq, seed=13)
            block["noisy_aer_probs"] = counts_to_probs(noisy_counts[name], nq)
        else:
            block["tvd_vs_hardware"]["noisy_aer"] = None
        # user sim vs hw
        if user_c is not None:
            block["user_sim_probs"] = counts_to_probs(user_c, nq)
            block["tvd_vs_hardware"]["user_sim"] = bootstrap_tvd_ci(user_c, hw, nq, seed=14)
            block["tvd_user_vs_ideal"] = bootstrap_tvd_vs_fixed(ideal_p, user_c, nq, seed=15)
        else:
            block["tvd_vs_hardware"]["user_sim"] = None
        block["sampling_baseline_probs"] = counts_to_probs(samp, nq)
        return block

    report = {
        "job_id": JOB_ID,
        "backend": backend.name,
        "qpu_charge_time_seconds": qpu_seconds,
        "usage_raw": usage,
        "metrics_usage": metrics_job.get("usage") if isinstance(metrics_job, dict) else None,
        "timestamps_utc": metrics_job.get("timestamps") if isinstance(metrics_job, dict) else None,
        "bit_label_convention": "big-endian strings with qubit 0 as leftmost character; Qiskit counts reversed from little-endian",
        "shots_per_circuit": {n: s for n, s, _ in META},
        "mapping": {
            "quantacap_Circuit": (
                "Classical statevector simulator with H/CNOT/RY. Can express Bell, GHZ-3, RY sweep, "
                "and the CHSH Bell experiment faithfully. Computes quantum amplitudes/Born-rule probs "
                "on a classical computer — NOT a physical quantum computer."
            ),
            "run_chsh_plain": (
                "Builds Bell statevector, applies measurement-basis rotations, reads Born-rule correlations. "
                "S is computed from quantum formulas (density matrix / statevector), so S can exceed 2 "
                "without implying local-hidden-variable violation on physical hardware. A classical program "
                "evaluating quantum predictions is allowed to output Tsirelson-bound values."
            ),
            "run_chsh_ybit": (
                "Starts from the same quantum Bell statevector, then applies classical YBit/ZBit phase nudges, "
                "GGraph angle shifts, and a blend toward a product (separable) distribution. Still classical. "
                "Not a genuinely local hidden-variable model of the raw Bell experiment (it begins from the "
                "entangled quantum state); also not a general multi-qubit circuit simulator."
            ),
            "YBit_ZBit_GGraph_alone": "Cannot express arbitrary circuits; Y/Z/G are scalar/graph primitives.",
        },
        "circuits": {},
        "chsh": {},
        "random_bits": {},
    }

    # Bell / GHZ / RY
    report["circuits"]["bell"] = four_way("bell", 2, 2048, user_counts["bell"])
    report["circuits"]["ghz3"] = four_way("ghz3", 3, 2048, user_counts["ghz3"])
    report["circuits"]["ry_sweep"] = {}
    for i, th in enumerate(RY_ANGLES):
        name = f"ry_{i}"
        block = four_way(name, 1, 1024, user_counts[name])
        block["theta"] = th
        report["circuits"]["ry_sweep"][name] = block

    # CHSH — plain user + ybit user separately
    def chsh_S(prob_by_lab: dict) -> tuple[float, dict]:
        terms = {lab: correlation_from_probs(prob_by_lab[lab]) for lab in CHSH_PAIRS}
        S = terms["AB"] + terms["AB'"] + terms["A'B"] - terms["A'B'"]
        return float(S), terms

    hw_chsh_p = {lab: counts_to_probs(hw_counts[f"chsh_{lab}"], 2) for lab in CHSH_PAIRS}
    ideal_chsh_p = {lab: ideal_probs[f"chsh_{lab}"] for lab in CHSH_PAIRS}
    user_chsh_p = {lab: counts_to_probs(user_counts[f"chsh_{lab}"], 2) for lab in CHSH_PAIRS}
    ybit_chsh_p = {lab: counts_to_probs(ybit_counts[lab], 2) for lab in CHSH_PAIRS}
    noisy_chsh_p = (
        {lab: counts_to_probs(noisy_counts[f"chsh_{lab}"], 2) for lab in CHSH_PAIRS}
        if all(f"chsh_{lab}" in noisy_counts for lab in CHSH_PAIRS)
        else None
    )
    samp_chsh_p = {lab: counts_to_probs(sample_counts[f"chsh_{lab}"], 2) for lab in CHSH_PAIRS}

    S_hw, terms_hw = chsh_S(hw_chsh_p)
    S_ideal, terms_ideal = chsh_S(ideal_chsh_p)
    S_user, terms_user = chsh_S(user_chsh_p)
    S_ybit, terms_ybit = chsh_S(ybit_chsh_p)
    S_noisy = chsh_S(noisy_chsh_p)[0] if noisy_chsh_p else None
    S_samp, _ = chsh_S(samp_chsh_p)

    # Bootstrap CI for hardware S
    def bootstrap_S_hw(n_boot=BOOT_N):
        labs = list(CHSH_PAIRS)
        counts_list = [hw_counts[f"chsh_{lab}"] for lab in labs]
        labels4 = ["00", "01", "10", "11"]
        ps = []
        ns = []
        for c in counts_list:
            n = sum(c.values())
            ns.append(n)
            ps.append(np.array([c.get(l, 0) / max(n, 1) for l in labels4]))
        boots = []
        rng = np.random.default_rng(99)
        for _ in range(n_boot):
            probs = {}
            for lab, p, n in zip(labs, ps, ns):
                draw = rng.multinomial(n, p)
                pr = {labels4[i]: draw[i] / n for i in range(4)}
                probs[lab] = pr
            boots.append(chsh_S(probs)[0])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return float(lo), float(hi)

    S_hw_lo, S_hw_hi = bootstrap_S_hw()

    per_setting = {}
    for lab in CHSH_PAIRS:
        name = f"chsh_{lab}"
        per_setting[lab] = {
            "tvd_vs_hardware": {
                "user_plain_quantacap": bootstrap_tvd_ci(user_counts[name], hw_counts[name], 2, seed=20),
                "user_ybit": bootstrap_tvd_ci(ybit_counts[lab], hw_counts[name], 2, seed=21),
                "ideal_statevector": bootstrap_tvd_vs_fixed(ideal_probs[name], hw_counts[name], 2, seed=22),
                "sampling_noise_baseline": bootstrap_tvd_ci(sample_counts[name], hw_counts[name], 2, seed=23),
                "noisy_aer": bootstrap_tvd_ci(noisy_counts[name], hw_counts[name], 2, seed=24)
                if name in noisy_counts
                else None,
            }
        }

    # Mean TVD across CHSH settings
    def mean_tvd(key):
        vals = []
        for lab in CHSH_PAIRS:
            entry = per_setting[lab]["tvd_vs_hardware"][key]
            if entry:
                vals.append(entry["tvd"])
        return float(np.mean(vals)) if vals else None

    report["chsh"] = {
        "angles": CHSH_ANGLES,
        "S": {
            "hardware": S_hw,
            "hardware_ci95": [S_hw_lo, S_hw_hi],
            "ideal_statevector": S_ideal,
            "user_plain_quantacap": S_user,
            "user_plain_analytic_from_run_chsh": float(plain["S"]),
            "user_ybit": S_ybit,
            "user_ybit_analytic_from_run_chsh_y": float(ybit["S"]),
            "noisy_aer": S_noisy,
            "sampling_baseline": S_samp,
            "classical_chsh_bound": 2.0,
            "tsirelson_bound": 2 * math.sqrt(2),
        },
        "interpretation": {
            "what_S_gt_2_means": (
                "Under the usual CHSH assumptions (locality, realism/outcome definiteness, fair sampling, "
                "freedom of choice, etc.), an experimental S>2 rules out local hidden-variable models for "
                "that physical setup. A classical simulator that computes quantum correlations can also "
                "output S>2; that does NOT make it a physical quantum computer, and it does NOT demonstrate "
                "an experimental Bell violation."
            ),
            "user_plain_source": (
                "quantacap run_chsh: S is computed from quantum statevector / Born-rule measurement "
                "probabilities on a Bell state (quantum formulas evaluated classically)."
            ),
            "user_ybit_source": (
                "run_chsh_y: starts from the same entangled quantum statevector, then applies classical "
                "YBit/ZBit/GGraph modulations and blends toward a product distribution. Not a genuinely "
                "local model of the raw Bell experiment; also not physical quantum hardware."
            ),
            "no_quantum_advantage_claimed": True,
        },
        "terms": {
            "hardware": terms_hw,
            "ideal": terms_ideal,
            "user_plain": terms_user,
            "user_ybit": terms_ybit,
        },
        "per_setting_tvd": per_setting,
        "mean_tvd_vs_hardware": {
            "user_plain_quantacap": mean_tvd("user_plain_quantacap"),
            "user_ybit": mean_tvd("user_ybit"),
            "ideal_statevector": mean_tvd("ideal_statevector"),
            "sampling_noise_baseline": mean_tvd("sampling_noise_baseline"),
            "noisy_aer": mean_tvd("noisy_aer"),
        },
        "ybit_mod": ybit.get("mod"),
    }

    # Random bits — exploratory, uncertified
    rng_counts = hw_counts["hadamard_rng"]
    bits_list = []
    for bit, cnt in sorted(rng_counts.items()):
        bits_list.extend([bit[-1]] * cnt)
    # Deterministic shuffle for a reusable pool (NOT a claim of physical temporal order)
    shuffler = np.random.default_rng(0)
    shuffler.shuffle(bits_list)
    bits = "".join(bits_list[:2000])
    (OUT / "random_bits.txt").write_text(bits + "\n")
    ones = bits.count("1")
    report["random_bits"] = {
        "status": "exploratory, uncertified",
        "n_bits": len(bits),
        "source": "single-qubit Hadamard + Z-measure on ibm_marrakesh; counts expanded and shuffled — not a certified QRNG protocol",
        "bias": {
            "ones_fraction": ones / len(bits),
            "zeros_fraction": 1 - ones / len(bits),
            "expected": 0.5,
        },
        "serial_correlation_lag1": serial_corr(bits, 1),
        "serial_correlation_lag2": serial_corr(bits, 2),
        "nist_sp800_22_monobit": monobit_nist(bits),
        "nist_sp800_22_runs": runs_nist(bits),
        "certification_note": (
            "Passing monobit/runs is a minimal sanity check only. Cryptographic or scientific "
            "certification requires a proper QRNG protocol (entropy source characterization, "
            "side-channel analysis, composition theorems, etc.). Do not treat these bits as trusted randomness."
        ),
    }

    # Summary TVD table for RESULTS
    def summarize_tvd(block):
        out = {}
        for k, v in block["tvd_vs_hardware"].items():
            if v is None:
                out[k] = None
            else:
                out[k] = {"tvd": v["tvd"], "ci95": v["ci95"]}
        return out

    report["summary_tvd_vs_hardware"] = {
        "bell": summarize_tvd(report["circuits"]["bell"]),
        "ghz3": summarize_tvd(report["circuits"]["ghz3"]),
        "ry_mean": {},
        "chsh_mean": report["chsh"]["mean_tvd_vs_hardware"],
    }
    # mean RY TVDs
    ry_keys = ["user_sim", "ideal_statevector", "sampling_noise_baseline", "noisy_aer"]
    for k in ry_keys:
        vals = []
        for i in range(len(RY_ANGLES)):
            e = report["circuits"]["ry_sweep"][f"ry_{i}"]["tvd_vs_hardware"].get(k)
            if e:
                vals.append(e["tvd"])
        report["summary_tvd_vs_hardware"]["ry_mean"][k] = float(np.mean(vals)) if vals else None

    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    (OUT / "hw_counts.json").write_text(json.dumps(hw_counts, indent=2))
    print("QPU seconds:", qpu_seconds)
    print("CHSH S hw/ideal/user/ybit:", S_hw, S_ideal, S_user, S_ybit)
    print("Bell TVDs", report["summary_tvd_vs_hardware"]["bell"])
    print("GHZ TVDs", report["summary_tvd_vs_hardware"]["ghz3"])
    print("CHSH mean TVDs", report["chsh"]["mean_tvd_vs_hardware"])
    print("random bits ones%", report["random_bits"]["bias"]["ones_fraction"])
    print("DONE")
    return report


if __name__ == "__main__":
    main()
