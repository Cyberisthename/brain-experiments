#!/usr/bin/env python3
"""Compare quantacap (user sim) vs ideal Qiskit vs real IBM hardware.

Token is read from IBM_QUANTUM_TOKEN env only; never written to disk.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path("/workspace/ibmq")
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

# User simulator on PYTHONPATH
sys.path.insert(0, "/workspace/chatbot/quantacap/src")

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

# ---- utils ----

def counts_to_probs(counts: dict, n_qubits: int) -> dict[str, float]:
    total = sum(counts.values()) or 1
    probs = {}
    for i in range(2**n_qubits):
        key = format(i, f"0{n_qubits}b")
        # accept both endiannesses / missing keys
        c = counts.get(key, 0)
        if c == 0:
            # qiskit often returns little-endian measured bitstrings as-is
            c = counts.get(key[::-1], 0) if key != key[::-1] else 0
        probs[key] = c / total
    # If keys don't match our labeling, redistribute from raw counts
    if abs(sum(probs.values()) - 1.0) > 1e-6 and total > 0:
        # normalize whatever keys we got into fixed-width labels
        probs = {format(i, f"0{n_qubits}b"): 0.0 for i in range(2**n_qubits)}
        for k, v in counts.items():
            kk = k.replace(" ", "")
            if len(kk) < n_qubits:
                kk = kk.zfill(n_qubits)
            elif len(kk) > n_qubits:
                kk = kk[-n_qubits:]
            # Prefer treating qiskit bitstring as qubit0 = rightmost (little endian)
            # Convert to our big-endian label (qubit0 leftmost) by reversing
            label = kk[::-1]
            if label in probs:
                probs[label] += v / total
            elif kk in probs:
                probs[kk] += v / total
        s = sum(probs.values())
        if s > 0:
            probs = {k: v / s for k, v in probs.items()}
    return probs


def normalize_qiskit_counts(counts: dict, n_qubits: int, reverse: bool = True) -> dict[str, int]:
    """Map Sampler bitstrings to big-endian labels (q0 leftmost)."""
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


def tvd(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def statevector_probs(qc: QuantumCircuit) -> dict[str, float]:
    # drop measurements for statevector
    qc2 = qc.remove_final_measurements(inplace=False)
    sv = Statevector.from_instruction(qc2)
    probs_arr = np.real_if_close(sv.probabilities())
    n = qc2.num_qubits
    return {format(i, f"0{n}b"): float(probs_arr[i]) for i in range(2**n)}


def correlation_from_probs(probs: dict[str, float]) -> float:
    """E = P00 + P11 - P01 - P10 with big-endian labels ab."""
    return (
        probs.get("00", 0)
        + probs.get("11", 0)
        - probs.get("01", 0)
        - probs.get("10", 0)
    )


# ---- circuit builders (Qiskit) ----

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
    """Bell pair + RY(-angle) measurement basis (matches quantacap chsh.py)."""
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


# ---- user simulator ----

def user_bell_probs(shots: int = 20000) -> dict[str, float]:
    from quantacap.quantum.backend import create_circuit
    from quantacap.quantum.gates import H, CNOT
    from quantacap.quantum.xp import to_numpy

    c = create_circuit(2, backend="statevector", seed=424242)
    xp = getattr(c, "xp", None)
    c.add(H(xp=xp), [0])
    c.add(CNOT(xp=xp), [0, 1])
    counts = c.measure(shots=shots)
    # measure_counts likely returns int keys or bitstrings — normalize
    n = 2
    raw = {}
    for k, v in dict(counts).items():
        if isinstance(k, int):
            label = format(k, f"0{n}b")
        else:
            label = str(k).zfill(n)[-n:]
        raw[label] = raw.get(label, 0) + int(v)
    total = sum(raw.values()) or 1
    return {format(i, f"0{n}b"): raw.get(format(i, f"0{n}b"), 0) / total for i in range(2**n)}


def user_ghz3_probs(shots: int = 20000) -> dict[str, float]:
    from quantacap.quantum.backend import create_circuit
    from quantacap.quantum.gates import H, CNOT

    c = create_circuit(3, backend="statevector", seed=424242)
    xp = getattr(c, "xp", None)
    c.add(H(xp=xp), [0])
    c.add(CNOT(xp=xp), [0, 1])
    c.add(CNOT(xp=xp), [0, 2])
    counts = c.measure(shots=shots)
    n = 3
    raw = {}
    for k, v in dict(counts).items():
        if isinstance(k, int):
            label = format(k, f"0{n}b")
        else:
            label = str(k).zfill(n)[-n:]
        raw[label] = raw.get(label, 0) + int(v)
    total = sum(raw.values()) or 1
    return {format(i, f"0{n}b"): raw.get(format(i, f"0{n}b"), 0) / total for i in range(2**n)}


def user_ry_probs(theta: float, shots: int = 20000) -> dict[str, float]:
    from quantacap.quantum.backend import create_circuit
    from quantacap.quantum.gates import RY

    c = create_circuit(1, backend="statevector", seed=424242)
    xp = getattr(c, "xp", None)
    c.add(RY(theta, xp=xp), [0])
    counts = c.measure(shots=shots)
    raw = {}
    for k, v in dict(counts).items():
        if isinstance(k, int):
            label = format(k, "01b")
        else:
            label = str(k)[-1]
        raw[label] = raw.get(label, 0) + int(v)
    total = sum(raw.values()) or 1
    return {"0": raw.get("0", 0) / total, "1": raw.get("1", 0) / total}


def user_chsh(shots: int = 20000):
    from quantacap.experiments.chsh import run_chsh
    from quantacap.experiments.chsh_ybit import run_chsh_y

    plain = run_chsh(shots=shots, depol=0.0, seed=424242, backend="statevector")
    ybit = run_chsh_y(
        shots=shots,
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
    return plain, ybit


def counts_dict_to_probs(counts: dict, n: int) -> dict[str, float]:
    total = sum(counts.values()) or 1
    out = {format(i, f"0{n}b"): 0.0 for i in range(2**n)}
    for k, v in counts.items():
        kk = str(k).zfill(n)[-n:]
        if kk in out:
            out[kk] += v / total
    s = sum(out.values())
    if s > 0:
        out = {k: v / s for k, v in out.items()}
    return out


def main():
    shots_bell = 2048
    shots_ghz = 2048
    shots_chsh = 1024
    shots_ry = 1024
    shots_rng = 2048
    ry_angles = [0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4]

    print("=== User simulator (quantacap) ===")
    user_bell = user_bell_probs(20000)
    user_ghz = user_ghz3_probs(20000)
    user_ry = {f"ry_{i}": user_ry_probs(th, 20000) for i, th in enumerate(ry_angles)}
    plain_chsh, ybit_chsh = user_chsh(20000)
    print("user Bell", user_bell)
    print("user GHZ", user_ghz)
    print("user CHSH plain S", plain_chsh["S"], "ybit S", ybit_chsh["S"])

    # Ideal + hardware circuits
    jobs_meta = []
    circuits = []

    def add(name, qc, shots, nq):
        jobs_meta.append({"name": name, "shots": shots, "n_qubits": nq})
        circuits.append(qc)

    add("bell", bell_circuit(), shots_bell, 2)
    add("ghz3", ghz3_circuit(), shots_ghz, 3)
    for label, (ak, bk) in CHSH_PAIRS.items():
        add(f"chsh_{label}", chsh_circuit(CHSH_ANGLES[ak], CHSH_ANGLES[bk]), shots_chsh, 2)
    for i, th in enumerate(ry_angles):
        add(f"ry_{i}", ry_sweep_circuit(th), shots_ry, 1)
    add("hadamard_rng", hadamard_rng_circuit(), shots_rng, 1)

    ideal = {}
    for meta, qc in zip(jobs_meta, circuits):
        ideal[meta["name"]] = statevector_probs(qc)

    print("=== Connect IBM ===")
    token = os.environ["IBM_QUANTUM_TOKEN"]
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=token,
        instance="open-instance",
    )
    backend = service.least_busy(simulator=False, operational=True)
    print("backend", backend.name, "qubits", backend.num_qubits)

    # Calibration / noise snapshot (no secrets)
    props = backend.properties()
    cal = {
        "backend": backend.name,
        "num_qubits": backend.num_qubits,
        "last_update": str(props.last_update_date),
        "captured_at_et_approx": datetime.now().astimezone().isoformat(),
        "qubits": [],
        "gates_sample": [],
    }
    for q in range(min(8, backend.num_qubits)):
        try:
            cal["qubits"].append(
                {
                    "q": q,
                    "T1": props.t1(q),
                    "T2": props.t2(q),
                    "readout_error": props.readout_error(q),
                    "freq_Hz": props.frequency(q),
                }
            )
        except Exception as e:
            cal["qubits"].append({"q": q, "error": type(e).__name__})
    # sample a few CX / ECR errors if present
    for g in props.gates[:30]:
        try:
            cal["gates_sample"].append(
                {
                    "gate": g.gate,
                    "qubits": list(g.qubits),
                    "params": {p.name: p.value for p in g.parameters},
                }
            )
        except Exception:
            pass
    (OUT / "calibration.json").write_text(json.dumps(cal, indent=2, default=str))

    print("=== Build noise model ===")
    try:
        noise_model = NoiseModel.from_backend(backend)
        nm_path = OUT / "noise_model.json"
        # NoiseModel.to_dict exists
        nm_path.write_text(json.dumps(noise_model.to_dict(), indent=2, default=str))
        noisy_sim = AerSimulator(noise_model=noise_model)
        noisy_probs = {}
        for meta, qc in zip(jobs_meta, circuits):
            tqc = transpile(qc, backend)
            # run on noisy aer with same shots
            job = noisy_sim.run(tqc, shots=meta["shots"])
            result = job.result()
            cdict = result.get_counts()
            norm = normalize_qiskit_counts(cdict, meta["n_qubits"], reverse=True)
            noisy_probs[meta["name"]] = counts_dict_to_probs(norm, meta["n_qubits"])
        print("noise model sims done")
    except Exception as e:
        print("noise model failed:", type(e).__name__, str(e)[:300])
        noise_model = None
        noisy_probs = {}

    print("=== Submit hardware job (batched) ===")
    # Transpile all to backend; SamplerV2 uses pubs
    tcircuits = [transpile(qc, backend, optimization_level=1) for qc in circuits]
    sampler = Sampler(mode=backend)
    # SamplerV2: run list of (circuit,) pubs with shots via options
    sampler.options.default_shots = max(m["shots"] for m in jobs_meta)
    # Better: pass shots per pub if supported — use pub options
    pubs = []
    for meta, tqc in zip(jobs_meta, tcircuits):
        pubs.append((tqc,))  # shots via run(shots=) if uniform; we'll use max and note

    # Use uniform shots = 2048 for simplicity to one job; CHSH/ry use 1024 by subsampling? 
    # Prefer per-circuit shots via SamplerPub with shots.
    from qiskit.primitives import SamplerPubResult  # noqa: F401
    try:
        from qiskit_ibm_runtime import SamplerPub
    except Exception:
        SamplerPub = None

    # Build pubs with individual shots using PrimitiveUnifiedPublishing style:
    # In Runtime SamplerV2, run accepts pubs as (circuit, parameter_values, shots) or SamplerPub
    pubs2 = []
    for meta, tqc in zip(jobs_meta, tcircuits):
        pubs2.append((tqc, None, meta["shots"]))

    t0 = time.time()
    job = sampler.run(pubs2)
    print("job_id", job.job_id())
    result = job.result()
    wall = time.time() - t0
    print("wall_s", round(wall, 1))

    # usage / QPU seconds if available
    qpu_seconds = None
    usage_raw = None
    try:
        usage = job.usage()
        usage_raw = usage
        if isinstance(usage, (int, float)):
            qpu_seconds = float(usage)
        elif isinstance(usage, dict):
            qpu_seconds = float(usage.get("seconds", usage.get("qpu_usage", list(usage.values())[0])))
        else:
            qpu_seconds = float(usage)
    except Exception as e:
        print("usage() unavailable:", type(e).__name__)
        try:
            meta_job = job.metrics()
            usage_raw = meta_job
            # metrics often has 'usage' -> {'quantum_seconds': ...}
            if isinstance(meta_job, dict):
                u = meta_job.get("usage", meta_job)
                if isinstance(u, dict):
                    qpu_seconds = float(u.get("quantum_seconds", u.get("seconds", 0)) or 0)
        except Exception as e2:
            print("metrics unavailable:", type(e2).__name__)

    hw_probs = {}
    hw_counts = {}
    for i, meta in enumerate(jobs_meta):
        pub_res = result[i]
        # BitArray in data.c or first classical register
        data = pub_res.data
        # find BitArray
        bitarray = None
        if hasattr(data, "meas"):
            bitarray = data.meas
        elif hasattr(data, "c"):
            bitarray = data.c
        else:
            # iterate fields
            for name in dir(data):
                if name.startswith("_"):
                    continue
                attr = getattr(data, name)
                if hasattr(attr, "get_counts"):
                    bitarray = attr
                    break
        if bitarray is None:
            raise RuntimeError(f"No BitArray for {meta['name']}: fields={dir(data)}")
        cdict = bitarray.get_counts()
        norm = normalize_qiskit_counts(cdict, meta["n_qubits"], reverse=True)
        hw_counts[meta["name"]] = norm
        hw_probs[meta["name"]] = counts_dict_to_probs(norm, meta["n_qubits"])

    # Random bits from Hadamard
    rng_counts = hw_counts["hadamard_rng"]
    bits = []
    # expand counts into sequence (order not physical; fine for seeding pool)
    for bit, cnt in sorted(rng_counts.items()):
        bits.extend([bit[-1]] * cnt)
    rng = np.random.default_rng(0)
    rng.shuffle(bits)
    bits = bits[:2000]
    (OUT / "random_bits.txt").write_text("".join(bits) + "\n")

    # Metrics
    metrics = {
        "backend": backend.name,
        "job_id": job.job_id(),
        "wall_seconds": wall,
        "qpu_seconds": qpu_seconds,
        "usage_raw": usage_raw if not isinstance(usage_raw, dict) else {k: usage_raw[k] for k in list(usage_raw)[:20]},
        "shots": {m["name"]: m["shots"] for m in jobs_meta},
        "circuits": {},
        "chsh": {},
        "mapping_notes": {
            "quantacap_Circuit": "Real statevector simulator with H/CNOT/RY — can express Bell, GHZ-3, RY sweep, CHSH faithfully.",
            "YBit_CHSH": "Classical quantum-inspired modulator on top of Bell+CHSH: ZBit phase nudge, GGraph angle shifts, blend toward product distribution. Not a general circuit simulator.",
            "ZBit_GGraph": "Cannot express multi-qubit circuits by themselves.",
        },
    }

    # Bell
    metrics["circuits"]["bell"] = {
        "user_sim": user_bell,
        "ideal": ideal["bell"],
        "hardware": hw_probs["bell"],
        "noisy_aer": noisy_probs.get("bell"),
        "tvd_user_vs_hw": tvd(user_bell, hw_probs["bell"]),
        "tvd_ideal_vs_hw": tvd(ideal["bell"], hw_probs["bell"]),
        "tvd_user_vs_ideal": tvd(user_bell, ideal["bell"]),
        "tvd_noisy_vs_hw": tvd(noisy_probs["bell"], hw_probs["bell"]) if "bell" in noisy_probs else None,
    }
    # GHZ
    metrics["circuits"]["ghz3"] = {
        "user_sim": user_ghz,
        "ideal": ideal["ghz3"],
        "hardware": hw_probs["ghz3"],
        "noisy_aer": noisy_probs.get("ghz3"),
        "tvd_user_vs_hw": tvd(user_ghz, hw_probs["ghz3"]),
        "tvd_ideal_vs_hw": tvd(ideal["ghz3"], hw_probs["ghz3"]),
        "tvd_user_vs_ideal": tvd(user_ghz, ideal["ghz3"]),
        "tvd_noisy_vs_hw": tvd(noisy_probs["ghz3"], hw_probs["ghz3"]) if "ghz3" in noisy_probs else None,
    }
    # RY sweep
    ry_block = {}
    for i, th in enumerate(ry_angles):
        name = f"ry_{i}"
        ry_block[name] = {
            "theta": th,
            "user_sim": user_ry[name],
            "ideal": ideal[name],
            "hardware": hw_probs[name],
            "noisy_aer": noisy_probs.get(name),
            "tvd_user_vs_hw": tvd(user_ry[name], hw_probs[name]),
            "tvd_ideal_vs_hw": tvd(ideal[name], hw_probs[name]),
            "tvd_user_vs_ideal": tvd(user_ry[name], ideal[name]),
            "tvd_noisy_vs_hw": tvd(noisy_probs[name], hw_probs[name]) if name in noisy_probs else None,
        }
    metrics["circuits"]["ry_sweep"] = ry_block

    # CHSH S from hardware / ideal / user
    def chsh_S_from_probs(prob_map_by_label: dict) -> tuple[float, dict]:
        terms = {}
        for label in CHSH_PAIRS:
            terms[label] = correlation_from_probs(prob_map_by_label[label])
        S = terms["AB"] + terms["AB'"] + terms["A'B"] - terms["A'B'"]
        return float(S), terms

    hw_chsh_probs = {lab: hw_probs[f"chsh_{lab}"] for lab in CHSH_PAIRS}
    ideal_chsh_probs = {lab: ideal[f"chsh_{lab}"] for lab in CHSH_PAIRS}
    S_hw, terms_hw = chsh_S_from_probs(hw_chsh_probs)
    S_ideal, terms_ideal = chsh_S_from_probs(ideal_chsh_probs)

    # user plain CHSH probs from counts
    user_plain_probs = {
        lab: counts_dict_to_probs(plain_chsh["counts"][lab], 2) for lab in CHSH_PAIRS
    }
    user_ybit_probs = {
        lab: counts_dict_to_probs(ybit_chsh["counts"][lab], 2) for lab in CHSH_PAIRS
    }
    S_user_plain = float(plain_chsh["S"])
    S_user_ybit = float(ybit_chsh["S"])

    chsh_tvd = {}
    for lab in CHSH_PAIRS:
        chsh_tvd[lab] = {
            "tvd_user_plain_vs_hw": tvd(user_plain_probs[lab], hw_chsh_probs[lab]),
            "tvd_user_ybit_vs_hw": tvd(user_ybit_probs[lab], hw_chsh_probs[lab]),
            "tvd_ideal_vs_hw": tvd(ideal_chsh_probs[lab], hw_chsh_probs[lab]),
            "tvd_noisy_vs_hw": tvd(noisy_probs[f"chsh_{lab}"], hw_chsh_probs[lab])
            if f"chsh_{lab}" in noisy_probs
            else None,
        }

    metrics["chsh"] = {
        "S_hardware": S_hw,
        "S_ideal": S_ideal,
        "S_user_plain_quantacap": S_user_plain,
        "S_user_ybit": S_user_ybit,
        "terms_hardware": terms_hw,
        "terms_ideal": terms_ideal,
        "terms_user_plain": plain_chsh["terms"],
        "terms_user_ybit": ybit_chsh["terms"],
        "per_setting_tvd": chsh_tvd,
        "classical_bound": 2.0,
        "quantum_tsirelson": 2 * math.sqrt(2),
        "ybit_mod": ybit_chsh.get("mod"),
    }

    # Hadamard balance
    hp = hw_probs["hadamard_rng"]
    metrics["circuits"]["hadamard_rng"] = {
        "hardware": hp,
        "ideal": ideal["hadamard_rng"],
        "n_bits_saved": len(bits),
        "ones_fraction": bits.count("1") / max(len(bits), 1),
    }

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (OUT / "hw_counts.json").write_text(json.dumps(hw_counts, indent=2))
    print("Wrote metrics; QPU seconds:", qpu_seconds)
    print("CHSH S hw/ideal/user/ybit:", S_hw, S_ideal, S_user_plain, S_user_ybit)
    return metrics


if __name__ == "__main__":
    main()
