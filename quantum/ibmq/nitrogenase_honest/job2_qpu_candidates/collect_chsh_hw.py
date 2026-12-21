#!/usr/bin/env python3
"""
JOB2 collect — FBSC braid n=2 CHSH + tomography + readout cal on ibm_fez.
Prereg: PREREG.md. Cap 30 s QPU; remaining must stay >= 90 s.
Horodecki-optimal axes (SVD constr); UnitaryGate U† for n·σ measure.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, sys, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
AUDIT = ROOT / "audit"
DATA.mkdir(exist_ok=True)
AUDIT.mkdir(exist_ok=True)

sys.path.insert(0, "/workspace/chatbot/docs/artifacts/quantum_likeness")
from likeness_probes import (  # noqa: E402
    OWNER_SEED, fbsc_braid_state, chimax, partial_trace, PAULIS,
)

CAP_S = 30
FLOOR_S = 90
BACKEND = "ibm_fez"
TSIRELSON = 2 * math.sqrt(2)
SHOTS_CHSH = 8192
SHOTS_TOMO = 2048
SHOTS_CAL = 2048

X, Y, Z = PAULIS["X"], PAULIS["Y"], PAULIS["Z"]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def usage(svc):
    u = svc.usage()
    return int(u["usage_remaining_seconds"]), int(u["usage_consumed_seconds"]), u


def to_qiskit_amps(psi: np.ndarray, n: int = 2) -> np.ndarray:
    """Likeness reshape((2,)*n) has axis0=q0 as slow index (flat=2*q0+q1 for n=2).
    Qiskit wants LSB=q0 (flat=q0+2*q1)."""
    t = psi.reshape((2,) * n)
    # move likeness qubit k -> qiskit qubit k by reversing axis order for little-endian pack
    # likeness axes (q0,...,q_{n-1}) with q_{n-1} fastest
    # qiskit needs q0 fastest: transpose to (q_{n-1},...,q0) then reshape — NO
    # flat likeness: index bits MSB=q0. flat qiskit: LSB=q0.
    # So reverse bit order of index:
    out = np.zeros_like(psi)
    for idx, amp in enumerate(psi):
        # extract likeness bits MSB-first q0..qn-1 from index with q_{n-1} as LSB of idx
        bits = [(idx >> (n - 1 - k)) & 1 for k in range(n)]  # bits[k]=likeness qk if idx=2*q0+q1
        # wait: idx = 2*q0+q1 => q1 = idx&1, q0 = idx>>1. bits MSB q0.
        # qiskit idx' = q0 + 2*q1
        q = [(idx >> (n - 1 - k)) & 1 for k in range(n)]
        # Actually for n=2: idx=2*q0+q1, so q0=(idx>>1)&1, q1=idx&1
        qs = []
        for k in range(n):
            qs.append((idx >> (n - 1 - k)) & 1)
        # qs[0]=q0 from MSB interpretation — for n=2 reshape, idx bit1=q0, bit0=q1 → qs=[q0,q1] if we take MSB first
        qisk_idx = 0
        for k, bit in enumerate(qs):  # want q0 as LSB
            qisk_idx |= (bit & 1) << k
        out[qisk_idx] = amp
    return out


def horodecki_axes(rho):
    T = np.array([[np.real(np.trace(rho @ np.kron(si, sj))) for sj in (X, Y, Z)] for si in (X, Y, Z)])
    U, Svals, Vt = np.linalg.svd(T)
    t1, t2 = float(Svals[0]), float(Svals[1])
    chsh = 2 * math.sqrt(t1 * t1 + t2 * t2)
    u1, u2 = U[:, 0], U[:, 1]
    v1, v2 = Vt.T[:, 0], Vt.T[:, 1]
    a1, a2 = u1.copy(), u2.copy()
    b1 = t1 * v1 + t2 * v2
    b1 = b1 / np.linalg.norm(b1)
    b2 = t1 * v1 - t2 * v2
    b2 = b2 / np.linalg.norm(b2)
    return chsh, a1, a2, b1, b2


def Ud_from_n(nvec):
    """U = Rz(φ) Ry(θ) sends |0>→|n+>; return U† so measure-Z implements n·σ."""
    from qiskit.circuit.library import RYGate, RZGate
    from qiskit.quantum_info import Operator
    nvec = np.asarray(nvec, float)
    nvec = nvec / (np.linalg.norm(nvec) + 1e-15)
    theta = math.acos(float(np.clip(nvec[2], -1, 1)))
    phi = math.atan2(float(nvec[1]), float(nvec[0]))
    U = Operator(RZGate(phi)).data @ Operator(RYGate(theta)).data
    return U.conj().T


def make_prep(psi_q):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation
    qc = QuantumCircuit(2, name="fbsc_n2")
    qc.append(StatePreparation(psi_q), [0, 1])
    return qc


def attach_bloch_measure(prep, n0, n1, name):
    from qiskit import ClassicalRegister
    from qiskit.circuit.library import UnitaryGate
    qc = prep.copy()
    qc.name = name
    qc.add_register(ClassicalRegister(2, "c"))
    qc.append(UnitaryGate(Ud_from_n(n0), label="Ua"), [0])
    qc.append(UnitaryGate(Ud_from_n(n1), label="Ub"), [1])
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc


def attach_pauli_measure(prep, b0, b1, name):
    from qiskit import ClassicalRegister
    qc = prep.copy()
    qc.name = name
    qc.add_register(ClassicalRegister(2, "c"))

    def one(q, b):
        if b == "Z":
            return
        if b == "X":
            qc.h(q)
            return
        if b == "Y":
            qc.sdg(q)
            qc.h(q)
            return
        raise ValueError(b)

    one(0, b0)
    one(1, b1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc


def build_pubs(psi_q, a1, a2, b1, b2, shots_chsh, shots_tomo, shots_cal):
    from qiskit import QuantumCircuit, ClassicalRegister
    prep = make_prep(psi_q)
    pubs = []
    for name, a, b, sign in [
        ("CHSH_A1B1", a1, b1, +1),
        ("CHSH_A1B2", a1, b2, +1),
        ("CHSH_A2B1", a2, b1, +1),
        ("CHSH_A2B2", a2, b2, -1),
    ]:
        pubs.append({
            "tag": name, "sign": sign, "kind": "chsh", "shots": shots_chsh,
            "qc": attach_bloch_measure(prep, a, b, name),
        })
    for b0 in "XYZ":
        for b1 in "XYZ":
            name = f"TOMO_{b0}{b1}"
            pubs.append({
                "tag": name, "sign": 0, "kind": "tomo", "shots": shots_tomo,
                "qc": attach_pauli_measure(prep, b0, b1, name), "basis": (b0, b1),
            })
    for bits in ("00", "01", "10", "11"):
        # bits = q1q0 expected measured bitstring
        qc = QuantumCircuit(2, name=f"CAL_{bits}")
        qc.add_register(ClassicalRegister(2, "c"))
        if bits[1] == "1":
            qc.x(0)
        if bits[0] == "1":
            qc.x(1)
        qc.measure(0, 0)
        qc.measure(1, 1)
        pubs.append({
            "tag": f"CAL_{bits}", "sign": 0, "kind": "cal", "shots": shots_cal,
            "qc": qc, "ideal": bits,
        })
    return pubs


def estimate_seconds(items, ref_circuits=20, ref_shots=1024, ref_seconds=8.0):
    total = sum(n * s for n, s in items)
    return total / (ref_circuits * ref_shots) * ref_seconds


def pick_qubit_pair(backend):
    props = backend.properties()
    edges = {tuple(sorted(e)) for e in backend.coupling_map.get_edges()}
    best = None
    for a, b in edges:
        err = 1.0
        for gate in ("ecr", "cx"):
            try:
                err = props.gate_error(gate, [a, b])
                break
            except Exception:
                try:
                    err = props.gate_error(gate, [b, a])
                    break
                except Exception:
                    pass
        score = err - (0.01 if 45 in (a, b) else 0.0)
        if best is None or score < best[0]:
            best = (score, a, b, err)
    return best[1], best[2], best[3]


def correlator_ZZ(counts, shots):
    E = 0.0
    for bitstr, c in counts.items():
        b = str(bitstr).replace(" ", "")[-2:].zfill(2)
        z0 = 1 if b[-1] == "0" else -1
        z1 = 1 if b[-2] == "0" else -1
        E += c * z0 * z1
    return E / shots


def run_local_aer(pubs):
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    sim = AerSimulator()
    out = {}
    for p in pubs:
        if p["kind"] != "chsh":
            continue
        tqc = transpile(p["qc"], sim, optimization_level=0)
        counts = sim.run(tqc, shots=p["shots"], seed_simulator=20261105).result().get_counts()
        out[p["tag"]] = counts
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    shots_chsh = max(256, int(SHOTS_CHSH * args.scale))
    shots_tomo = max(256, int(SHOTS_TOMO * args.scale))
    shots_cal = max(256, int(SHOTS_CAL * args.scale))

    psi = fbsc_braid_state(OWNER_SEED, 2)
    ch_exact, _ = chimax(psi, 2)
    rho = partial_trace(psi, 2, [0, 1])
    ch_h, a1, a2, b1, b2 = horodecki_axes(rho)
    assert abs(ch_h - ch_exact) < 1e-9
    assert 2.824 <= ch_exact <= 2.826, ch_exact

    psi_q = to_qiskit_amps(psi, 2)
    psi_q = psi_q / np.linalg.norm(psi_q)

    meta = {
        "prereg": "PREREG.md",
        "seed": list(OWNER_SEED),
        "n": 2,
        "CHSH_Horodecki_exact": float(ch_exact),
        "Tsirelson": TSIRELSON,
        "honesty": (
            "Ideal S≈2.825 < Tsirelson 2.828; a hardware violation is standard Bell physics, "
            "not new physics and not chemistry."
        ),
        "axes": {"a1": a1.tolist(), "a2": a2.tolist(), "b1": b1.tolist(), "b2": b2.tolist()},
        "shots": {"chsh": shots_chsh, "tomo": shots_tomo, "cal": shots_cal},
        "created_et": datetime.now(ET).isoformat(),
    }
    pubs = build_pubs(psi_q, a1, a2, b1, b2, shots_chsh, shots_tomo, shots_cal)
    meta["n_pubs"] = len(pubs)
    meta["pub_tags"] = [p["tag"] for p in pubs]

    aer_counts = run_local_aer(pubs)
    S_aer = 0.0
    aer_terms = {}
    for p in pubs:
        if p["kind"] != "chsh":
            continue
        E = correlator_ZZ(aer_counts[p["tag"]], p["shots"])
        aer_terms[p["tag"]] = E
        S_aer += p["sign"] * E
    meta["Aer_ideal_S"] = float(S_aer)
    meta["Aer_terms"] = aer_terms
    print(f"[local] exact={ch_exact:.6f} Aer_S={S_aer:.6f}", flush=True)
    if abs(S_aer - ch_exact) > 0.08:
        raise SystemExit(f"LOCAL GATE FAIL: Aer S={S_aer} vs exact {ch_exact}")

    collect_sha = sha256_file(Path(__file__))
    analyze_path = ROOT / "analyze_chsh_hw.py"
    freeze = {
        "collect_chsh_hw.sha256": collect_sha,
        "analyze_chsh_hw.sha256": sha256_file(analyze_path) if analyze_path.exists() else None,
        "locked_et": datetime.now(ET).isoformat(),
    }
    (AUDIT / "job2_chsh_scripts.sha256.json").write_text(json.dumps(freeze, indent=2))
    (DATA / "local_gate.json").write_text(json.dumps(meta, indent=2))

    est = estimate_seconds([(4, shots_chsh), (9, shots_tomo), (4, shots_cal)])
    meta["est_qpu_seconds"] = est
    print(f"[est] ~{est:.1f}s for {len(pubs)} pubs (cap {CAP_S})", flush=True)

    if args.local_only or not args.execute:
        (DATA / "submit_plan.json").write_text(json.dumps(meta, indent=2))
        print("[dry-run] pass --execute to submit", flush=True)
        return

    if est > CAP_S:
        raise SystemExit(f"EST {est:.1f} > CAP {CAP_S}; reduce --scale")

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise SystemExit("IBM_QUANTUM_TOKEN missing")

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    rem, cons, _ = usage(svc)
    meta["usage_before"] = {"remaining": rem, "consumed": cons}
    print(f"[usage] remaining={rem}s consumed={cons}s", flush=True)
    if rem - est < FLOOR_S:
        raise SystemExit(f"FLOOR: remaining {rem} - est {est:.1f} < {FLOOR_S}")

    backend = svc.backend(BACKEND)
    q0, q1, e2q = pick_qubit_pair(backend)
    meta["qubits"] = [q0, q1]
    meta["ecr_err"] = float(e2q)
    print(f"[map] qubits ({q0},{q1}) 2q_err={e2q}", flush=True)

    pm = generate_preset_pass_manager(
        optimization_level=1, backend=backend, initial_layout=[q0, q1]
    )
    isa = []
    pub_meta = []
    for p in pubs:
        isa.append((pm.run(p["qc"]), p["shots"]))
        pub_meta.append({k: v for k, v in p.items() if k != "qc"})

    sampler = Sampler(mode=backend)
    sampler.options.twirling.enable_measure = True
    sampler.options.twirling.num_randomizations = 16

    try:
        job = sampler.run([(c, sh) for c, sh in isa])
    except Exception as e1:
        print("[warn] per-pub shots failed:", e1, flush=True)
        sampler.options.default_shots = shots_chsh
        job = sampler.run([c for c, _ in isa])

    jid = job.job_id()
    meta["job_id"] = jid
    meta["submitted_et"] = datetime.now(ET).isoformat()
    (DATA / "job_submit_meta.json").write_text(
        json.dumps({**meta, "pub_meta": pub_meta}, indent=2)
    )
    print(f"[submit] job={jid}", flush=True)

    result = job.result()
    counts_list = []
    for i, pmeta in enumerate(pub_meta):
        data = result[i].data
        if hasattr(data, "c"):
            bit = data.c
        else:
            vals = list(data.values()) if hasattr(data, "values") else [data]
            bit = vals[0]
        counts = bit.get_counts()
        counts = {str(k): int(v) for k, v in counts.items()}
        entry = {
            "tag": pmeta["tag"], "kind": pmeta["kind"], "shots": pmeta["shots"],
            "sign": pmeta.get("sign", 0), "counts": counts,
        }
        if "basis" in pmeta:
            entry["basis"] = list(pmeta["basis"])
        if "ideal" in pmeta:
            entry["ideal"] = pmeta["ideal"]
        counts_list.append(entry)

    rem2, cons2, _ = usage(svc)
    used = cons2 - cons
    # prefer metrics charge if available
    try:
        m = job.metrics()
        used_m = m.get("usage", {}).get("qpu_charge_time_seconds")
        if used_m is not None:
            used = int(used_m)
    except Exception:
        pass
    meta["usage_after"] = {"remaining": rem2, "consumed": cons2, "qpu_seconds_used": used}
    meta["completed_et"] = datetime.now(ET).isoformat()
    (DATA / "counts_chsh_hw.json").write_text(json.dumps(counts_list, indent=2))
    (DATA / "job_meta.json").write_text(json.dumps(meta, indent=2))
    try:
        (DATA / "job_metrics.json").write_text(json.dumps(job.metrics(), indent=2, default=str))
    except Exception:
        pass
    print(json.dumps({
        "job_id": jid, "used_s": used, "remaining": rem2,
        "Aer_S": S_aer, "exact": ch_exact, "qubits": [q0, q1],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
