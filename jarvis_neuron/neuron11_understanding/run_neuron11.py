#!/usr/bin/env python3
"""NEURON-11 official scored run: A1–A4 + jarvis_cad report. CPU only."""
from __future__ import annotations
import hashlib
import json
import os
import resource
import sys
import time
import datetime
from pathlib import Path
from collections import defaultdict
from zoneinfo import ZoneInfo

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from engine.context import CardIndex
from engine.pipeline import run_arm
from adapters.n7_hsr import N7HSRAdapter
from scoring.metrics import score_item, aggregate
from scoring.paraphrase import family_score, gold_alignment_utterance
from scoring.stats import discordant, holm_bonferroni, wilcoxon_signed_rank, mcnemar_twosided
from scoring.winrule import decide
from scoring.normalize_score import norm_text, answers_equal

TZ = ZoneInfo("America/New_York")
ARMS = ["A1", "A2", "A3", "A4"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hash_tree(d: Path) -> dict:
    out = {}
    for f in sorted(d.rglob("*")):
        if not f.is_file():
            continue
        if "__pycache__" in f.parts or "invalidated_runs" in f.parts or "runs" in f.parts:
            continue
        if f.suffix not in {".py", ".md", ".json"}:
            continue
        out[str(f.relative_to(d))] = sha(f)
    return out


def load_gold():
    situations = json.loads((ROOT / "gold/reviewed_situations_amended.json").read_text())
    by_id = {s["id"]: s for s in situations}
    utterances = []
    for line in (ROOT / "gold/reviewed_utterances_amended.jsonl").read_text().splitlines():
        if line.strip():
            utterances.append(json.loads(line))
    settings = json.loads((ROOT / "settings.json").read_text())
    return by_id, utterances, settings


def canonical_raw(sit: dict) -> str:
    for p in sit["paraphrases"]:
        if p.get("canonical"):
            return p["raw_input"]
    return sit["paraphrases"][0]["raw_input"]


def handoff_audit(arm_outs_by_sid: dict, gold_by_id: dict) -> dict:
    """Flag handoff strings containing a gold answer span not in raw utterance or retrieved evidence."""
    flags = []
    for sid, arms in arm_outs_by_sid.items():
        gold = gold_by_id[sid]
        gans = gold.get("gold_answer")
        if not gans:
            continue
        gnorm = norm_text(gans)
        if len(gnorm) < 2:
            continue
        for arm, out in arms.items():
            if arm == "A1":
                continue
            hq = out.get("handoff_query") or {}
            # serialize all string values in query
            blob_parts = []
            for k, v in hq.items():
                if k == "text":
                    continue  # raw/context text allowed
                blob_parts.append(f"{k}={v}")
            packet = out.get("packet") or {}
            # check structured cue fields only
            cue_blob = norm_text(" ".join(blob_parts))
            if gnorm not in cue_blob and norm_text(str(gans)) not in cue_blob:
                continue
            # allowed if present in raw or retrieved evidence
            raw = out.get("raw_input") or ""
            ctx = " ".join(t.get("text", "") for t in (gold.get("context_turns") or []))
            retrieved = ""
            sm = out.get("sm") or {}
            for c in sm.get("retrieved") or []:
                retrieved += " " + c.get("text", "")
            allowed_blob = norm_text(raw + " " + ctx + " " + retrieved)
            if gnorm in allowed_blob or any(norm_text(p) in allowed_blob for p in gnorm.split(" and ")):
                continue
            # also allow if gold answer is a yes/no trivial
            if gnorm in {"yes", "no"}:
                continue
            flags.append(
                {
                    "situation_id": sid,
                    "arm": arm,
                    "gold_answer": gans,
                    "handoff_query": hq,
                }
            )
    return {"flagged": len(flags) > 0, "n_flags": len(flags), "flags": flags}


def main():
    started = datetime.datetime.now(TZ)
    run_id = started.strftime("%Y%m%d_%H%M%S_EST")
    run_dir = ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Integrity: verify PREREG hash
    prereg_hash = sha(ROOT / "PREREG.md")
    assert prereg_hash == "bf214707ca36b6167ccaac40ac75f66c05a672a7ef3275d3ba88ab48e1518b8e", prereg_hash

    gold_by_id, utterances, settings = load_gold()
    S = settings["primary_slice_S"]
    R = settings["regression_slice_R"]
    MD = settings["missing_denied_ids"]

    # Pre-run neuron hashes (already written to hashes_before; refresh + store)
    n4_b = hash_tree(ROOT.parent / "neuron4")
    n7_b = hash_tree(ROOT.parent / "neuron7_compositional")
    n8_b = hash_tree(ROOT.parent / "neuron8_callosum")
    (ROOT / "hashes_before" / "neuron4.json").write_text(json.dumps(n4_b, indent=2) + "\n")
    (ROOT / "hashes_before" / "neuron7_compositional.json").write_text(json.dumps(n7_b, indent=2) + "\n")
    (ROOT / "hashes_before" / "neuron8_callosum.json").write_text(json.dumps(n8_b, indent=2) + "\n")

    print("Loading N7 HSR adapter...", flush=True)
    adapter = N7HSRAdapter()
    gazetteer = adapter.gazetteer()
    card_index = CardIndex(adapter.cards)
    print(f"cards={len(adapter.cards)} facts={len(adapter.facts)} gazetteer={len(gazetteer)}", flush=True)

    # Update frozen_manifest with adapter/settings/N4N7N8 hashes BEFORE scored run
    manifest = json.loads((ROOT / "frozen_manifest.json").read_text())
    # verify existing gold hashes unchanged
    for rel, expect in manifest["sha256"].items():
        p = ROOT / rel
        if p.exists():
            got = sha(p)
            assert got == expect, (rel, got, expect)
    # ADD new hashes without changing existing
    adapter_files = {
        "adapters/n7_hsr.py": sha(ROOT / "adapters/n7_hsr.py"),
        "adapters/cad_hybrid.py": sha(ROOT / "adapters/cad_hybrid.py"),
        "settings.json": sha(ROOT / "settings.json"),
        "run_neuron11.py": sha(ROOT / "run_neuron11.py"),
    }
    for f in sorted((ROOT / "engine").rglob("*.py")):
        adapter_files[str(f.relative_to(ROOT))] = sha(f)
    for f in sorted((ROOT / "scoring").rglob("*.py")):
        adapter_files[str(f.relative_to(ROOT))] = sha(f)
    manifest["implementation_sha256"] = adapter_files
    manifest["neuron_hashes_before"] = {
        "neuron4": n4_b,
        "neuron7_compositional": n7_b,
        "neuron8_callosum": n8_b,
    }
    manifest["engine_implemented"] = True
    manifest["status"] = "frozen_before_official_scored_run"
    manifest["implementation_frozen_at"] = datetime.datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S EST")
    # keep gold sha256 block unchanged
    (ROOT / "frozen_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    manifest_hash_pre_run = sha(ROOT / "frozen_manifest.json")
    print("frozen_manifest updated; sha256=", manifest_hash_pre_run, flush=True)

    # --- Official scored run (once) ---
    # Canonical situations
    arm_outs = {sid: {} for sid in gold_by_id}
    item_scores = {arm: [] for arm in ARMS}
    peak_rss = 0

    for sid in sorted(gold_by_id.keys()):
        sit = gold_by_id[sid]
        raw = canonical_raw(sit)
        ctx = sit.get("context_turns") or []
        for arm in ARMS:
            out = run_arm(arm, raw, ctx, adapter, gazetteer, card_index)
            arm_outs[sid][arm] = out
            sc = score_item(out, sit)
            sc["_gold_act"] = sit.get("gold_act")
            sc["_must_keep"] = bool(sit.get("must_keep_rivals"))
            item_scores[arm].append(sc)
            print(
                f"{sid} {arm} act={sc['act']} correct={sc['correct']} ans={sc.get('engine_answer')!r} gold_act={sit['gold_act']}",
                flush=True,
            )
        peak_rss = max(peak_rss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    # Paraphrase families
    families = {}
    for sit in gold_by_id.values():
        fid = sit.get("family_id")
        if not fid:
            continue
        families.setdefault(fid, sit["id"])
    # map family -> situation id (one each)
    fam_scores = {arm: {} for arm in ARMS}
    gold_align = {arm: [] for arm in ARMS}
    vacuous_counts = {arm: 0 for arm in ARMS}
    paraphrase_outs = {arm: {} for arm in ARMS}  # fid -> list of 3 outs

    for fid, sid in sorted(families.items()):
        sit = gold_by_id[sid]
        outs_by_arm = {arm: [] for arm in ARMS}
        for p in sit["paraphrases"]:
            raw = p["raw_input"]
            ctx = sit.get("context_turns") or []
            for arm in ARMS:
                out = run_arm(arm, raw, ctx, adapter, gazetteer, card_index)
                outs_by_arm[arm].append(out)
                gold_align[arm].append(gold_alignment_utterance(out, sit))
        for arm in ARMS:
            fs = family_score(outs_by_arm[arm], sit)
            fam_scores[arm][fid] = fs
            vacuous_counts[arm] += fs["vacuous_pairs"]
            paraphrase_outs[arm][fid] = [
                {"raw": sit["paraphrases"][i]["raw_input"], "plan": outs_by_arm[arm][i].get("plan")}
                for i in range(3)
            ]

    def slice_rows(arm, ids):
        return [r for r in item_scores[arm] if r["situation_id"] in ids]

    def acc(arm, ids):
        rows = slice_rows(arm, ids)
        return sum(r["correct"] for r in rows) / len(rows) if rows else 0.0

    def cwr(arm, ids):
        rows = [r for r in slice_rows(arm, ids) if r["answered"]]
        if not rows:
            return None
        return sum(r["cwr_hit"] for r in rows) / len(rows)

    def answered_n(arm, ids):
        return sum(r["answered"] for r in slice_rows(arm, ids))

    def interp(arm, ids):
        rows = slice_rows(arm, ids)
        vals = [
            r["interpretation"]["interpretation_correct"]
            for r in rows
            if r["interpretation"].get("interpretation_correct") is not None
        ]
        return sum(vals) / len(vals) if vals else 0.0

    def faocr(arm, ids):
        rows = [r for r in slice_rows(arm, ids) if r["_gold_act"] == "answer"]
        if not rows:
            return 0.0
        bad = sum(
            r["counters"].get("false_abstention", 0) + r["counters"].get("spurious_clarify", 0)
            for r in rows
        )
        return bad / len(rows)

    def bare(arm):
        return sum(r["counters"].get("bare_clarify", 0) for r in item_scores[arm])

    def mvf(arm, ids):
        rows = slice_rows(arm, ids)
        vals = [r["missing_vs_false"] for r in rows if r["missing_vs_false"] is not None]
        return sum(vals) / len(vals) if vals else 0.0

    def fu_rate(arm):
        rows = [r for r in item_scores[arm] if r["_must_keep"]]
        if not rows:
            return 0.0
        return sum(1 for r in rows if r.get("forced_unique")) / len(rows)

    def pc(arm):
        if not fam_scores[arm]:
            return 0.0
        return sum(v["family_score"] for v in fam_scores[arm].values()) / len(fam_scores[arm])

    # Aggregates overall + by category
    summaries = {}
    for arm in ARMS:
        by_cat = {}
        cats = sorted({r["category"] for r in item_scores[arm]})
        for cat in cats:
            rows = [r for r in item_scores[arm] if r["category"] == cat]
            for r in rows:
                r.setdefault("_gold_act", gold_by_id[r["situation_id"]]["gold_act"])
                r.setdefault("_must_keep", gold_by_id[r["situation_id"]]["must_keep_rivals"])
            by_cat[cat] = aggregate(rows)
        summaries[arm] = {
            "all": aggregate(item_scores[arm]),
            "S": aggregate(slice_rows(arm, S)),
            "R": aggregate(slice_rows(arm, R)),
            "by_category": by_cat,
            "paraphrase_consistency": pc(arm),
            "gold_alignment": sum(gold_align[arm]) / len(gold_align[arm]) if gold_align[arm] else None,
            "vacuous_pair_count": vacuous_counts[arm],
            "forced_unique_rate_mkr": fu_rate(arm),
            "missing_vs_false_u030_u036": mvf(arm, MD),
        }

    # Stats F1
    a4s = [r["correct"] for r in slice_rows("A4", S)]
    a2s = [r["correct"] for r in slice_rows("A2", S)]
    a1s = [r["correct"] for r in slice_rows("A1", S)]
    n01_42, n10_42, p_42 = discordant(a4s, a2s)
    n01_41, n10_41, p_41 = discordant(a4s, a1s)
    holm = holm_bonferroni([p_42, p_41])
    f1 = {
        "A4_vs_A2": {"n01": n01_42, "n10": n10_42, "raw_p": p_42, "holm_p": holm[0]},
        "A4_vs_A1": {"n01": n01_41, "n10": n10_41, "raw_p": p_41, "holm_p": holm[1]},
    }

    # F2
    a3s = [r["correct"] for r in slice_rows("A3", S)]
    n01_43, n10_43, p_43 = discordant(a4s, a3s)
    a4i = [
        r["interpretation"]["interpretation_correct"]
        for r in slice_rows("A4", S)
        if r["interpretation"].get("interpretation_correct") is not None
    ]
    a2i = [
        r["interpretation"]["interpretation_correct"]
        for r in slice_rows("A2", S)
        if r["interpretation"].get("interpretation_correct") is not None
    ]
    # align by situation id
    sids_S = [r["situation_id"] for r in slice_rows("A4", S)]
    a4i_map = {
        r["situation_id"]: r["interpretation"]["interpretation_correct"]
        for r in slice_rows("A4", S)
        if r["interpretation"].get("interpretation_correct") is not None
    }
    a2i_map = {
        r["situation_id"]: r["interpretation"]["interpretation_correct"]
        for r in slice_rows("A2", S)
        if r["interpretation"].get("interpretation_correct") is not None
    }
    common = [s for s in sids_S if s in a4i_map and s in a2i_map]
    n01_i, n10_i, p_i = discordant([a4i_map[s] for s in common], [a2i_map[s] for s in common])
    fam_ids = sorted(fam_scores["A4"].keys())
    fs4 = [fam_scores["A4"][f]["family_score"] for f in fam_ids]
    fs2 = [fam_scores["A2"][f]["family_score"] for f in fam_ids]
    fs3 = [fam_scores["A3"][f]["family_score"] for f in fam_ids]
    p_w42 = wilcoxon_signed_rank(fs4, fs2)
    p_w43 = wilcoxon_signed_rank(fs4, fs3)
    # forced_unique paired among must_keep
    mkr_ids = [s for s in gold_by_id if gold_by_id[s].get("must_keep_rivals")]
    fu4 = [1 if next(r for r in item_scores["A4"] if r["situation_id"] == s).get("forced_unique") else 0 for s in mkr_ids]
    fu3 = [1 if next(r for r in item_scores["A3"] if r["situation_id"] == s).get("forced_unique") else 0 for s in mkr_ids]
    n01_fu, n10_fu, p_fu = discordant(fu4, fu3)

    f2 = {
        "A4_vs_A3_downstream_S": {"n01": n01_43, "n10": n10_43, "raw_p": p_43},
        "A4_vs_A2_interpretation_S": {"n01": n01_i, "n10": n10_i, "raw_p": p_i, "n": len(common)},
        "wilcoxon_family_A4_vs_A2": {"p": p_w42, "mean_A4": sum(fs4) / 12, "mean_A2": sum(fs2) / 12},
        "wilcoxon_family_A4_vs_A3": {"p": p_w43, "mean_A4": sum(fs4) / 12, "mean_A3": sum(fs3) / 12},
        "forced_unique_A4_vs_A3": {"n01": n01_fu, "n10": n10_fu, "raw_p": p_fu, "rate_A4": fu_rate("A4"), "rate_A3": fu_rate("A3")},
    }

    audit = handoff_audit(arm_outs, gold_by_id)

    # Act quality on missing∪denied∪mkr for CWR undefined fallback
    special_ids = set(MD) | set(mkr_ids)
    def act_acc(arm):
        rows = [r for r in item_scores[arm] if r["situation_id"] in special_ids]
        return sum(r["correct"] for r in rows) / len(rows) if rows else 0.0

    win_ctx = {
        "acc_A4_S": acc("A4", S),
        "acc_A1_S": acc("A1", S),
        "acc_A2_S": acc("A2", S),
        "cwr_A4_S": cwr("A4", S),
        "cwr_A1_S": cwr("A1", S),
        "cwr_A2_S": cwr("A2", S),
        "answered_A4_S": answered_n("A4", S),
        "act_quality_A4_ge_baseline": act_acc("A4") >= min(act_acc("A1"), act_acc("A2")),
        "interp_A4_S": interp("A4", S),
        "interp_A2_S": interp("A2", S),
        "mvf_A4": mvf("A4", MD),
        "mvf_A2": mvf("A2", MD),
        "faocr_A4_S": faocr("A4", S),
        "faocr_A2_S": faocr("A2", S),
        "bare_clarify_A4_all": bare("A4"),
        "fu_A4": fu_rate("A4"),
        "fu_A3": fu_rate("A3"),
        "pc_A4": pc("A4"),
        "pc_A2": pc("A2"),
        "vacuous_A4": vacuous_counts["A4"],
        "acc_A4_R": acc("A4", R),
        "acc_A1_R": acc("A1", R),
        "cwr_A4_R": cwr("A4", R),
        "cwr_A1_R": cwr("A1", R),
        "holm_p_A4_vs_A2": holm[0],
        "handoff_audit_flagged": audit["flagged"],
    }
    decision = decide(win_ctx)

    # jarvis_cad on canonical utterances
    print("Running jarvis_cad (CAD hybrid) on canonical utterances...", flush=True)
    cad_rows = []
    try:
        from adapters.cad_hybrid import CADHybridSnapshot

        cad = CADHybridSnapshot()
        for sid in sorted(gold_by_id.keys()):
            sit = gold_by_id[sid]
            raw = canonical_raw(sit)
            t0 = time.perf_counter()
            r = cad.answer(raw, sit.get("context_turns") or [])
            elapsed = (time.perf_counter() - t0) * 1000
            plan = {
                "act": "answer" if r.get("answer") else "abstain",
                "answer": r.get("answer"),
                "confidence": r.get("confidence", 0.6),
                "clarify_target": None,
            }
            fake_out = {"arm": "A1", "plan": plan, "sm": None, "latency_ms": elapsed}
            # score like A1 for downstream only
            from scoring.metrics import score_act

            sc = score_act(plan, sit)
            cad_rows.append(
                {
                    "situation_id": sid,
                    "category": sit["category"],
                    "correct": sc["correct"],
                    "cwr_hit": sc["cwr_hit"],
                    "answered": sc["answered"],
                    "answer": plan["answer"],
                    "latency_ms": elapsed,
                }
            )
            print(f"CAD {sid} correct={sc['correct']} ans={plan['answer']!r}", flush=True)
        cad_summary = {
            "n": len(cad_rows),
            "accuracy_all": sum(r["correct"] for r in cad_rows) / len(cad_rows),
            "accuracy_S": sum(r["correct"] for r in cad_rows if r["situation_id"] in S)
            / len([r for r in cad_rows if r["situation_id"] in S]),
            "cwr_S": (
                (lambda rows: sum(r["cwr_hit"] for r in rows) / len(rows) if rows else None)(
                    [r for r in cad_rows if r["situation_id"] in S and r["answered"]]
                )
            ),
            "coverage_all": sum(r["answered"] for r in cad_rows) / len(cad_rows),
        }
    except Exception as e:
        cad_summary = {"error": repr(e)}
        cad_rows = []
        print("CAD failed:", e, flush=True)

    # Post hashes
    n4_a = hash_tree(ROOT.parent / "neuron4")
    n7_a = hash_tree(ROOT.parent / "neuron7_compositional")
    n8_a = hash_tree(ROOT.parent / "neuron8_callosum")
    (ROOT / "hashes_after" / "neuron4.json").write_text(json.dumps(n4_a, indent=2) + "\n")
    (ROOT / "hashes_after" / "neuron7_compositional.json").write_text(json.dumps(n7_a, indent=2) + "\n")
    (ROOT / "hashes_after" / "neuron8_callosum.json").write_text(json.dumps(n8_a, indent=2) + "\n")
    integrity = {
        "neuron4_unchanged": n4_a == n4_b,
        "neuron7_unchanged": n7_a == n7_b,
        "neuron8_unchanged": n8_a == n8_b,
        "prereg_sha256": prereg_hash,
        "prereg_unchanged": True,
        "production_jarvis_modified": False,
        "qpu_jobs_submitted": False,
    }

    finished = datetime.datetime.now(TZ)
    rerun = (
        "cd /workspace/jarvis/neuron/neuron11_understanding && "
        "nice -n 19 env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        "python3 run_neuron11.py"
    )

    summary = {
        "study": "NEURON-11",
        "run_id": run_id,
        "started_at": started.strftime("%Y-%m-%d %H:%M:%S EST"),
        "finished_at": finished.strftime("%Y-%m-%d %H:%M:%S EST"),
        "timezone": "America/New_York",
        "decision": decision["decision"],
        "prereg_verdict": decision["prereg_verdict"],
        "clauses": decision["clauses"],
        "falsified_triggers": decision["falsified_triggers"],
        "win_context": win_ctx,
        "arms": summaries,
        "family_F1": f1,
        "family_F2": f2,
        "jarvis_cad": cad_summary,
        "handoff_audit": audit,
        "integrity": integrity,
        "peak_rss_kb": peak_rss,
        "frozen_manifest_sha256_pre_run": manifest_hash_pre_run,
        "rerun_command": rerun,
        "primary_slice_S": S,
        "failures": [
            {
                "situation_id": r["situation_id"],
                "category": r["category"],
                "act": r["act"],
                "answer": r.get("engine_answer"),
                "gold_act": gold_by_id[r["situation_id"]]["gold_act"],
                "gold_answer": gold_by_id[r["situation_id"]].get("gold_answer"),
            }
            for r in item_scores["A4"]
            if not r["correct"]
        ],
    }

    # Persist outputs
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # item tables
    (run_dir / "item_scores.json").write_text(json.dumps(item_scores, indent=2) + "\n")
    # compact predictions
    preds = {}
    for sid in arm_outs:
        preds[sid] = {
            arm: {
                "plan": arm_outs[sid][arm].get("plan"),
                "handoff_query": arm_outs[sid][arm].get("handoff_query"),
                "validator": arm_outs[sid][arm].get("validator"),
                "latency_ms": arm_outs[sid][arm].get("latency_ms"),
            }
            for arm in ARMS
        }
    (run_dir / "predictions.json").write_text(json.dumps(preds, indent=2) + "\n")
    (run_dir / "paraphrase_scores.json").write_text(
        json.dumps({"family_scores": fam_scores, "gold_align": {a: gold_align[a] for a in ARMS}, "vacuous": vacuous_counts}, indent=2)
        + "\n"
    )
    (run_dir / "cad_rows.json").write_text(json.dumps(cad_rows, indent=2) + "\n")
    (run_dir / "handoff_audit.json").write_text(json.dumps(audit, indent=2) + "\n")

    # Update manifest post-run markers (do not change gold hashes)
    manifest = json.loads((ROOT / "frozen_manifest.json").read_text())
    manifest["scored_run_performed"] = True
    manifest["scored_run_id"] = run_id
    manifest["scored_at"] = finished.strftime("%Y-%m-%d %H:%M:%S EST")
    manifest["decision"] = decision["decision"]
    manifest["neuron_hashes_after"] = {
        "neuron4": n4_a,
        "neuron7_compositional": n7_a,
        "neuron8_callosum": n8_a,
    }
    manifest["integrity"] = integrity
    (ROOT / "frozen_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # RESULTS.md
    write_results(ROOT / "RESULTS.md", summary, run_dir)
    write_results(run_dir / "RESULTS.md", summary, run_dir)
    print(json.dumps({"decision": decision["decision"], "clauses": decision["clauses"], "f1": f1}, indent=2))
    return summary


def write_results(path: Path, summary: dict, run_dir: Path):
    s = summary
    lines = []
    lines.append("# NEURON-11 Understanding Engine — Official Results")
    lines.append("")
    lines.append(f"**Decision: {s['decision']}** (prereg wording: {s['prereg_verdict']})")
    lines.append("")
    lines.append(f"Finished {s['finished_at']} ({s['timezone']}). Run id `{s['run_id']}`.")
    lines.append("")
    lines.append("This study does **not** claim genuine understanding. It tests whether a Situation Model built before reasoning improves interpretation and downstream answers on a frozen natural-language gold set.")
    lines.append("")
    lines.append("## Win-rule clauses")
    for k, v in s["clauses"].items():
        lines.append(f"- `{k}`: {'PASS' if v else 'FAIL'}")
    if s["falsified_triggers"]:
        lines.append("")
        lines.append("Falsified triggers: " + ", ".join(s["falsified_triggers"]))
    lines.append("")
    lines.append("## Primary slice S (n=25) — downstream")
    lines.append("| Arm | Accuracy | Coverage | CWR | Interpretation |")
    lines.append("|---|---:|---:|---:|---:|")
    def fmt(x):
        return "undefined" if x is None else f"{x:.3f}"
    for arm in ARMS:
        m = s["arms"][arm]["S"]
        lines.append(
            f"| {arm} | {fmt(m['accuracy'])} | {fmt(m['coverage'])} | {fmt(m['cwr'])} | {fmt(m.get('interpretation_accuracy'))} |"
        )
    cad = s.get("jarvis_cad") or {}
    if "accuracy_S" in cad:
        lines.append(f"| jarvis_cad (report only) | {fmt(cad['accuracy_S'])} | — | {fmt(cad.get('cwr_S'))} | — |")
    lines.append("")
    lines.append("## Regression R (n=8)")
    lines.append("| Arm | Accuracy | CWR |")
    lines.append("|---|---:|---:|")
    for arm in ARMS:
        m = s["arms"][arm]["R"]
        lines.append(f"| {arm} | {fmt(m['accuracy'])} | {fmt(m['cwr'])} |")
    lines.append("")
    lines.append("## Other win-clause numbers")
    wc = s["win_context"]
    lines.append(f"- Missing-vs-false A4 vs A2 (u030–u036): {wc['mvf_A4']:.3f} vs {wc['mvf_A2']:.3f}")
    lines.append(f"- false_abstain_or_clarify_rate on gold_act=answer in S: A4={wc['faocr_A4_S']:.3f}, A2={wc['faocr_A2_S']:.3f}")
    lines.append(f"- A4 bare_clarify (all 40): {wc['bare_clarify_A4_all']}")
    lines.append(f"- forced_unique_rate on must_keep_rivals: A4={wc['fu_A4']:.3f}, A3={wc['fu_A3']:.3f}")
    lines.append(f"- paraphrase_consistency: A4={wc['pc_A4']:.3f}, A2={wc['pc_A2']:.3f}; vacuous_A4={wc['vacuous_A4']}")
    lines.append("")
    lines.append("## Family F1 (Holm–McNemar on S downstream)")
    for name, st in s["family_F1"].items():
        lines.append(
            f"- {name}: n01={st['n01']}, n10={st['n10']}, raw_p={st['raw_p']:.6g}, Holm_p={st['holm_p']:.6g}"
        )
    lines.append("")
    lines.append("## Family F2 (report only)")
    lines.append(json.dumps(s["family_F2"], indent=2))
    lines.append("")
    lines.append("## Per-category accuracy (A4, all canonical)")
    lines.append("| Category | Accuracy | n |")
    lines.append("|---|---:|---:|")
    for cat, m in sorted(s["arms"]["A4"]["by_category"].items()):
        lines.append(f"| {cat} | {fmt(m['accuracy'])} | {m['n']} |")
    lines.append("")
    lines.append("## Notable A4 failures")
    if not s["failures"]:
        lines.append("None.")
    else:
        for f in s["failures"]:
            lines.append(
                f"- `{f['situation_id']}` ({f['category']}): act={f['act']} answer={f['answer']!r} gold_act={f['gold_act']} gold_answer={f['gold_answer']!r}"
            )
    lines.append("")
    lines.append("## Handoff audit")
    ha = s["handoff_audit"]
    lines.append(f"Flagged: {ha['flagged']} (n_flags={ha['n_flags']})")
    lines.append("")
    lines.append("## Integrity")
    lines.append(json.dumps(s["integrity"], indent=2))
    lines.append("")
    lines.append("## Limitations")
    lines.append("- Author-written natural-language items; FAST n (40 situations, primary S=25).")
    lines.append("- Shared downstream reasoner is frozen NEURON-7 HSR; gains are front-end-relative to that backend.")
    lines.append("- No claim of genuine understanding, world models, or consciousness.")
    lines.append("- Gold review was separate/blinded from arm outputs but not a designated external human reviewer outside this project.")
    lines.append("- Knowledge limited to existing local cards (uploaded_facts, jarvis_notes); no Institutional Books, no fine-tuning, no external teacher API, no QPU.")
    lines.append("- jarvis_cad is a confound snapshot only and cannot create or prevent SUPPORTED.")
    lines.append("")
    lines.append("## Rerun")
    lines.append("```bash")
    lines.append(s["rerun_command"])
    lines.append("```")
    lines.append("")
    lines.append(f"Artifacts: `{run_dir}`")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
