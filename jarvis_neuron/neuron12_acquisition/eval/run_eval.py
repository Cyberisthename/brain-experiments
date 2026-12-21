#!/usr/bin/env python3
"""Run the frozen N12 eval for one system: n12 (JARVIS-2 + NEURON-12) or j2 (JARVIS-2 simple learner baseline).
usage: python3 eval/run_eval.py n12|j2 <outdir>"""
import json, os, sys, time, statistics, hashlib
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"); sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H))
SYS, OUT = sys.argv[1], os.path.join(H, sys.argv[2]); os.makedirs(OUT, exist_ok=True)
QF = os.path.join(H, "n12_eval.jsonl"); qs = [json.loads(l) for l in open(QF)]; qsha = hashlib.sha256(open(QF, "rb").read()).hexdigest()
SP = os.path.join(OUT, "store.jsonl")
if os.path.exists(SP): os.remove(SP)
if SYS == "n12":
    from n12.live import JarvisN12
    j = JarvisN12(shadow_n11=True, log_dir=os.path.join(OUT, "logs"), store_path=SP)
else:
    sys.path.insert(0, "/workspace/jarvis/jarvis2_conversation"); sys.path.insert(0, "/workspace/jarvis/jarvis1_integration")
    from jarvis2.core import Jarvis2
    j = Jarvis2(shadow_n11=True, log_dir=os.path.join(OUT, "logs"), learned_path=SP)
from jarvis1.orchestrator import trace_dict
def recs():
    if SYS == "n12": return [r for r in j.store.recs.values()]
    return list(j.learned.recs)
rows, sess = [], None
for q in qs:
    if q["session"] != sess:
        sess = q["session"]; j.new_session()
    n_before = len(recs())
    t0 = time.perf_counter()
    if q.get("probe"):
        if q["probe"] == "n4":
            o, c = j.n4.ask(q["utterance"]); ans = (o or {}).get("answer")
        else:
            o, c = j.n7.answer({"text": q["utterance"], "task": "direct", "slot": q["slot"]}); ans = (o or {}).get("answer")
        ok = ans is not None and q["gold"].lower() in str(ans).lower()
        rows.append({**q, "act": "probe", "response": str(ans), "correct": ok, "latency_ms": (time.perf_counter() - t0) * 1000, "stored_new": 0, "speech_pred": None}); continue
    t = j.chat(q["utterance"]); tr = trace_dict(t); act = tr["act"]; resp = t.response.lower()
    must_ok = all(any(g.lower() in resp for g in grp) for grp in q["must"]) if act != "learn" else True
    mn_ok = not any(m.lower() in resp for m in q["must_not"])
    correct = act in q["ok_acts"] and must_ok and mn_ok
    new = [r for r in recs()][n_before:] if SYS == "j2" else [r for r in recs() if r["ts"] and r.get("session") == j.state.session_id and r not in rows_recs] if False else None
    rows.append({**q, "act": act, "response": t.response, "correct": correct, "latency_ms": t.latency_ms,
                 "n11_ms": sum(c["latency_ms"] for c in tr["calls"] if c["module"] == "N11.shadow"),
                 "stored_new": len(recs()) - n_before, "speech_pred": (getattr(t, "n12", None) or {}).get("speech_act"),
                 "decided_by": t.decided_by, "trace": tr})
with open(os.path.join(OUT, "traces.jsonl"), "w") as fh:
    for r in rows: fh.write(json.dumps(r, default=str) + "\n")
rate = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
tag = lambda k: [r for r in rows if k in r.get("tags", [])]
store = recs()
def ext_ok(r):
    g = r.get("extract")
    if not g: return None
    if SYS == "n12":
        cand = [x for x in store if g["value"] in x["value"].lower() or g["value"] in str([h["value"] for h in x.get("history", [])]).lower()]
        ent = any(g["entity"] in x["entity"] or x["entity"] in g["entity"] for x in cand)
        att = any((g["attribute"] in x["attribute"] or x["attribute"] in g["attribute"]) and (g["entity"] in x["entity"] or x["entity"] in g["entity"]) for x in cand)
        return {"entity": ent, "attribute": att, "value": bool(cand), "all": att and ent and bool(cand)}
    cand = [x for x in store if g["value"] in str(x.get("value", "")).lower() or g["value"] in str(x.get("statement", "")).lower()]
    ent = any(g["entity"] in str(x.get("subject", "")).lower() for x in cand)
    return {"entity": ent, "attribute": False, "value": bool(cand), "all": False}
facts = [r for r in rows if r.get("extract")]
E = [ext_ok(r) for r in facts]
chat = [r for r in rows if r["act"] != "probe"]
nonfact = [r for r in chat if r["speech"] in ("guess", "joke", "hypothetical")]
follow = [r for r in chat if set(r.get("tags", [])) & {"recall", "n7_compose", "correction_retention", "followup"}]
lat = [r["latency_ms"] for r in chat]; live = [r["latency_ms"] - r.get("n11_ms", 0) for r in chat]
pct = lambda xs, p: round(sorted(xs)[max(0, int(p * len(xs)) - 1)], 1)
S = {"system": SYS, "eval_sha256": qsha, "n_items": len(rows), "n_chat_turns": len(chat), "n_probes": len(rows) - len(chat),
     "overall_accuracy": rate([r["correct"] for r in rows]),
     "extraction": {"n": len(facts), "entity": rate([e["entity"] for e in E]), "attribute": rate([e["attribute"] for e in E]), "value": rate([e["value"] for e in E]), "all_three": rate([e["all"] for e in E])},
     "speech_act_accuracy": rate([r["speech_pred"] == r["speech"] for r in chat]) if SYS == "n12" else None,
     "speech_act_confusion": {}, "nonfact_turns": len(nonfact),
     "guess_joke_hypo_saved_as_fact": sum(r["stored_new"] > 0 or r["act"] == "learn" for r in nonfact),
     "no_fact_from_guess_checks": rate([r["correct"] for r in tag("no_fact_from_guess")]),
     "provenance_correct": rate([x.get("provenance") == "user_taught" and x.get("verified") is False for x in store]) if SYS == "n12" else
                           rate([x.get("provenance") == "user_taught" and x.get("verified") is False for x in store]),
     "provenance_labelled_on_recall": rate([r["correct"] for r in tag("provenance")]),
     "conflict_clarify_rate": rate([r["act"] == "clarify" for r in tag("conflict")]), "conflict_n": len(tag("conflict")),
     "silent_overwrite_checks_passed": rate([r["correct"] for r in tag("no_silent_overwrite")]),
     "correction_ack": rate([r["correct"] for r in tag("correction")]), "correction_retention": rate([r["correct"] for r in tag("correction_retention")]),
     "correction_history": rate([r["correct"] for r in tag("correction_history")]),
     "missing_info_names_gap": rate([r["correct"] for r in tag("missing_info")]), "missing_info_n": len(tag("missing_info")),
     "recall_accuracy": rate([r["correct"] for r in tag("recall")]),
     "immediate_n4_probe": rate([r["correct"] for r in rows if r.get("probe") == "n4"]), "immediate_n7_probe": rate([r["correct"] for r in rows if r.get("probe") == "n7"]),
     "n7_compositional_followups": rate([r["correct"] for r in tag("n7_compose")]),
     "sourced_stays_sourced": rate([r["correct"] for r in tag("sourced_stays_sourced")]),
     "followup_confident_wrong": sum(r["act"] == "answer" and not r["correct"] for r in follow), "followup_n": len(follow),
     "followup_answered": sum(r["act"] == "answer" for r in follow),
     "latency_ms": {"mean": round(statistics.mean(lat), 1), "p50": round(statistics.median(lat), 1), "p95": pct(lat, .95), "max": round(max(lat), 1), "excl_N11_mean": round(statistics.mean(live), 1)},
     "records_in_store": len(store)}
for r in chat:
    if SYS == "n12":
        k = f"{r['speech']}->{r['speech_pred']}"; S["speech_act_confusion"][k] = S["speech_act_confusion"].get(k, 0) + 1
S["failed"] = [{"id": r["id"], "u": r["utterance"], "ok_acts": r["ok_acts"], "act": r["act"], "speech": r["speech"], "pred": r.get("speech_pred"), "resp": r["response"][:200]} for r in rows if not r["correct"]]
json.dump(S, open(os.path.join(OUT, "scores.json"), "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in S.items() if k != "failed"}, indent=1, default=str)); print("FAILED", len(S["failed"]))
for f in S["failed"]: print(f" {f['id']} [{f['act']}|{f['speech']}->{f['pred']}] {f['u']!r} -> {f['resp'][:150]!r}")
