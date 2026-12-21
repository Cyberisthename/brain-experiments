"""JARVIS-2 + NEURON-12. Thin subclass of Jarvis2: J2's conversation layer (entity focus, typo
repair, direction guard, history cards) is kept; J2's simple learner is replaced by N12
(its JSONL is migrated, not run in parallel). Taught facts reach N4/N7/N8 via adapters.py."""
from __future__ import annotations
import re, sys, time, traceback
from pathlib import Path

for p in ("/workspace/jarvis/jarvis2_conversation", "/workspace/jarvis/jarvis1_integration"):
    if p not in sys.path:
        sys.path.insert(0, p)
from jarvis2.core import Jarvis2, FE, norm, KNOWN, UNKNOWN, FALSE, NA, ModuleCall  # noqa: E402
from jarvis2.learning import LearnedStore  # noqa: E402
from collections import Counter  # noqa: E402
from .acts import classify, QW  # noqa: E402
from .extract import extract, parse_question, gap_phrase, render, AGENT  # noqa: E402
from .store import Store  # noqa: E402
from .adapters import N7Overlay, N4Overlay, n8_overlay, slot_for  # noqa: E402

UNV = "I haven't checked that against a source."
TOLD = "You told me"
HIST_REL_DATE = {"fall date", "capture date", "take date"}


def sent(s):
    return s[:1].upper() + s[1:] if s else s


class JarvisN12(Jarvis2):
    def __init__(self, shadow_n11=True, log_dir=None, store_path=None, verbose=False):
        super().__init__(shadow_n11=shadow_n11, log_dir=log_dir or Path(__file__).resolve().parent.parent / "logs",
                         learned_path="/dev/null" if False else None, verbose=verbose)
        t = time.perf_counter()
        self.learned = LearnedStore(Path(__file__).resolve().parent.parent / "store" / "_j2_learner_disabled.jsonl")  # J2 learner off (N12 owns learning)
        self.store = Store(store_path)
        self._base_n7, self._base_n8, self._base_n4 = self.n7, self.n8, self.n4
        self._refresh()
        self.diag["load_ms"]["N12"] = round((time.perf_counter() - t) * 1000, 1)
        self.diag["n12"] = {"store": str(self.store.path), "active_records": len(self.store.active())}

    # ---------------------------------------------------------------- overlays into N4/N7/N8
    def _refresh(self):
        t = time.perf_counter()
        recs = self.store.active()
        try:
            self.n7 = N7Overlay(self._base_n7, recs) if self._base_n7 else None
            self.n8 = n8_overlay(self._base_n8, self.n7.facts) if (self._base_n8 and self.n7) else self._base_n8
            facts = self.n7.facts if self.n7 else []
            self.F = {f["id"]: f for f in facts}
            self.author_slots = [f for f in facts if f["slot"].startswith("author of ")]
            self.direct_facts = [f for f in facts if f["kind"] not in ("definition", "work") and not f["slot"].startswith(("work by", "means ", "definition of"))]
            from jarvis1.orchestrator import htoks, stem
            self.slot_df = Counter(t2 for f in self.direct_facts for t2 in {stem(x) for x in htoks(f["slot"]) if "-" not in x})
            for r in recs:
                for w in re.findall(r"[a-z]+", (r["statement"] + " " + r["value"]).lower()):
                    if len(w) >= 3 and w not in self.lex.vocab:
                        self.lex.card_vocab.add(w); self.lex.vocab.add(w); self.lex.by_first[w[0]].append(w)
        except Exception:
            self.diag.setdefault("n12_errors", []).append(traceback.format_exc(limit=3))
            self.n7, self.n8 = self._base_n7, self._base_n8
        try:
            self.n4 = N4Overlay(self._base_n4.se, recs) if self._base_n4 else None
        except Exception:
            self.diag.setdefault("n12_errors", []).append(traceback.format_exc(limit=3))
            self.n4 = self._base_n4
        self.diag["n12_refresh_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # ---------------------------------------------------------------- turn
    def _turn(self, turn):
        try:
            if self._n12_turn(turn):
                return
        except Exception as e:  # N12 must never kill the chat
            turn.fallbacks.append(f"N12 error {type(e).__name__}: {e}")
            turn.calls.append(ModuleCall("N12", "n12/live.py:_n12_turn", turn.user_raw, None, 0, False, traceback.format_exc(limit=3)))
        pend = self.state.focus.get("pending_q")
        super()._turn(turn)
        try:
            self._n12_post(turn, pend)
        except Exception as e:
            turn.fallbacks.append(f"N12 post error {type(e).__name__}: {e}")

    def _teach(self, *a, **k):   # J2 simple learner disabled: N12 owns learning
        return False

    def _recall(self, turn, q):  # J2 learned recall disabled (N12 answers before J2 runs)
        return False

    def _n12_turn(self, turn):
        st = self.state
        raw = turn.user_raw.strip()
        fixed, _ = self.repair.repair(raw)
        conflict = st.focus.get("n12_conflict")
        pend_q = st.focus.get("n12_pending_q")
        ex = extract(raw, pend_q)
        act = classify(raw, has_triple=bool(ex), pending_conflict=bool(conflict), pending_question=bool(pend_q))
        turn.query = {"n12": {"speech_act": act, "extracted": ex}}
        turn.n12 = {"speech_act": act, "extracted": ex}
        if conflict:
            st.focus.pop("n12_conflict", None)
            if act in ("correction", "other", "fact") and not QW.match(raw):
                return self._resolve_conflict(turn, conflict, raw)
        if act in ("guess", "joke", "hypothetical"):
            st.focus.pop("n12_pending_q", None)
            msg = {"guess": "Sounds like a guess, so I won't save it as a fact. If you find out for sure, tell me and I'll remember it.",
                   "joke": "Ha — I'll take that as a joke, not something to remember.",
                   "hypothetical": "Fun hypothetical — I'll treat it as a what-if, not a fact, so I won't store it."}[act]
            if act == "hypothetical" and QW.match(raw):
                return False  # e.g. "what if X?" — let J2 answer conversationally, still nothing stored
            return self._say(turn, "n12:" + act, msg, NA, decided=f"N12.classifier({act}; not stored)", act="chitchat")
        if act == "correction":
            return self._correction(turn, raw)
        if act == "fact" and ex:
            st.focus.pop("n12_pending_q", None)
            return self._learn(turn, ex, raw)
        if act == "question":
            return self._question(turn, raw, fixed)
        return False

    # ---------------------------------------------------------------- learning
    def _sourced_value(self, r):
        """value for (entity, attribute) from SOURCED knowledge (N7 base facts / history cards), if any."""
        slot = slot_for(r)
        base = [f for f in self._base_n7.facts if f["slot"] == slot and not f["weak"]] if self._base_n7 else []
        if base:
            return base[0]["value"], base[0]["card"]
        if r["attribute"].endswith(" date"):
            for c in self.hist.cards:
                if c["relation"] == "when" and any(r["entity"] == a or r["entity"] in a.split(" of ")[-1:] for a in c["aliases"]):
                    return c["value"], c["source"]
        return None, None

    def _learn(self, turn, ex, raw):
        st = self.state
        for r in ex:
            sv, src = self._sourced_value(r)
            if sv is not None and norm(sv) != norm(r["value"]) and not (re.search(r"\d", sv) and r["value"] in sv):
                st.focus["n12_conflict"] = {"kind": "source", "new": r, "old_value": sv, "source": src, "all": ex, "raw": raw}
                return self._say(turn, "n12:conflict", f"Hold on — my sourced notes say {render({**r, 'value': sv})} ({src}). You're telling me {r['value']}. "
                                 f"I won't overwrite a sourced fact silently. Which should I go with — keep {sv}, or note {r['value']} as your claim?",
                                 UNKNOWN, decided="N12.conflict(sourced)", act="clarify")
            old = self.store.find(r["entity"], r["attribute"])
            if old and norm(old["value"]) != norm(r["value"]):
                st.focus["n12_conflict"] = {"kind": "taught", "new": r, "old_id": old["id"], "old_value": old["value"], "all": ex, "raw": raw}
                return self._say(turn, "n12:conflict", f"Hmm — earlier you told me {old['statement']}. Now you're saying {r['value']}. Which one is right?",
                                 UNKNOWN, decided="N12.conflict(taught)", act="clarify")
        saved = []
        for r in ex:
            old = self.store.find(r["entity"], r["attribute"])
            saved.append(old if old else self.store.add(r, raw=raw, session=st.session_id))
        self._refresh()
        st.focus["n12_last"] = saved[0]["id"]
        self._focus_from_rec(saved[0])
        turn.provenance = [{"module": "N12.store", "record": s["id"], "provenance": "user_taught", "verified": False,
                            "entity": s["entity"], "attribute": s["attribute"], "value": s["value"]} for s in saved]
        return self._say(turn, "n12:learn", f"Got it — I'll remember that {saved[0]['statement']}" + (f", and that {saved[1]['statement']}" if len(saved) > 1 else "") +
                         ". I'll keep it as something you told me, not a checked fact.", KNOWN, decided="N12.store(user_taught)", act="learn")

    def _resolve_conflict(self, turn, c, raw):
        t = raw.lower()
        new, oldv = c["new"]["value"].lower(), str(c["old_value"]).lower()
        keep_old = (oldv.split()[0] in t and new.split()[0] not in t) or re.search(r"\b(keep|never ?mind|forget it|no|nope|wrong|cancel)\b", t) and new.split()[0] not in t
        use_new = (new.split()[0] in t) or re.search(r"\b(yes|yeah|right|correct|use|update|change)\b", t)
        if keep_old and not (new.split()[0] in t):
            return self._say(turn, "n12:conflict_keep", f"OK — I'll keep {c['old_value']} and won't store {c['new']['value']}.", NA, decided="N12.conflict(kept existing)", act="chitchat")
        if use_new:
            if c["kind"] == "taught":
                r = self.store.correct(c["old_id"], c["new"]["value"], raw, self.state.session_id, kind="user_correction(conflict resolved)")
                self._refresh(); self.state.focus["n12_last"] = r["id"]
                return self._say(turn, "n12:correct", f"Updated — {r['statement']} (you corrected it from {c['old_value']}). Still marked as something you told me.",
                                 KNOWN, decided="N12.correction", act="correct")
            r = self.store.add(c["new"], raw=c["raw"], session=self.state.session_id, origin="user_claim_conflicts_source",
                               note=f"conflicts with sourced value {c['old_value']} ({c['source']})")
            r["status"] = "disputed"; self.store._write(r)
            return self._say(turn, "n12:disputed", f"Noted as your claim that {r['statement']} — but I'll keep answering {c['old_value']} from my source and mention that you disagreed.",
                             KNOWN, decided="N12.conflict(user claim kept separate)", act="correct")
        return self._say(turn, "n12:conflict_drop", f"No problem — I'll leave it as {c['old_value']}.", NA, decided="N12.conflict(dropped)", act="chitchat")

    def _correction(self, turn, raw):
        st = self.state
        body = re.sub(r"^(actually|no|nope|correction|wait|sorry|oops|my bad|that'?s wrong|not quite)\b[,:!.]?\s*", "", raw.strip(), flags=re.I)
        ex = extract(body, None)
        target = None
        if ex:
            target = self.store.find(ex[0]["entity"], ex[0]["attribute"]); newv = ex[0]["value"]
        else:
            m = re.match(r"^(?:it'?s|it is|it was|that'?s|its|the answer is|they'?re|he'?s|she'?s)\s+(.+)$", body, re.I)
            newv = re.split(r",\s+|\s+(?:with|not)\s+", m.group(1))[0].strip(" .!") if m else None
            rid = st.focus.get("n12_last")
            target = self.store.recs.get(rid) if rid else None
        if not target or not newv:
            if ex:
                return self._learn(turn, ex, raw)
            return self._say(turn, "n12:correction_unclear", "Sorry — what should I correct? Tell me the full fact, like \"the capital of X is Y\".", UNKNOWN, decided="N12.correction(no target)", act="clarify")
        old = target["value"]
        r = self.store.correct(target["id"], newv, raw, st.session_id)
        self._refresh(); st.focus["n12_last"] = r["id"]
        return self._say(turn, "n12:correct", f"Got it, corrected: {r['statement']} (you'd said {old} before). I'll remember the change.", KNOWN, decided="N12.correction", act="correct")

    # ---------------------------------------------------------------- questions
    def _rec_answer(self, turn, r, how="direct"):
        st = self.state
        st.focus["n12_last"] = r["id"]
        prov = {"module": "N12.store", "record": r["id"], "provenance": "user_taught", "verified": False, "ts": r["ts"]}
        q = turn.resolved or turn.user_raw
        # show the frozen modules see it too (overlay, existing call signatures)
        if self.n4:
            o4, c4 = self.n4.ask(q); turn.calls.append(c4); prov["n4_overlay_answer"] = (o4 or {}).get("answer")
        if self.n7:
            o7, c7 = self.n7.answer({"text": q, "task": "direct", "slot": slot_for(r)}); turn.calls.append(c7); prov["n7_overlay_answer"] = (o7 or {}).get("answer")
        turn.provenance = [prov]
        corr = f" (You corrected it earlier from {r['history'][-1]['value']}.)" if r.get("history") else ""
        self._focus_from_rec(r)
        return self._say(turn, "n12:recall", f"{TOLD} {r['statement']}. {UNV}{corr}", KNOWN, decided=f"N12.store({how}; N4/N7 overlay cross-check)", answer=r["value"])

    def _focus_from_rec(self, r):
        st = self.state
        st.focus["hist_it"] = r["entity_display"] if not r["entity"].startswith("my") else st.focus.get("hist_it")
        if r["attribute"] in AGENT.values():
            st.focus["person"] = r["value"]
            st.focus["n12_it"] = r["entity"]

    def _question(self, turn, raw, fixed):
        st = self.state
        t = raw.lower().strip()
        last = self.store.recs.get(st.focus.get("n12_last") or "")
        # provenance / meta questions
        m = re.search(r"\bwhat did i (?:first |originally |initially )?(?:tell|say to) you about (.+?)\??$", t)
        if m:
            p = parse_question("what is " + m.group(1))
            r = self.store.find(p["entity"], p["attribute"]) if p else None
            if r:
                h = r.get("history") or []
                first = h[0]["value"] if h else r["value"]
                msg = f"At first you told me {first}" + (f"; later you corrected it to {r['value']}." if h else ", and you haven't changed it.")
                return self._say(turn, "n12:history", msg, KNOWN, decided="N12.store(history)", answer=first, act="answer")
        if re.search(r"\b(did you change|did that change|what did you change|was that changed)\b", t) and last:
            h = last.get("history") or []
            msg = f"Yes — you corrected it from {h[-1]['value']} to {last['value']}." if h else f"No — it's still what you told me: {last['statement']}."
            return self._say(turn, "n12:history", msg, KNOWN, decided="N12.store(history)", answer=last["value"], act="answer")
        if re.search(r"\b(verified|are you sure|is that (true|right|correct|a fact)|how do you know|is it true|can you confirm|fact check)\b", t):
            r = None
            for rr in sorted(self.store.active(), key=lambda x: x["ts"], reverse=True):
                if any(w in t for w in re.findall(r"[a-z]{4,}", rr["statement"].lower())):
                    r = rr; break
            r = r or (last if not re.search(r"\babout\b", t) else None)
            if r:
                return self._say(turn, "n12:provenance", f"No, not verified — {TOLD.lower()} {r['statement']}, and I haven't checked it against any source. It's stored as user-taught, not as a confirmed fact.",
                                 KNOWN, decided="N12.provenance", answer="not verified", act="answer")
            return False
        p = parse_question(fixed) or parse_question(raw)
        if p and p.get("entity") in ("it", "that", "he", "she", "they") and st.focus.get("n12_it"):
            p["entity"] = st.focus["n12_it"]
        if not p:
            return False
        if p["inverse"]:
            hits = self.store.find_value(p["attribute"], p["entity"])
            if hits:
                r = hits[-1]; turn.resolved = turn.resolved or raw
                return self._rec_answer(turn, r, how="inverse")
            return False
        r = self.store.find(p["entity"], p["attribute"])
        if r is None and p["entity"] in ("it",) and st.focus.get("n12_it"):
            r = self.store.find(st.focus["n12_it"], p["attribute"])
        if r is None and re.search(r"\b(it|that)\b", raw, re.I) and st.focus.get("n12_it"):
            r = self.store.find(st.focus["n12_it"], p["attribute"])
        if r:
            sv, src = self._sourced_value(r)
            if sv is not None and norm(sv) != norm(r["value"]):
                return False  # sourced knowledge answers; J2 handles it
            return self._rec_answer(turn, r)
        # reversed direction against taught facts: asked ATTR of X, but X is only a stored VALUE of ATTR
        rev = [x for x in self.store.find_value(p["attribute"], p["entity"]) if x["entity"] != p["entity"]]
        if rev and p["attribute"] not in ("is a",):
            x = rev[-1]
            return self._say(turn, "n12:reversed", f"I don't have the {p['attribute']} of {p['entity'].title()}. {TOLD} {x['statement']} — that's the other direction, so I won't flip it. If you know the {p['attribute']} of {p['entity'].title()}, tell me.",
                             UNKNOWN, decided="N12.direction_guard", act="abstain")
        st.focus["n12_gap"] = p
        return False

    # ---------------------------------------------------------------- after J2
    def _n12_post(self, turn, pend):
        st = self.state
        deps = [p for p in (turn.provenance or []) if str(p.get("card", "")).startswith("n12:")]
        if deps and turn.act == "answer":
            turn.response += f" (Part of that comes from what you told me — {', '.join(sorted({self.F.get(p.get('fact_id'), {}).get('raw', p.get('value', '')) or '' for p in deps}))}. {UNV})"
            turn.decided_by += " + N12 taught facts"
        elif turn.act == "answer" and turn.decided_by.startswith("N4"):
            for p in turn.provenance:
                ent = ((p.get("mapped") or {}).get("entity") or "")
                r = next((x for x in self.store.active() if x["entity"] == ent), None)
                if r:
                    turn.response = f"{TOLD} {r['statement']}. {UNV}"; turn.decided_by = "N4.memory(N12 overlay)"
        gap = st.focus.pop("n12_gap", None)
        if turn.status == UNKNOWN and turn.act == "abstain":
            p = gap or parse_question(turn.resolved or turn.user_raw)
            if p:
                known = self.store.about(p["entity"])
                kn = ""
                if known:
                    kn = f"I do know {known[0]['statement']} (you told me), but "
                elif any(p["entity"] in f["slot"] for f in (self._base_n7.facts if self._base_n7 else [])[:2000]) or self.hist.mentions(p["entity"]):
                    kn = f"I know a little about {p['entity'].title()}, but "
                msg = (kn or "I don't have that yet — ") + f"what I'm missing is {gap_phrase(p)}. If you know it, tell me and I'll remember it (as something you told me)."
                if not turn.response.startswith(("I don't have that.", "I don't have a ")):
                    turn.response = sent(msg)
                st.focus["n12_pending_q"] = {**p, "entity_display": p["entity"]}
                turn.query = {**(turn.query or {}), "n12_gap": p}
            else:
                st.focus.pop("n12_pending_q", None)
        else:
            st.focus.pop("n12_pending_q", None)
