"""Hand taught facts to the FROZEN NEURON-4 / NEURON-7 / NEURON-8 through their existing call
signatures. No NEURON file is edited; overlays are new in-memory objects built with their own code.

  N7: system.py Corpus(cards, facts) + make_arm('hsr', corpus)   (cards/facts = base + taught)
  N8: system.py answer('callosum', q, A, B)  — taught facts are ordinary fact dicts in A/B
      (J1's N8Comm instance is cloned with facts = base + taught)
  N4: chat_rag/shadow_eauto.py ShadowEAuto(views, facts) — taught facts rendered as N4 memory
      views (same markdown-table format render_memory produces), facts via build_facts()."""
import copy, re, sys
from types import SimpleNamespace
from .extract import num

N7 = "/workspace/jarvis/neuron/neuron7_compositional"
AGENT_SLOT = {"author": "author of {e}", "inventor": "inventor of {e}"}


def slot_for(r):
    a, e = r["attribute"], r["entity"]
    if a in AGENT_SLOT:
        return AGENT_SLOT[a].format(e=e)
    return f"{a} of {e}"


def n7_facts(recs, start_id):
    """taught records -> N7 fact dicts (same schema as N7 extract/enrich) + one card per record."""
    facts, cards = [], []
    for r in recs:
        cid = f"n12:{r['id']}"
        cards.append({"id": cid, "text": r["statement"][:1].upper() + r["statement"][1:] + "."})
        n, unit = num(r["value"])
        val = n if (n is not None) else r["value"]
        kind = "author" if r["attribute"] == "author" else "span"
        def add(slot, value, kind):
            facts.append(dict(id=start_id + len(facts), project="n12_taught", slot=slot, value=str(value), card=cid, raw=r["statement"][:120],
                              span=[0, 0], weak=False, kind=kind, provenance="user_taught", verified=False))
        add(slot_for(r), val, kind)
        if r["attribute"] == "author":
            add(f"work by {r['value'].lower()}", r["entity_display"], "work")
        if r["attribute"] == "inventor":
            add(f"invented {r['entity']}", val, "inventor")
    return facts, cards


class N7Overlay:
    """Same interface J1 uses (answer, retrieve_cards, facts, ad.cards) over base + taught."""
    name = "N7.hsr"

    def __init__(self, base, recs):
        if N7 not in sys.path:
            sys.path.insert(0, N7)
        from system import Corpus, make_arm
        self.base = base
        tf, tc = n7_facts(recs, len(base.facts))
        self.taught_facts = tf
        self.facts = list(base.facts) + tf
        cards = list(base.ad.cards) + tc
        self.corpus = Corpus(cards, self.facts)
        arm = make_arm("hsr", self.corpus, seed=0)
        self.ad = SimpleNamespace(cards=cards, facts=self.facts, corpus=self.corpus, arm=arm,
                                  answer=lambda q: arm.answer({k: v for k, v in q.items() if k not in {"gold", "kind", "gold_answer", "situation_id"}}),
                                  gazetteer=base.ad.gazetteer)
        self.slots = sorted({f["slot"] for f in self.facts})

    def answer(self, q):
        from jarvis1.modules import timed
        out, call = timed(self.name, "neuron7_compositional/system.py:HSRArm.answer (corpus = base + N12 taught)", q, self.ad.answer, q)
        if call.ok:
            call.response = {k: out.get(k) for k in ("answer", "confidence", "decision", "deps", "n_hypotheses", "counterfactuals")}
        return out, call

    def retrieve_cards(self, text, k=3):
        return self.corpus.retrieve(text, k=k)


def n8_overlay(n8, facts):
    o = copy.copy(n8)
    o.facts = facts
    return o


def n4_views(recs):
    views = []
    for r in recs:
        fname = f"n12_{r['id']}.md"
        ent, attr = r["entity"], r["attribute"]
        n, _ = num(r["value"])
        val = n if n is not None else r["value"]
        stmt = r["statement"][:1].upper() + r["statement"][1:] + "."
        body = "\n".join([f"## n12_{r['id']}", stmt, stmt, "", f"| entity | {attr} |", "| --- | --- |", f"| {ent} | {val} |", "",
                          "(user_taught; not independently verified)"])
        views.append({"id": f"/shadow/{fname}#0", "text": f"[meta date=2026-11-06 project=chat_rag/shadow file={fname}]\n{body}",
                      "project": "chat_rag/shadow", "path": f"/shadow/{fname}"})
    return views


class N4Overlay:
    name = "N4.memory"

    def __init__(self, base_se, recs):
        from shadow_eauto import ShadowEAuto, build_facts
        self.views = list(base_se.views) + n4_views(recs)
        self.se = ShadowEAuto(self.views, build_facts(self.views))

    def ask(self, question):
        from jarvis1.modules import timed
        return timed(self.name, "chat_rag/shadow_eauto.py:ShadowEAuto.answer (views = base + N12 taught)", {"question": question}, self.se.answer, question)
