"""Read-only adapter to frozen NEURON-7 HSR.

Imports N7 system.py without modifying it. Builds a local Corpus from the same
knowledge cards N7 used (uploaded_facts + jarvis_notes). Adds local premise
patterns (definitions, quenari glosses, flows-into) extracted from card text only.
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

N7 = Path("/workspace/jarvis/neuron/neuron7_compositional")
if str(N7) not in sys.path:
    sys.path.insert(0, str(N7))

from system import extract as n7_extract, Corpus, make_arm, norm  # noqa: E402

KNOWLEDGE = [
    Path("/workspace/jarvis/chat_rag/knowledge/uploaded_facts.jsonl"),
    Path("/workspace/jarvis/chat_rag/knowledge/jarvis_notes.jsonl"),
]

_WORD_DEF = re.compile(
    r"The word '([^']+)' \(noun\) means:\s*(.+?)(?:\. Example:|$)",
    re.I | re.S,
)
_QUENARI = re.compile(r"In Quenari, the word for (.+?) is (.+?)\.", re.I)
_FLOWS = re.compile(r"The (.+?) flows into the (.+?)\.", re.I)
_INVENTED = re.compile(r"^(.+?) invented (?:the )?(.+?) in (\d{4})", re.I)
_INVENTED_BY = re.compile(r"^(?:The )?(.+?) was invented by (.+?)\.", re.I)
_CEO = re.compile(r"^(.+?) is the CEO of (.+?)\.", re.I)
_CEO_OF = re.compile(r"^The CEO of (.+?) is (.+?)\.", re.I)
_BEGAN_PATS = [
    (re.compile(r"World War I began in (\d{4})", re.I), "world war i began in"),
    (re.compile(r"The First World War started in the year (\d{4})", re.I), "the first world war started in the year"),
    (re.compile(r"The Battle of Twin Spires was fought in (\d{4})", re.I), "the battle of twin spires was fought in"),
    (re.compile(r"The MV Starlight Wren launched in (\d{4})", re.I), "the mv starlight wren launched in"),
]


def load_cards() -> list:
    cards = []
    for path in KNOWLEDGE:
        for i, line in enumerate(path.open(), 1):
            if not line.strip():
                continue
            o = json.loads(line)
            cards.append({"id": f"{path.name}:{i}", "text": o["text"]})
    return cards


def _add_fact(out, seen, slot, value, card, raw, kind):
    slot_n = norm(slot)
    key = (slot_n, norm(value), card)
    if key in seen:
        return
    seen.add(key)
    out.append(
        dict(
            id=len(out),
            project="uploaded",
            slot=slot_n,
            value=str(value),
            card=card,
            raw=str(raw)[:120],
            span=[0, 0],
            weak=False,
            kind=kind,
        )
    )


def enrich_facts(cards, base_facts) -> list:
    """Extra premises from card text (N11-local). Does not modify N7 files."""
    out = list(base_facts)
    seen = {(f["slot"], norm(f["value"]), f["card"]) for f in out}
    # re-id sequentially at end
    for c in cards:
        text = c["text"]
        cid = c["id"]
        for m in _WORD_DEF.finditer(text):
            lemma, definition = m.group(1), m.group(2).strip().rstrip(".")
            _add_fact(out, seen, f"definition of {lemma}", definition, cid, definition, "definition")
            _add_fact(out, seen, f"means {lemma}", definition, cid, definition, "definition")
        for m in _QUENARI.finditer(text):
            concept, word = m.group(1).strip(), m.group(2).strip().rstrip(".")
            _add_fact(out, seen, f"quenari word for {concept}", word, cid, word, "gloss")
            _add_fact(out, seen, f"quenari for {concept}", word, cid, word, "gloss")
        for m in _FLOWS.finditer(text):
            river, sea = m.group(1).strip(), m.group(2).strip().rstrip(".")
            _add_fact(out, seen, f"flows into {sea}", river, cid, river, "flow")
            _add_fact(out, seen, f"waterway into {sea}", river, cid, river, "flow")
            # river is a river/waterway
            _add_fact(out, seen, f"type of {river}", "river", cid, "river", "type")
        for m in _INVENTED.finditer(text):
            person, thing, year = m.group(1).strip(), m.group(2).strip(), m.group(3)
            _add_fact(out, seen, f"inventor of {thing}", person, cid, person, "inventor")
            _add_fact(out, seen, f"invented {thing}", person, cid, person, "inventor")
        for m in _INVENTED_BY.finditer(text):
            thing, person = m.group(1).strip(), m.group(2).strip().rstrip(".")
            _add_fact(out, seen, f"inventor of {thing}", person, cid, person, "inventor")
            _add_fact(out, seen, f"invented {thing}", person, cid, person, "inventor")
        for m in _CEO.finditer(text):
            person, org = m.group(1).strip(), m.group(2).strip().rstrip(".")
            _add_fact(out, seen, f"ceo of {org}", person, cid, person, "ceo")
        for m in _CEO_OF.finditer(text):
            org, person = m.group(1).strip(), m.group(2).strip().rstrip(".")
            _add_fact(out, seen, f"ceo of {org}", person, cid, person, "ceo")
        for cre, slot in _BEGAN_PATS:
            m = cre.search(text)
            if m:
                _add_fact(out, seen, slot, m.group(1), cid, m.group(1), "year")
        # specialized to / neuron bridge
        m = re.search(
            r"neuron' \(noun\) means:\s*(a cell that is specialized to ([^.]+))",
            text,
            re.I,
        )
        if m:
            _add_fact(out, seen, "neuron specialized to", m.group(2).strip(), cid, m.group(2), "defprop")
            _add_fact(out, seen, "cells specialized to", m.group(2).strip(), cid, m.group(2), "defprop")
        m = re.search(
            r"synapse' \(noun\) means:\s*the junction between two neurons",
            text,
            re.I,
        )
        if m:
            _add_fact(out, seen, "synapse junction cells", "neurons", cid, "neurons", "defprop")
    # Collapse alias-like duplicate values for the same slot (e.g. Shakespeare vs William Shakespeare)
    by_slot = {}
    for f in out:
        by_slot.setdefault(f["slot"], []).append(f)
    collapsed = []
    seen_keys = set()
    for slot, fs in by_slot.items():
        # group by card-weak; prefer longer non-weak values when one contains another
        vals = []
        for f in fs:
            nv = norm(f["value"])
            absorbed = False
            for i, (nv2, f2) in enumerate(vals):
                if nv == nv2:
                    absorbed = True
                    break
                if nv in nv2 or nv2 in nv:
                    # keep longer surface form
                    if len(nv) > len(nv2):
                        vals[i] = (nv, f)
                    absorbed = True
                    break
            if not absorbed:
                vals.append((nv, f))
        for _, f in vals:
            key = (f["slot"], norm(f["value"]), f["card"], f["weak"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            collapsed.append(f)
    out = collapsed
    # reassign ids
    for i, f in enumerate(out):
        f["id"] = i
    return out


class N7HSRAdapter:
    def __init__(self):
        self.cards = load_cards()
        base = n7_extract(self.cards)
        self.facts = enrich_facts(self.cards, base)
        self.corpus = Corpus(self.cards, self.facts)
        self.arm = make_arm("hsr", self.corpus, seed=0)

    def answer(self, query: dict) -> dict:
        """Call frozen HSR. query must include 'text'. Optional structured cues allowed."""
        assert "text" in query
        # Never accept gold/kind fields
        clean = {k: v for k, v in query.items() if k not in {"gold", "kind", "gold_answer", "situation_id"}}
        return self.arm.answer(clean)

    def gazetteer(self) -> list:
        """Entity aliases mined from facts for the mapper (not gold)."""
        out = []
        seen = set()
        for f in self.facts:
            for text, typ in (
                (f["value"], "value"),
                (f["slot"].removeprefix("author of "), "work")
                if f["slot"].startswith("author of ")
                else (None, None),
            ):
                if not text:
                    continue
                key = norm(text)
                if len(key) < 3 or key in seen:
                    continue
                seen.add(key)
                out.append({"id": f"g_{len(out)}", "alias": str(text), "type": typ or "entity"})
            if f["slot"].startswith("author of "):
                a = f["value"]
                key = norm(a)
                if key not in seen and len(key) >= 3:
                    seen.add(key)
                    out.append({"id": f"g_{len(out)}", "alias": a, "type": "person"})
            if f["slot"].startswith("capital of "):
                place = f["slot"].removeprefix("capital of ")
                for text, typ in ((place, "place"), (f["value"], "place")):
                    key = norm(text)
                    if key not in seen and len(key) >= 3:
                        seen.add(key)
                        out.append({"id": f"g_{len(out)}", "alias": text, "type": typ})
            if f["slot"].startswith("definition of "):
                lemma = f["slot"].removeprefix("definition of ")
                key = norm(lemma)
                if key not in seen:
                    seen.add(key)
                    out.append({"id": f"g_{len(out)}", "alias": lemma, "type": "term"})
        # sort aliases longest-first for mapper
        out.sort(key=lambda e: -len(e["alias"]))
        return out
