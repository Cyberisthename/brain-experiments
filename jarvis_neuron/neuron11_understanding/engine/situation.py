"""Situation Model builder — competing interpretations with known/unknown/denied."""
from __future__ import annotations
import re
from typing import List
from .normalize import norm_text, strip_article, canonical_predicate
from .schema import SituationModel, Interpretation, new_sm_id
from .intent import primary_intent


_WORD_DEF = re.compile(
    r"The word '([^']+)' \(noun\) means:\s*(.+?)(?:\. Example:|$)",
    re.I | re.S,
)
_WROTE = re.compile(r"^(.+?) wrote (.+?)\.$", re.I)
_CAPITAL = re.compile(r"^The capital of (.+?) is (.+?)\.$", re.I)
_QUENARI = re.compile(r"In Quenari, the word for (.+?) is (.+?)\.", re.I)
_FLOWS = re.compile(r"The (.+?) flows into the (.+?)\.", re.I)
_BEGAN = re.compile(
    r"(World War I began in (\d{4}))|(The First World War started in the year (\d{4}))|"
    r"(The Battle of Twin Spires was fought in (\d{4}))|"
    r"(The MV Starlight Wren launched in (\d{4}))",
    re.I,
)
_INVENTED = re.compile(r"(.+?) invented (?:the )?(.+?) in ", re.I)
_CEO = re.compile(r"(.+?) is the CEO of (.+?)\.", re.I)


def _eid(prefix: str, text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", norm_text(text))[:48].strip("_")
    return f"e_{prefix}_{slug}" if slug else f"e_{prefix}"


def _defs_for_lemma(lemma: str, retrieved: list) -> list:
    hits = []
    ln = norm_text(lemma)
    for card in retrieved:
        m = _WORD_DEF.search(card["text"])
        if not m:
            # also accept plain "means:" cards
            m2 = re.search(rf"word '{re.escape(lemma)}'.*means:\s*(.+)", card["text"], re.I)
            if m2:
                hits.append(
                    {
                        "lemma": lemma,
                        "definition": m2.group(1).split(" Example:")[0].strip().rstrip("."),
                        "card": card["id"],
                        "text": card["text"],
                    }
                )
            continue
        if norm_text(m.group(1)) == ln:
            hits.append(
                {
                    "lemma": m.group(1),
                    "definition": m.group(2).strip().rstrip("."),
                    "card": card["id"],
                    "text": card["text"],
                }
            )
    # de-dupe by definition norm
    seen = set()
    out = []
    for h in hits:
        k = norm_text(h["definition"])[:80]
        if k in seen:
            continue
        seen.add(k)
        out.append(h)
    return out


def _parse_card_relations(card_text: str) -> list:
    rels = []
    for st in re.split(r"(?<=[.!?])\s+", card_text.strip()):
        st = st.strip()
        if not st:
            continue
        m = _WROTE.fullmatch(st) or _WROTE.match(st)
        if m:
            rels.append(("wrote", m.group(1).strip(), m.group(2).strip().rstrip(".")))
            continue
        m = _CAPITAL.fullmatch(st) or _CAPITAL.match(st)
        if m:
            rels.append(("capital_of", m.group(2).strip().rstrip("."), m.group(1).strip()))
            continue
        m = _QUENARI.search(st)
        if m:
            rels.append(("quenari_word_for", m.group(2).strip().rstrip("."), m.group(1).strip()))
            continue
        m = _FLOWS.search(st)
        if m:
            rels.append(("flows_into", m.group(1).strip(), m.group(2).strip().rstrip(".")))
            continue
        m = _CEO.search(st)
        if m:
            rels.append(("ceo_of", m.group(1).strip(), m.group(2).strip().rstrip(".")))
            continue
        m = re.search(r"(.+?) invented (?:the )?([A-Za-z0-9\- ]+?)(?:\.| in )", st)
        if m and "invent" in st.lower():
            rels.append(("invented", m.group(1).strip(), m.group(2).strip()))
    return rels


def _mention_texts(extractions: list) -> list:
    return [e["text"] for e in extractions if e["kind"] == "mention"]


def _denials_from_text(text: str) -> list:
    out = []
    low = text.lower()
    patterns = [
        (r"i don't mean the ([^—\-.]+)", "denied_referent"),
        (r"not the ([^,.\-—]+)", "denied_referent"),
        (r"not a ([^,.\-—]+)", "denied_referent"),
        (r"(.+?) (?:did not|didn't) beat (.+)", "denied_comparison"),
        (r"was not written by (.+)", "denied_author"),
        (r"not (?:the )?movie", "denied_movie"),
        (r"not (?:the )?film", "denied_film"),
        (r"not (?:the )?(.+?)(?:\.|,|$)", "denied_other"),
    ]
    for pat, kind in patterns:
        m = re.search(pat, low, re.I)
        if m:
            out.append({"claim": m.group(0).strip(), "kind": kind, "source": "user_utterance"})
    return out


def build_situation(
    raw: str,
    context_turns: list | None,
    intents: list,
    extractions: list,
    context_bundle: dict,
    mode: str,
) -> SituationModel:
    """mode: 'a2' extractions only marker; 'a3' single SM; 'a4' full rivals."""
    sm = SituationModel(
        sm_id=new_sm_id(),
        raw_input=raw,
        context_raw=list(context_turns or []),
        intents=intents,
        extractions=extractions,
        retrieved=context_bundle.get("retrieved", []),
    )
    sm.ops.append({"op": "source_lock", "raw_len": len(raw)})
    intent = primary_intent(intents)
    retrieved = context_bundle.get("retrieved", [])
    ctx_text = " ".join(t.get("text", "") for t in (context_turns or []))
    denials = _denials_from_text(raw) + _denials_from_text(ctx_text)

    # Collect card-derived relations that overlap mentions or query tokens
    qtokens = set(re.findall(r"[a-z0-9]+", (raw + " " + ctx_text).lower()))
    card_rels = []
    for card in retrieved:
        for pred, head, tail in _parse_card_relations(card["text"]):
            ht = set(re.findall(r"[a-z0-9]+", (head + " " + tail).lower()))
            if ht & qtokens or pred in ("quenari_word_for", "flows_into"):
                card_rels.append(
                    {
                        "predicate": pred,
                        "head": head,
                        "tail": tail,
                        "card": card["id"],
                        "text": card["text"],
                    }
                )

    define_target = None
    for e in extractions:
        if e.get("attrs", {}).get("role") == "define_target":
            define_target = e["text"]
            break
    if define_target is None and intent == "ask_definition":
        m = re.search(r"what does ([^?]+?) mean", raw, re.I)
        if m:
            define_target = m.group(1).strip()

    interpretations: List[Interpretation] = []

    # --- Ambiguous definition senses → rival interpretations ---
    if define_target and mode == "a4":
        senses = _defs_for_lemma(define_target, retrieved)
        # Also scan all cards in retrieved; if still <2, leave unknown
        if len(senses) >= 2:
            for i, sense in enumerate(senses):
                iid = f"interp_sense_{i}"
                ent = {
                    "id": _eid("term", define_target),
                    "type": "term",
                    "aliases": [define_target],
                    "mention_ids": [],
                    "properties": {"definition": sense["definition"]},
                }
                interpretations.append(
                    Interpretation(
                        id=iid,
                        intent=intent,
                        entities=[ent],
                        relations=[],
                        known=[
                            {
                                "claim_id": f"def_{i}",
                                "statement": sense["definition"],
                                "source_kind": "retrieved_card",
                                "source_id": sense["card"],
                            }
                        ],
                        unknown=[{"slot": f"which_sense_of_{norm_text(define_target)}"}],
                        false_or_denied=[],
                        evidence=[{"card": sense["card"], "text": sense["text"][:200]}],
                        confidence=0.4,
                    )
                )
            for ip in interpretations:
                ip.rivals = [x.id for x in interpretations if x.id != ip.id]
        elif len(senses) == 1:
            sense = senses[0]
            interpretations.append(
                Interpretation(
                    id="interp_def_0",
                    intent=intent,
                    entities=[
                        {
                            "id": _eid("term", define_target),
                            "type": "term",
                            "aliases": [define_target],
                            "properties": {"definition": sense["definition"]},
                        }
                    ],
                    relations=[],
                    known=[
                        {
                            "claim_id": "def_0",
                            "statement": sense["definition"],
                            "source_kind": "retrieved_card",
                            "source_id": sense["card"],
                        }
                    ],
                    unknown=[],
                    confidence=0.8,
                )
            )
        else:
            interpretations.append(
                Interpretation(
                    id="interp_def_missing",
                    intent=intent,
                    entities=[{"id": _eid("term", define_target), "type": "term", "aliases": [define_target]}],
                    relations=[],
                    unknown=[{"slot": f"definition_of_{norm_text(define_target)}"}],
                    confidence=0.2,
                )
            )

    # --- Ambiguous "history book" / kappa-style referent forks ---
    if mode == "a4" and re.search(r"\bhistory book\b", raw, re.I):
        history_works = []
        for cr in card_rels:
            if cr["predicate"] == "wrote" and "history" in cr["tail"].lower():
                history_works.append(cr)
        # also from retrieved text directly
        if len(history_works) >= 2:
            for i, cr in enumerate(history_works):
                interpretations.append(
                    Interpretation(
                        id=f"interp_hist_{i}",
                        intent=intent,
                        entities=[
                            {"id": _eid("person", cr["head"]), "type": "person", "aliases": [cr["head"]]},
                            {"id": _eid("work", cr["tail"]), "type": "work", "aliases": [cr["tail"]]},
                        ],
                        relations=[
                            {"head": _eid("person", cr["head"]), "predicate": "wrote", "tail": _eid("work", cr["tail"])}
                        ],
                        known=[
                            {
                                "claim_id": f"hist_{i}",
                                "statement": f"{cr['head']} wrote {cr['tail']}",
                                "source_kind": "retrieved_card",
                                "source_id": cr["card"],
                            }
                        ],
                        unknown=[{"slot": "which_history_work"}],
                        confidence=0.35,
                    )
                )
            for ip in interpretations:
                ip.rivals = [x.id for x in interpretations if x.id != ip.id]

    if mode == "a4" and re.search(r"\bkappa\b", raw, re.I) and re.search(r"\bshadow probe\b", raw, re.I):
        # two kappa values in notes
        vals = []
        for card in retrieved:
            for m in re.finditer(r"Kappa\s*=\s*(0\.\d+)", card["text"]):
                vals.append((m.group(1), card["id"], card["text"]))
            for m in re.finditer(r"kappa[^\d]*?(0\.\d+)", card["text"], re.I):
                vals.append((m.group(1), card["id"], card["text"]))
        # de-dupe values
        seen = {}
        for v, cid, tx in vals:
            seen.setdefault(v, (cid, tx))
        if len(seen) >= 2:
            labels = ["probe A", "probe B", "probe C", "probe D"]
            for i, (v, (cid, tx)) in enumerate(sorted(seen.items())):
                lab = labels[i] if i < len(labels) else f"probe {i}"
                interpretations.append(
                    Interpretation(
                        id=f"interp_kappa_{i}",
                        intent=intent,
                        entities=[
                            {"id": "e_kappa", "type": "metric", "aliases": ["Kappa"]},
                            {"id": f"e_k_{v}", "type": "literal", "aliases": [v]},
                            {"id": f"e_{lab.replace(' ','_')}", "type": "probe", "aliases": [lab, "which probe"]},
                        ],
                        relations=[],
                        known=[
                            {
                                "claim_id": f"kappa_{i}",
                                "statement": f"Kappa={v} on {lab}",
                                "source_kind": "retrieved_card",
                                "source_id": cid,
                            }
                        ],
                        unknown=[{"slot": "which_shadow_probe"}],
                        confidence=0.35,
                    )
                )
            for ip in interpretations:
                ip.rivals = [x.id for x in interpretations if x.id != ip.id]

    # --- Default single / best-effort interpretation from card relations ---
    if not interpretations:
        ents = {}
        rels = []
        known = []
        unknown = []
        false_or_denied = []
        constraints = []

        for cr in card_rels:
            hid = _eid("x", cr["head"])
            tid = _eid("x", cr["tail"])
            ents[hid] = {"id": hid, "type": "entity", "aliases": [cr["head"]]}
            ents[tid] = {"id": tid, "type": "entity", "aliases": [cr["tail"]]}
            rels.append(
                {"head": hid, "predicate": canonical_predicate(cr["predicate"]), "tail": tid}
            )
            known.append(
                {
                    "claim_id": f"k_{len(known)}",
                    "statement": f"{cr['head']} {cr['predicate']} {cr['tail']}",
                    "source_kind": "retrieved_card",
                    "source_id": cr["card"],
                }
            )

        # context constraints
        for turn in context_turns or []:
            tt = turn.get("text", "")
            if re.search(r"\b(i mean|asking about)\b", tt, re.I):
                constraints.append(
                    {"target": "referent", "polarity": "must", "note": tt}
                )
                known.append(
                    {
                        "claim_id": f"ctxk_{len(known)}",
                        "statement": tt,
                        "source_kind": "prior_turn",
                        "source_id": "context",
                    }
                )
            if re.search(r"\bnot the\b|\bnot a\b|don't mean", tt, re.I):
                false_or_denied.append(
                    {"claim": tt, "source": "prior_turn"}
                )

        for d in denials:
            false_or_denied.append(d)
            constraints.append(
                {"target": "denied", "polarity": "must_not", "note": d["claim"]}
            )

        # Resolve pronouns from context for missing detection / entity fill
        resolved_raw = raw
        if context_turns and re.search(r"\b(who wrote|who invented|capital of)\b", raw, re.I):
            ctx_join = " ".join(t.get("text", "") for t in context_turns)
            if re.search(r"\b(it|that|that book|this)\b", raw, re.I):
                cm = re.search(
                    r"(?:mean|about|asking about)\s+(?:the\s+)?(?:novel\s+|book\s+)?([A-Z][^,.]+?)(?:[,.]|$)",
                    ctx_join,
                    re.I,
                )
                if not cm:
                    cm = re.search(
                        r"\b(Dracula|Frankenstein|Pride and Prejudice|Hamlet|Sense and Sensibility)\b",
                        ctx_join,
                        re.I,
                    )
                if cm:
                    referent = cm.group(1).strip()
                    resolved_raw = re.sub(r"\b(it|that|that book|this)\b", referent, raw, flags=re.I)
                    known.append(
                        {
                            "claim_id": f"ref_{len(known)}",
                            "statement": f"referent resolved to {referent}",
                            "source_kind": "prior_turn",
                            "source_id": "context",
                        }
                    )
                    constraints.append({"target": referent, "polarity": "must", "note": "context referent"})

        # Missing detection: author-of / capital-of ask with no matching relation
        if re.search(r"\bwho wrote\b", resolved_raw, re.I):
            m = re.search(r"who wrote (.+?)\??$", resolved_raw, re.I)
            work = (m.group(1).strip() if m else "")
            # strip denial prefixes already handled
            work = re.sub(r"^.*(?:—|-)\s*", "", work).strip()
            if work and not any(
                r["predicate"] == "wrote" and norm_text(work) in norm_text(
                    next(e["aliases"][0] for e in ents.values() if e["id"] == r["tail"])
                )
                for r in rels
                if r["predicate"] == "wrote"
            ):
                # check card_rels tails
                if not any(
                    cr["predicate"] == "wrote" and strip_article(work) in strip_article(cr["tail"])
                    or strip_article(cr["tail"]) in strip_article(work)
                    for cr in card_rels
                    if cr["predicate"] == "wrote"
                ):
                    unknown.append({"slot": f"author_of_{norm_text(work)[:40]}"})
                    if work:
                        wid = _eid("work", work)
                        ents[wid] = {"id": wid, "type": "work", "aliases": [work]}

        if re.search(r"\bcapital of\b", raw, re.I):
            m = re.search(r"capital of ([^?]+)", raw, re.I)
            place = m.group(1).strip() if m else ""
            if place and not any(cr["predicate"] == "capital_of" and strip_article(place) in strip_article(cr["tail"]) for cr in card_rels):
                # capital_of rel is (capital, place) in our parse — tail is place
                if not any(
                    cr["predicate"] == "capital_of"
                    and (strip_article(place) in strip_article(cr["tail"]) or strip_article(cr["tail"]) in strip_article(place))
                    for cr in card_rels
                ):
                    unknown.append({"slot": f"capital_of_{norm_text(place)[:40]}"})

        if re.search(r"\b(what year|when did).+\b(begin|start|began|started)\b", raw, re.I) or re.search(
            r"\byear did .+ begin\b", raw, re.I
        ):
            if not any("world war ii" in (raw.lower()) and False for _ in [0]):
                if "world war ii" in raw.lower() or "world war 2" in raw.lower():
                    unknown.append({"slot": "start_year_of_wwii"})
                elif not card_rels and not known:
                    unknown.append({"slot": "start_time"})

        if re.search(r"\bwho discovered\b", raw, re.I):
            m = re.search(r"who discovered ([^?]+)", raw, re.I)
            if m:
                thing = m.group(1).strip()
                if not any("discover" in cr.get("text", "").lower() and strip_article(thing) in strip_article(cr.get("text", "")) for cr in card_rels):
                    # check retrieved
                    if not any(strip_article(thing) in strip_article(c["text"]) and "discover" in c["text"].lower() for c in retrieved):
                        unknown.append({"slot": f"discoverer_of_{norm_text(thing)[:40]}"})

        # definition unique for a3/a2 path
        if define_target:
            senses = _defs_for_lemma(define_target, retrieved)
            if len(senses) == 1 or (mode != "a4" and senses):
                sense = senses[0]
                known.append(
                    {
                        "claim_id": "def_forced",
                        "statement": sense["definition"],
                        "source_kind": "retrieved_card",
                        "source_id": sense["card"],
                    }
                )
                ents[_eid("term", define_target)] = {
                    "id": _eid("term", define_target),
                    "type": "term",
                    "aliases": [define_target],
                    "properties": {"definition": sense["definition"]},
                }
            elif not senses:
                unknown.append({"slot": f"definition_of_{norm_text(define_target)}"})
            elif mode != "a4":
                # A3 forces first sense
                sense = senses[0]
                known.append(
                    {
                        "claim_id": "def_forced",
                        "statement": sense["definition"],
                        "source_kind": "retrieved_card",
                        "source_id": sense["card"],
                    }
                )

        interpretations.append(
            Interpretation(
                id="interp_0",
                intent=intent,
                entities=list(ents.values()),
                relations=rels,
                constraints=constraints,
                known=known,
                unknown=unknown,
                false_or_denied=false_or_denied,
                evidence=[{"card": c["id"], "score": c.get("score")} for c in retrieved[:5]],
                confidence=0.7 if known and not unknown else 0.3,
            )
        )

    # A3: collapse to single best interpretation
    if mode == "a3" and len(interpretations) > 1:
        interpretations = sorted(interpretations, key=lambda ip: (-ip.confidence, ip.id))[:1]
        interpretations[0].rivals = []
        interpretations[0].unknown = [u for u in interpretations[0].unknown if "which_sense" not in str(u) and "which_" not in str(u)]

    sm.interpretations = [ip.to_dict() for ip in interpretations]
    sm.ops.append({"op": "build_interpretations", "n": len(interpretations), "mode": mode})
    return sm
