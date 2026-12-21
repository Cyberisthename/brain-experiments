"""Semantic Mapper — extraction only (mentions, types, surface predicates)."""
from __future__ import annotations
import re
from typing import List
from .normalize import norm_text, strip_article
from .schema import Extraction


PREDICATE_PATTERNS = [
    (re.compile(r"\bwho wrote\b", re.I), "wrote"),
    (re.compile(r"\bwritten by\b", re.I), "authored_by"),
    (re.compile(r"\bauthor of\b", re.I), "author_of"),
    (re.compile(r"\bcapital of\b", re.I), "capital_of"),
    (re.compile(r"\binvented\b", re.I), "invented"),
    (re.compile(r"\bceo of\b", re.I), "ceo_of"),
    (re.compile(r"\bbegan\b|\bstarted\b|\bbegin\b", re.I), "began"),
    (re.compile(r"\bdid not beat\b|\bdidn't beat\b", re.I), "did_not_beat"),
    (re.compile(r"\bflows into\b", re.I), "flows_into"),
    (re.compile(r"\blower than\b", re.I), "lower_than"),
    (re.compile(r"\bhigher than\b|\bmore accurate than\b", re.I), "higher_than"),
    (re.compile(r"\bboth\b", re.I), "both"),
    (re.compile(r"\bbefore\b", re.I), "before"),
    (re.compile(r"\bafter\b", re.I), "after"),
]

CONSTRAINT_CUES = re.compile(
    r"\b(only|not|before|after|both|must|don't mean|do not|did not|not the|not a)\b",
    re.I,
)

TYPE_HINTS = {
    "person": re.compile(
        r"\b(who wrote|who invented|who is|author|ceo)\b", re.I
    ),
    "place": re.compile(r"\b(capital of|city|country)\b", re.I),
    "work": re.compile(r"\b(novel|book|wrote|author of|history of)\b", re.I),
    "term": re.compile(r"\b(what does|define|meaning)\b", re.I),
    "metric": re.compile(r"\b(rate|score|kappa|accuracy|confident-wrong)\b", re.I),
}


def _find_span(raw: str, needle: str):
    i = raw.lower().find(needle.lower())
    if i < 0:
        return None
    return [i, i + len(needle)]


def map_semantics(raw: str, gazetteer: list | None = None) -> List[dict]:
    """Return extractions[] only. Does not resolve entities into an SM interpretation."""
    out: List[Extraction] = []
    raw = raw or ""
    # surface predicates
    for cre, pred in PREDICATE_PATTERNS:
        m = cre.search(raw)
        if m:
            out.append(
                Extraction(
                    kind="predicate_surface",
                    text=m.group(0),
                    span=[m.start(), m.end()],
                    attrs={"predicate": pred},
                )
            )
    for m in CONSTRAINT_CUES.finditer(raw):
        out.append(
            Extraction(
                kind="constraint_cue",
                text=m.group(0),
                span=[m.start(), m.end()],
                attrs={"cue": norm_text(m.group(0))},
            )
        )
    # numeric / year literals
    for m in re.finditer(r"\b\d{3,4}(?:\.\d+)?\b|\b0\.\d+\b", raw):
        out.append(
            Extraction(kind="literal", text=m.group(0), span=[m.start(), m.end()], type_hint="number")
        )
    # gazetteer mentions (from knowledge cards — not gold)
    seen = set()
    for entry in gazetteer or []:
        alias = entry.get("alias") or entry.get("text")
        if not alias or len(alias) < 3:
            continue
        # word-boundary-ish search
        pat = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.I)
        m = pat.search(raw)
        if not m:
            continue
        key = norm_text(alias)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            Extraction(
                kind="mention",
                text=m.group(0),
                span=[m.start(), m.end()],
                type_hint=entry.get("type"),
                attrs={"alias_norm": key, "entity_hint": entry.get("id")},
            )
        )
    # quoted or Capitalized multi-word titles inside the utterance
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", raw):
        key = norm_text(m.group(1))
        if key in seen:
            continue
        seen.add(key)
        out.append(
            Extraction(
                kind="mention",
                text=m.group(1),
                span=[m.start(), m.end()],
                type_hint="proper_name",
            )
        )
    # definition target lemma
    m = re.search(
        r"what does ([a-zA-Z][a-zA-Z\- ]{1,40}?) mean|define ([a-zA-Z][a-zA-Z\- ]{1,40}?)(?:\?|$)|meaning of ([a-zA-Z][a-zA-Z\- ]{1,40}?)",
        raw,
        re.I,
    )
    if m:
        lemma = next(g for g in m.groups() if g)
        out.append(
            Extraction(
                kind="mention",
                text=lemma.strip(),
                span=_find_span(raw, lemma.strip()),
                type_hint="term",
                attrs={"role": "define_target"},
            )
        )
    return [e.to_dict() for e in out]


def rewrite_query_from_extractions(raw: str, extractions: list) -> str:
    """A2 rewritten query: original + keyword/type/predicate list."""
    preds = [e["attrs"]["predicate"] for e in extractions if e["kind"] == "predicate_surface"]
    ments = [e["text"] for e in extractions if e["kind"] == "mention"]
    types = [e.get("type_hint") for e in extractions if e.get("type_hint")]
    parts = [raw.strip()]
    if ments:
        parts.append("keywords: " + ", ".join(dict.fromkeys(ments)))
    if preds:
        parts.append("predicates: " + ", ".join(dict.fromkeys(preds)))
    if types:
        parts.append("types: " + ", ".join(dict.fromkeys(t for t in types if t)))
    return " | ".join(parts)
