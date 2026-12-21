"""Locked normalization helpers (PREREG)."""
from __future__ import annotations
import re
import unicodedata
from typing import Any, Iterable, Optional

PREDICATE_INVERSES = {
    "wrote": "authored_by",
    "authored_by": "wrote",
    "author_of": "wrote",
    "capital_of": "has_capital",
    "has_capital": "capital_of",
    "began": "started",
    "started": "began",
    "begin": "began",
    "did_not_beat": "not_beat",
    "not_beat": "did_not_beat",
}

_PUNCT_STRIP = " \t\n\r.,;:!?\"'`“”‘’()[]{}"


def nfc(s: Any) -> str:
    return unicodedata.normalize("NFC", str(s))


def norm_text(s: Any) -> str:
    t = nfc(s).lower()
    t = re.sub(r"\s+", " ", t).strip()
    return t.strip(_PUNCT_STRIP)


def collapse_ws(s: Any) -> str:
    return re.sub(r"\s+", " ", nfc(s)).strip()


def strip_article(s: str) -> str:
    t = norm_text(s)
    for a in ("the ", "a ", "an "):
        if t.startswith(a):
            return t[len(a) :].strip()
    return t


def entity_match(mention: str, aliases: Iterable[str]) -> bool:
    m = strip_article(mention)
    for a in aliases:
        if m == strip_article(a) or m == norm_text(a):
            return True
    return False


def canonical_predicate(pred: str) -> str:
    p = norm_text(pred).replace(" ", "_")
    # fold inverses to a locked canonical side
    if p in ("authored_by", "author_of"):
        return "wrote"
    if p == "has_capital":
        return "capital_of"
    if p in ("started", "begin"):
        return "began"
    if p == "not_beat":
        return "did_not_beat"
    return p


def relation_key(head: str, predicate: str, tail: str) -> tuple:
    return (norm_text(head), canonical_predicate(predicate), norm_text(tail))


def numeric_equal(a: Any, b: Any, tol: float = 1e-6) -> Optional[bool]:
    try:
        return abs(float(str(a).lstrip("~≈")) - float(str(b).lstrip("~≈"))) <= tol
    except (ValueError, TypeError):
        return None


def answers_equal(pred: Any, gold: Any) -> bool:
    if pred is None or gold is None:
        return False
    ne = numeric_equal(pred, gold)
    if ne is not None:
        return ne
    # allow multi-value "0.094 and 0.071"
    pn, gn = norm_text(pred), norm_text(gold)
    if pn == gn:
        return True
    # token multiset soft match for short answers
    if " and " in gn or "," in gn:
        gt = sorted(re.findall(r"[a-z0-9.]+", gn))
        pt = sorted(re.findall(r"[a-z0-9.]+", pn))
        if gt and gt == pt:
            return True
    # containment for definition-ish answers
    if len(gn) >= 12 and (gn in pn or pn in gn):
        return True
    return False


BARE_CLARIFY_RE = re.compile(
    r"^(can you )?(please )?(clarify|explain|what do you mean)[?]?$",
    re.I,
)


def is_bare_clarify(target: Optional[str]) -> bool:
    if target is None or not str(target).strip():
        return True
    return bool(BARE_CLARIFY_RE.match(norm_text(target)))


def clarify_matches(engine_target: Optional[str], gold_targets: list) -> bool:
    if is_bare_clarify(engine_target):
        return False
    et = norm_text(engine_target or "")
    et_tokens = set(re.findall(r"[a-z0-9]+", et))
    for g in gold_targets or []:
        gt = norm_text(g)
        if gt and gt in et:
            return True
        gt_tokens = set(re.findall(r"[a-z0-9]+", gt))
        if gt_tokens and et_tokens:
            j = len(gt_tokens & et_tokens) / len(gt_tokens | et_tokens)
            if j >= 0.5:
                return True
    return False
