"""Context Integrator — attach prior turns and retrieved cards (no reasoning)."""
from __future__ import annotations
import math
import re
from collections import Counter
from typing import List


def _tokens(s: str):
    return re.findall(r"[a-z0-9_]+", (s or "").lower())


class CardIndex:
    """Lightweight lexical retriever over local knowledge cards."""

    def __init__(self, cards: list):
        self.cards = list(cards)
        self.card_tokens = {c["id"]: Counter(_tokens(c["text"])) for c in self.cards}
        self.df = Counter(t for co in self.card_tokens.values() for t in co)

    def retrieve(self, query: str, k: int = 8) -> List[dict]:
        ts = _tokens(query)
        if not ts:
            return []
        scores = {}
        n = len(self.cards)
        for cid, co in self.card_tokens.items():
            scores[cid] = sum(
                (1 + math.log((1 + n) / (1 + self.df[t]))) * min(co[t], 1) for t in ts if t in co
            )
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        byid = {c["id"]: c for c in self.cards}
        out = []
        for cid in ranked:
            if scores[cid] <= 0:
                continue
            c = byid[cid]
            out.append(
                {
                    "id": cid,
                    "text": c["text"],
                    "score": scores[cid],
                    "source_kind": "retrieved_card",
                }
            )
        return out


def integrate_context(
    raw: str,
    context_turns: list | None,
    card_index: CardIndex,
    extractions: list,
) -> dict:
    ctx = list(context_turns or [])
    # expand retrieval query with context text
    q = raw
    if ctx:
        q = " ".join(t.get("text", "") for t in ctx) + " " + raw
    # also add mention strings
    ments = " ".join(e["text"] for e in extractions if e["kind"] == "mention")
    if ments:
        q = q + " " + ments
    retrieved = card_index.retrieve(q, k=10)
    known_from_context = []
    for i, turn in enumerate(ctx):
        known_from_context.append(
            {
                "claim_id": f"ctx_{i}",
                "statement": turn.get("text", ""),
                "source_kind": "prior_turn",
                "source_id": f"turn_{i}",
                "role": turn.get("role", "user"),
            }
        )
    stated = [
        {
            "claim_id": "utt_0",
            "statement": raw,
            "source_kind": "user_utterance",
            "source_id": "raw_input",
        }
    ]
    return {
        "known_from_context": known_from_context,
        "stated_in_utterance": stated,
        "retrieved": retrieved,
    }
