"""Production CAD hybrid snapshot (NOT an arm). Read-only; does not change defaults."""
from __future__ import annotations
import re
import sys
from pathlib import Path
from typing import Optional

CHAT = Path("/workspace/jarvis/chat_rag")
if str(CHAT) not in sys.path:
    sys.path.insert(0, str(CHAT))


def _extract_answer(r: dict) -> Optional[str]:
    if not isinstance(r, dict):
        return str(r).strip() if r else None
    # Prefer extractive span for factual scoring when present
    ext = r.get("extractive") or {}
    if isinstance(ext, dict):
        span = ext.get("span") or ext.get("sentence")
        if span and str(span).strip() and not str(span).startswith("["):
            # strip DICT formatting lines
            lines = [ln for ln in str(span).splitlines() if ln.strip() and not ln.startswith("[")]
            if lines:
                # take first definition-ish line
                s = lines[0]
                s = re.sub(r"^\d+\.\s*\([^)]+\)\s*", "", s).strip()
                if s:
                    return s
    for key in ("display", "generation", "answer", "text", "continuation"):
        v = r.get(key)
        if v and str(v).strip():
            s = str(v).strip()
            # hybrid display may include labels
            s = re.sub(r"^\[(?:HYBRID|CAD|EXT|GEN)[^\]]*\]\s*", "", s, flags=re.I).strip()
            if s and s not in {"[DICT] miss", "[no answer]"}:
                return s.split("\n")[0].strip()
    return None


class CADHybridSnapshot:
    def __init__(self):
        self.model = None
        self.tok = None
        self.retriever = None
        self.info = None
        self._loaded = False
        self._answer_one_mode = None

    def load(self):
        if self._loaded:
            return
        from model_io import load_medium
        from chat import build_retriever
        from answer_modes import answer_one_mode

        self._answer_one_mode = answer_one_mode
        self.model, self.tok, self.info = load_medium()
        self.retriever = build_retriever(k=3, max_chars=900, retrieval="routed")
        self._loaded = True

    def answer(self, question: str, context_turns: Optional[list] = None) -> dict:
        self.load()
        q = question
        if context_turns:
            ctx = " ".join(t.get("text", "") for t in context_turns)
            q = ctx + "\n" + question
        r = self._answer_one_mode(
            self.model,
            self.tok,
            self.retriever,
            q,
            mode="cad_hybrid",
            max_new=32,
            temperature=0.0,
        )
        ans = _extract_answer(r)
        return {
            "answer": ans,
            "confidence": 0.6 if ans else 0.0,
            "raw": {
                "mode": r.get("mode") if isinstance(r, dict) else None,
                "display": (r.get("display") if isinstance(r, dict) else None),
                "generation": (r.get("generation") if isinstance(r, dict) else None),
                "extractive": (r.get("extractive") if isinstance(r, dict) else None),
            },
        }
