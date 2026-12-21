#!/usr/bin/env python3
"""Optional bridge to /workspace/brain_adapter_pkg/memory (BM25 pickle).

Use when the adapter pack is present; otherwise fall back to local out/index.json.
"""
from __future__ import annotations
from pathlib import Path
import sys

ADAPTER_MEM = Path("/workspace/brain_adapter_pkg/memory")


def try_adapter_search(query: str, k: int = 5):
    if not (ADAPTER_MEM / "bm25.pkl").exists():
        return None
    sys.path.insert(0, str(ADAPTER_MEM.parent))
    from memory.retrieve import BrainMemory
    mem = BrainMemory(ADAPTER_MEM / "bm25.pkl")
    return mem.search(query, k=k)
