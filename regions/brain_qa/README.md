# brain_qa

Local extractive Q&A over flybrain experiment markdown (`RESULTS*`, `PREREG*`, `ANALYSIS*`, `SOURCES.md`).

```bash
cd regions/brain_qa
python3 index_corpus.py
python3 ask.py "what was real vs shuffled myelin NARMA?"
python3 eval_qa.py
```

Default answers are **extractive** (BM25 + quotes + pulled numbers). No generative hallucination of stats.

Optional: if `/workspace/brain_adapter_pkg/memory` exists, `memory_bridge.py` can search that pack too (same corpus family). See `PLUG_IN.md` to attach a stronger generator later.
