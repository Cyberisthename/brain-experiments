# N12 interfaces (no NEURON code edited)
- Store: `n12/store.py` Store, an append-only JSONL file (env N12_STORE). Each record has entity, attribute, value, statement, provenance=user_taught, verified=false, status, history[], corrected.
- N7: `N7Overlay` builds a new Corpus from cards+taught and facts+taught (card "n12:<id>"). It keeps the same `answer(query)` and `retrieve_cards` signature.
- N8: `copy.copy(N8Comm)` with a merged `.facts`. The call is still `answer('callosum', q, A, B)`.
- N4: `N4Overlay.ask(q)` is ShadowEAuto over the base views plus a markdown-table view of the taught facts.
- Live: `JarvisN12(Jarvis2)` rebuilds the overlays after every store write (`_refresh`, ~185 ms). Every N12 step is wrapped in try/except so that a failure falls back to plain JARVIS-2.
