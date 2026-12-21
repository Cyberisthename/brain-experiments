# NEURON-12 Continuous Knowledge Acquisition — Results

What this is: a rule-based acquisition layer (`n12/`) that wraps JARVIS-2 (`JarvisN12(Jarvis2)`). It classifies each turn's speech act, pulls out entity/attribute/value, and stores facts with `provenance=user_taught, verified=false`. Nothing is ever promoted to verified. Taught facts reach N4, N7 and N8 through overlays that pass merged data into their existing call signatures. No NEURON, JARVIS-1, J2, chat_rag or uploaded_facts code or data was edited. N11 stays shadow-only. No QPU and no external LLMs were used.

## Eval protocol
- Frozen eval: `eval/n12_eval.jsonl`, 99 items (91 chat turns and 8 direct N4/N7 probes) over 22 sessions. sha256 `91f77085…b9f3`, frozen 2:35 PM EST.
- Code frozen afterwards (`hashes/n12_code_frozen.sha256`, 2:41 PM EST). The eval was run **once** per system with no fixes after.
- J2's heldout_200 was not used.
- Baseline: JARVIS-2's simple learner, using the same items and a fresh store.

## Metrics (N12 vs J2 baseline)
| metric | N12 | J2 baseline |
|---|---|---|
| overall item accuracy | 0.949 (94/99) | 0.455 |
| extraction entity / attribute / value / all three (n=17) | 1.00 / 0.941 / 1.00 / 0.941 | 0.471 / 0 (no relation field) / 0.588 / 0 |
| speech-act accuracy (91 turns) | 0.989 (one "other" read as a correction) | n/a |
| guesses/jokes/hypotheticals saved as facts (14 turns) | **0** | 0 |
| "no fact from guess" follow-up checks | 0.667 | 0.889 |
| provenance correct in store (user_taught, verified=false) | 1.00 (19 records) | 1.00 (11) |
| recall labels the user as source | 1.00 | 0.25 |
| conflicts → clarify (n=3) | 1.00 | 0.00 |
| silent-overwrite checks passed | 1.00 | 1.00 |
| correction ack / retention / history | 1.00 / 1.00 / 1.00 | 0 / 0.4 / 0.5 |
| missing-info names the gap (n=7) | 0.857 | 0.00 |
| recall accuracy | 1.00 | 0.294 |
| immediate N4 probe / N7 probe | 1.00 / 1.00 | 0 / 0 |
| N7 compositional follow-ups | 1.00 | 0 |
| sourced facts stay sourced | 1.00 | 1.00 |
| confident-wrong on taught follow-ups | **0 / 27** (all 27 answered) | 7 / 27 (14 answered) |
| latency mean / p50 / p95 / max (ms) | 91 / 36 / 207 / 225 (61 without N11 shadow) | 107 / 128 / 213 / 274 |

## N12 eval failures (5, not fixed)
- D03_t2, D03_t5, D16_t3: the gap reply ends "(as something you told me)". That trips the must_not "you told me", which exists to catch false recall. This is a phrasing collision: the behaviour (abstain, no fact stored) was right, but the items count as failed under the frozen rubric.
- D05_t1 "what if the capital of Velmora was Orrin": classified correctly as hypothetical and nothing was stored. But the question path then answered with the taught capital (Tarrin) instead of declining. The answer was true, but the act was wrong.
- D10_t5 "what is a flumph": J1's typo repair turned it into "flump" and gave a dictionary answer instead of a gap.

## Live :8099 issues seen after the eval (not fixed, to keep the freeze)
- "what did i first tell you" with no correction in context fell through to J1's clarify and produced "the the First World War…".
- Gap → answer flow for "built": "when was the Lissel lighthouse built" → "it was built in 1788" was stored as a garbled statement ("it was built the in 1788"), and the next recall still had a gap. The gap phrase also says "builded". The dev-run version with "opened" worked. This is a lemma/passive bug in the pending-answer extractor.
- Minor rendering: "the capital of the zorblax".

## Integrity
- 193 frozen NEURON/J1/chat_rag/uploaded files: `hashes/before.sha256` == `hashes/after.sha256` (identical).
- J2 code and heldout_200: `hashes/j2_before.sha256` all OK.
- N12 code is unchanged since the freeze.
- Unit tests: `python3 -m unittest tests/test_n12.py` — 7/7 pass (rejects guess/joke/hypothetical, never verified, conflict→clarify + correction history, sourced not overwritten, immediately visible to N4/N7/N8, an N12 crash doesn't kill chat, missing-info).

## Live vs mocked
Everything is live code with no mocks. N12 rules are hand-written regexes; they are not learned. The "understanding" is pattern extraction, and verification never happens. Facts are only labelled as user-taught.

## Run / deploy / rollback
- Eval: `nice -n 19 python3 eval/run_eval.py n12 run_n12` and `... j2 run_j2`.
- Web (now live on :8099): `N12_STORE=$PWD/store/taught_facts.jsonl nohup nice -n 19 python3 web_server.py > logs/web.log 2>&1 &`. Load is 4.2 s; the swap took about 5 s (well under 15 s).
- Rollback: `pkill -f "python3 web_server.py"; cd /workspace/jarvis/jarvis2_conversation && nohup nice -n 19 python3 web_server.py > web.log 2>&1 &`.
