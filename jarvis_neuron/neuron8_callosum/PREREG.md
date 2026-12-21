# Locked NEURON-8 protocol
Lock before implementation/scoring. No tuning after scores. Reuse all 31 corrected N7 questions, with conflict_probe and uncertain_probe tasks converted to direct (prevent answer leakage from those task labels); gold unchanged. Structured task/slot cues remain and distractor_join is explicitly signaled, a limitation. Source text/fact extraction remains N7's frozen inventory. Exclude other benchmarks.

## Partition and roles
Deterministic card-number parity: odd source line -> HSR store A; even -> retrieval/boundary store B. Entire cards remain intact. Audit source support spans, stores, duplicate slot/value support and whether HSR A has sufficient dependencies; report both straddling and all-B items. No gold enters module inputs. Retrieval only matches named slots/work titles or, on repair, an author bridge. It cannot calculate, count, intersect or answer multihop. HSR only sees A plus actual received evidence, never the global corpus. Boundaries inspect own B plus received evidence/dependency slots, detect contradictory values, weak-only support, missing named dependencies and missing author bridges, and veto explicitly unlicensed joins; they cannot invent evidence.

## Arms
independent: isolated HSR(A), retrieval direct(B), boundary direct(B); naive combine prefers HSR answer then B direct, but abstains on disagreement or isolated B unsafe direct. No derivations from merging outputs; no communication. Local HSR abstention is not a global veto.
pipeline: initial retrieval exact-query matches from B, at most two deduplicated facts, into HSR(A); proposal to boundary; boundary veto only, no missing-dependency repair.
callosum: same initial retrieval and HSR; boundary sends one challenge (veto or missing dependencies); at most one repair request and response from retrieval, HSR revised once, final boundary veto. Initial+repair evidence max FOUR atomic facts per question, no whole-card/corpus dumps. At most SIX control messages per question (proposal, challenge broadcast to HSR and retrieval, repair request if separate, revised proposal, final veto). Log actual packets and serialized UTF-8 bytes, including proposals/requests/challenges; no silent fact payloads. A local store is free computation, not communication.
broken_bus: identical to callosum but each evidence transmission is replaced by a uniform random B fact (misroute), and each challenge's content is replaced by a challenge for an unrelated empty request (dropped semantics). Seeds 0..7 only. Same capacity and one-revision ceiling; boundary final safety check remains intact.
full_info: unchanged N7 HSR gets union A+B without bus, no structured routing; unlimited-memory reference. Sharing input bytes reported separately from intermodule packets (zero bus).

## Evaluation
Accuracy includes correct abstentions; coverage=answered/all; answerable coverage=answered answerable/answerable; confident-wrong=wrong answers with confidence >=0.5 divided by all answered, undefined if none. Also report all wrong/answered. Abstention quality=abstention fraction on conflict+missing+uncertain. Per arm/all and each slice include latency ms/question, actual packets and bytes/question, evidence count; broken summary arithmetic mean of seed metrics (undefined ignored and flagged). Primary slice compose+multihop. Numeric tolerance 1e-6, case/space normalized text.

## Decision rule (all required)
1 callosum primary accuracy strictly > independent.
2 primary CWR <= independent; if independent undefined, require increased accuracy, callosum CWR=0 and non-worse conflict/missing/uncertain abstention (vs independent).
3 primary accuracy > broken_bus seed mean.
4 conflict+missing+uncertain abstention quality >= pipeline.
5 direct accuracy >= full_info minus .10 and CWR <= full_info (undefined not counted as improvement).
Otherwise NOT SUPPORTED. FALSIFIED if primary CWR clearly rises (> independent when defined), or ties broken mean while not beating independent. pipeline comparison secondary; full_info is not a primary opponent. A tie with pipeline means no evidence for challenge-back beyond one-way sharing.

## Integrity, speed, interpretation
Freeze dataset, partition, settings, copied helper and implementation hashes BEFORE first scoring. Source N4 and N7 read-only hash before/after incl existing bytecode; PYTHONDONTWRITEBYTECODE=1. CPU nice19, BLAS/OMP threads1. Deterministic arms once, broken seeds0..7. Keep invalidated runs if gold bugs discovered; only documented gold amendment allowed, no strategy retune. Report templating, N7 reuse, non-independent human grading, imposed bandwidth/partition, programmed roles, weak causal external validity, no live JARVIS default change, no production promotion. Strongest supported inference is information transfer under imposed isolation; challenge superiority must be demonstrated separately.
