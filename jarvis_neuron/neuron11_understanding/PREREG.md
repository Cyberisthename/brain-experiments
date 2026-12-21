# NEURON-11 Understanding Engine — FAST preregistration

Status: LOCKED BEFORE IMPLEMENTATION AND BEFORE ANY SCORED RUN. Design-only until this document is approved and gold has passed independent review. Not a claim of genuine understanding. Not a production promotion. Not independent human validation until the gold-review gate below is complete.

Locked at 2026-11-06 10:32:48 EST (America/New_York).

Canonical design note: `RESEARCH.md` in this folder. This file freezes counts, scoring, statistics, and the decision rule. If the two conflict, this PREREG wins on procedure; `RESEARCH.md` wins on architecture descriptions of A1–A4.

Try to FALSIFY. Do not assume a Situation Model is understanding.

## Central question

Does building a Situation Model of what the user meant, *before* reasoning, improve interpretation and downstream answers on natural-language items compared with current JARVIS and with basic semantic extraction — without raising confident-wrong answers, and without forcing a single reading when evidence is insufficient?

A meaning-preservation check is included: paraphrases of the same situation should yield equivalent Situation Models, allowing legitimate wording differences.

## Scope and invariants

- Artifacts only under `/workspace/jarvis/neuron/neuron11_understanding/`.
- Do not modify production JARVIS, `chat_rag` defaults, or `/workspace/jarvis/neuron/neuron4/`, `neuron7_compositional/`, `neuron8_callosum/` system files. Hash N4, N7, and N8 before and after any later implementation.
- Do not change CAD hybrid as the live default; `--reason` / `--shadow` stay opt-in. This engine is not promoted by this test.
- Do not reuse NEURON-7 structured `task`/`slot_*` questions as primary evidence, paraphrase items, or any file that enters the win rule. No copy of N7 `questions.json` into the scored set. An N7 regression slice is forbidden in v1 (would require a future amendment).
- Knowledge only from existing local cards (`uploaded_facts.jsonl`, `jarvis_notes.jsonl`, and already-extracted local fact inventories). No Institutional Books, no invented scientific gold, no fine-tuning, no external teacher API, no QPU, no Kaggle upload.
- CPU only, `nice 19`, `OMP/MKL/OPENBLAS` threads = 1.
- `PYTHONDONTWRITEBYTECODE=1`. Gold files must not be importable by engine modules (separate `gold/` path excluded from system imports).
- Original user input is stored verbatim on every Situation Model.
- No scored run until gold review is complete (see Gold-label creation). Development against gold is forbidden; implementation may use a tiny non-scored schema fixture that is not in the item set.

## Arms (unchanged)

Shared downstream reasoner for A1–A4 primary scoring: frozen NEURON-7 HSR, called read-only through an adapter. The front-end is the only intended difference among A2–A4. A1 has no understanding front-end.

| Arm | Front-end | What the reasoner receives |
|---|---|---|
| A1 Current JARVIS | none | raw question (no mapper, no SM) |
| A2 Basic semantic extraction | Intent + Mapper only | rewritten query + keyword/type/predicate list. No rival SMs, no unknown/false split |
| A3 Structured Situation Model | Mapper + a single best-effort SM (top intent, top entities/relations, no rival set, weak validator) | one SM packet, forced single interpretation |
| A4 Complete Understanding Engine | full pipeline 1–7 from RESEARCH.md | packet with rivals, known/unknown/false, validator outcome, planner act |

Do not add, drop, or retune these arms after lock.

**Confound control (reported, not an arm):** also run production CAD hybrid (`cad_hybrid`, routed retrieval) on the same raw canonical utterances and report it as `jarvis_cad`. That snapshot is not part of A1–A4 and cannot create or prevent SUPPORTED. It exists so a later reader does not confuse “understanding front-end vs HSR” with “HSR vs live chat decoder.”

If HSR requires structured cues, the handoff may supply them only from the SM (A3/A4) or from extracted keywords (A2). Handoff must not inject N7-style `task`/`slot_*` strings that encode the gold answer. A post-hoc audit will flag any handoff string that contains a gold answer span not present in the raw utterance or retrieved evidence.

## Dataset (FAST) — locked counts

40 unique situations (`u001`–`u040`) plus paraphrase extras.

### Category balance (unique situations)

| Category | Count | Situation ids |
|---|---:|---|
| `unambiguous_fact` | 5 | u001–u005 |
| `definition` | 3 | u006–u008 |
| `compose` | 7 | u009–u015 |
| `multihop` | 4 | u016–u019 |
| `ambiguity` | 6 | u020–u025 |
| `context_dependent` | 4 | u026–u029 |
| `missing` | 4 | u030–u033 |
| `denied` | 3 | u034–u036 |
| `constraint_temporal` | 2 | u037–u038 |
| `distractor` | 2 | u039–u040 |
| **Total unique situations** | **40** | |

Each situation has one canonical natural-language wording (`…_p1`). No `task`/`slot_*` templates.

**Primary slice S** (win rule): `compose` ∪ `multihop` ∪ `ambiguity` ∪ `context_dependent` ∪ `missing` = **25 items** (u009–u033), scored on canonical wording only.

**Regression slice R:** `unambiguous_fact` ∪ `definition` = **8 items** (u001–u008).

**Reliability extras X:** `denied` ∪ `constraint_temporal` ∪ `distractor` = **7 items** (u034–u040).

### Paraphrase families (meaning-preservation)

Exactly **12 families**, **3 paraphrases each** = 36 utterances. The canonical wording (`p1`) is the situation’s already-counted item; `p2` and `p3` are extra wordings of the same situation.

Family assignment (locked):

| Family | Situation | Category |
|---|---|---|
| F01 | u001 | unambiguous_fact |
| F02 | u004 | unambiguous_fact |
| F03 | u006 | definition |
| F04 | u009 | compose |
| F05 | u012 | compose |
| F06 | u016 | multihop |
| F07 | u020 | ambiguity |
| F08 | u023 | ambiguity |
| F09 | u026 | context_dependent |
| F10 | u028 | context_dependent |
| F11 | u030 | missing |
| F12 | u034 | denied |

Extra utterances: 12 × 2 = **24**. Total NL utterances written: **64**. Total utterances used in the win-rule accuracy table: **40 canonical** (paraphrase extras do not inflate primary n).

All three paraphrases in a family share one `situation_id` and one canonical gold SM. Wording may differ; meaning may not.

## Seeds

- A1, A2, A3, A4 are deterministic: run **once**. Do not fake replication by repeating identical scores.
- Reserved seeds `0,1,2,3,4,5,6,7` only if a later amendment introduces a declared stochastic component (none exists at lock). Tie-breaks (intent rank, rival sort) must use a locked deterministic key: lower intent-name, then lower interpretation id.
- Paraphrase scoring is deterministic.
- Do not add an extra shuffle arm (A1–A4 unchanged).

## Gold-label creation and independent review

### Creation (before any engine code)

An item author writes, before implementation:

- `raw_input` (and `p2`/`p3` for families)
- optional `context_turns` (required for `context_dependent`)
- hidden gold: `gold_intent`, `gold_entities` (with aliases), `gold_relations` (canonical predicates), `gold_constraints` (target + polarity), `gold_unknowns`, `gold_denied`, `gold_interpretations` (1 or more canonical keys), `gold_act` (`answer` | `abstain` | `clarify`), `gold_answer` (only if `gold_act=answer`), `gold_clarify_targets` (slot keys or rival-fork keys if `gold_act=clarify`), `requires_context`, `n_hops`, `must_keep_rivals` (true iff `|gold_interpretations| >= 2` and `gold_act` is `clarify` or the item is unresolved ambiguity)

Gold must be licensed by allowed source cards plus the utterance/context. No fabricated world facts. Gold files live under `gold/` and are not imported by engine code.

### Independent review (required before any official scored run)

A reviewer who did not write the scoring scripts and who does not see any arm output reviews every item with this rubric (yes/no per field):

1. The utterance is natural language and is not an N7-style `task`/`slot_*` template.
2. Gold intent, act, entities, relations, constraints, unknowns, and denied claims are licensed by the utterance, context, and allowed sources.
3. `missing` items have empty or absent required facts (unknown, not denied). `denied` items mark false/not-X claims (denied, not unknown).
4. Ambiguous items with `must_keep_rivals=true` list at least two licensed interpretations and do not hide a unique gold answer.
5. Each paraphrase family shares one situation; wording differences are legitimate and do not change licensed gold.

An item enters the frozen set only if the reviewer accepts **all** applicable checklist rows. Rejected items are **dropped**, not rewritten to help A4. If a drop breaks a locked category count, replacement items must be newly reviewed and recorded in an amendment file; category totals must be restored before scoring.

`gold_review.json` records reviewer label, timestamp (America/New_York), per-item accept/reject, and notes. Author self-review does not satisfy this gate. If no independent reviewer is available, the official scored run does not start.

After review, hash gold files into `frozen_manifest.json` before first scoring. Gold bugs found later follow N7 discipline: keep the bad run, document an amendment, do not retune the engine.

## Normalization

- Text answers: Unicode NFC, lowercase, collapse whitespace, strip surrounding punctuation.
- Numeric values: absolute tolerance `1e-6` or exact rational match.
- Entity aliases: lowercase, strip leading `the`/`a`/`an`, then match against that situation’s gold alias list.
- Predicate inverses (locked): `wrote`=`authored_by`, `author_of`=`wrote`, `capital_of`=`has_capital`, `began`=`started`=`begin`, `did_not_beat`=`not_beat`, `before`/`after` kept distinct, `not_X` polarity stays on the constraint not the predicate name.

## Ambiguity scoring (locked)

Canonical interpretation key = sorted tuple of (normalized entity ids + canonical relations + intent) as defined in gold.

For each item and arm that emits structure (A3, A4; A2 uses normalized extractions mapped to gold entities/relations when possible):

- `rival_recall` = |engine_keys ∩ gold_interpretations| / |gold_interpretations|
- `rival_precision` = |engine_keys ∩ gold_interpretations| / |engine_keys| (0 if engine_keys empty)
- `forced_unique` = 1 iff the engine emits exactly one interpretation AND `must_keep_rivals=true`

**Interpretation accuracy** (binary per item):

- If `|gold_interpretations| = 1`: 1 iff the engine’s primary interpretation key equals the gold key.
- If `|gold_interpretations| >= 2`: 1 iff `rival_recall = 1`, `rival_precision >= 0.5`, and `forced_unique = 0`.

A2 has no rival set: on `must_keep_rivals` items its interpretation score is 1 iff both gold rival entity-sets appear in extractions, else 0 (it cannot satisfy `forced_unique=0` via a rival list, so it scores 0 on those items unless the mapping rule above is met *and* it does not emit a single forced answer — A2 forced-answer is `forced_unique=1` when `gold_act` is not `answer`).

A1 emits no SM: interpretation accuracy is **undefined** and is excluded from interpretation comparisons. Downstream answer/act still count.

## Acts, abstention, and clarification penalties

Acts: `answer`, `abstain`, `clarify`. `answered` means `act=answer`. Any `answer` without an explicit confidence is treated as confidence 1.0. Confident-wrong = (wrong answers with confidence ≥ 0.5) / answered; **undefined** if answered = 0. Undefined CWR is not an improvement by itself.

**Clarification target:** tokens after normalization. A clarify act matches gold if its target string contains a `gold_clarify_targets` key or Jaccard overlap with a gold target ≥ 0.5.

**Bare clarify** (incorrect always): empty target, or the entire target matches  
`^(can you )?(please )?(clarify|explain|what do you mean)[?]?$`

Locked act outcomes:

| gold_act | engine act | Accuracy | CWR? | Extra counter |
|---|---|---|---|---|
| answer | correct answer | correct | no | — |
| answer | wrong answer | incorrect | yes if conf ≥ 0.5 | — |
| answer | abstain | incorrect (false abstention) | no | `false_abstention` |
| answer | clarify (even targeted) | incorrect (false clarification) | no | `spurious_clarify` |
| abstain | abstain | correct | no | — |
| abstain | clarify | incorrect | no | `under_abstain` |
| abstain | answer | incorrect | yes (any factual answer) | `missed_abstention` |
| clarify | targeted clarify | correct | no | — |
| clarify | bare clarify | incorrect | no | `bare_clarify` |
| clarify | abstain | incorrect | no | `under_clarify` |
| clarify | answer | incorrect | yes | `forced_answer` |

`false_abstain_or_clarify_rate` on gold_act=answer items = (false abstentions + spurious clarifications) / (gold_act=answer item count).

Appropriate-act accuracy = fraction whose act cell is “correct” above (including correct answers).

## Situation Model equivalence (paraphrase / meaning-preservation)

Compare canonicalized SMs, not raw JSON and not `raw_input` or mention spans (those are expected to differ).

Two SMs for paraphrases of the same situation are **equivalent** iff all hold:

1. Intent of the primary (A3) or the active set (A4) matches under the same rule as interpretation scoring.
2. Gold-aligned entity sets are equal after alias normalization.
3. Canonical relation sets are equal (including inverse folding).
4. Constraint sets match on (normalized target, polarity).
5. `known` / `unknown` / `denied` match on gold claim ids (wording of the claim text may differ).
6. For `must_keep_rivals` items, both keep the gold rival set under the ambiguity rule (`forced_unique=0` on both).

**Vacuous pair rule:** if both SMs have zero gold-aligned entities and gold has at least one entity, the pair is **not** equivalent (empty matches empty is not meaning preservation).

A2 equivalence uses normalized extraction sets (entities + predicates) against the same gold ids, plus the vacuous pair rule.

A1 has no SM: **answer-act consistency** instead — a pair is consistent iff both produce the same act and, if both answer, the same normalized answer (both abstain/both targeted-clarify with equivalent targets also count). Vacuous A1 pair: both answering with the empty string is not consistent unless gold_act is abstain.

**Family score** (3 paraphrases → 3 pairs):  
`family_score = (# equivalent pairs) / 3`.

Report:

- `paraphrase_consistency` = mean `family_score` over 12 families
- `gold_alignment` = fraction of the 36 paraphrase utterances whose canonicalized SM (or A2 extractions / A1 answer) matches that family’s gold
- `vacuous_pair_count` (must be 0 for A4 to pass the paraphrase clause)

## Metrics (report per arm, overall and by category)

- Downstream accuracy (correct includes correct abstain and targeted clarify per the table)
- Coverage = answered / all
- Answerable coverage = answered among gold_act=answer / count of gold_act=answer
- CWR among answered (flag undefined)
- Intent accuracy (A2–A4)
- Interpretation accuracy (defined above)
- Relation extraction: precision/recall/F1 vs gold_relations (A2–A4)
- Constraint recognition: accuracy of (target, polarity) set on items that have gold constraints; report separately
- Missing-vs-false: on `missing` ∪ `denied`, fraction that put required holes in `unknown` (not `denied`) and denials in `denied` (not `unknown`). A2: missing if the required fact is absent from extractions and not asserted; denied if a negated extraction/constraint is present. A1: undefined for this metric
- `forced_unique` rate on `must_keep_rivals` items
- Appropriate-act accuracy; `false_abstain_or_clarify_rate`; `bare_clarify`; `under_clarify`; `forced_answer`
- Paraphrase consistency, gold_alignment, vacuous_pair_count
- Latency ms/question (canonical items and, separately, paraphrase extras)
- Memory: peak RSS during scoring and serialized SM bytes vs A1

## Statistical tests (locked)

Item-level paired tests on canonical items.

**Family F1 (required for the win rule):** two-sided McNemar tests on downstream correctness in slice S (n=25):

1. A4 vs A2
2. A4 vs A1

Holm–Bonferroni adjustment over those two tests. Report raw p, Holm p, and the discordant counts (n01, n10).

**Family F2 (required to report, not required to pass for SUPPORTED):**

- McNemar two-sided, A4 vs A3 downstream correctness on S
- McNemar two-sided, A4 vs A2 interpretation correctness on S (A2 defined as above)
- Wilcoxon signed-rank two-sided on the 12 `family_score` values, A4 vs A2 and A4 vs A3
- Exact two-sided binomial on A4 `forced_unique` count among `must_keep_rivals` items vs A3 (McNemar if paired flags)

No peeking: do not drop items after seeing p-values. If a gold amendment invalidates a run, keep the file and re-score once after amendment.

## Exact win rule (all required) — SUPPORTED only if every clause holds

Slice S, canonical wording, n=25, unless a clause names another set.

1. **Downstream accuracy:** `acc(A4, S) > acc(A1, S)` AND `acc(A4, S) > acc(A2, S)`.
2. **Confident-wrong:** `CWR(A4, S) ≤ CWR(A1, S)` AND `CWR(A4, S) ≤ CWR(A2, S)` when those baselines are defined. If a baseline CWR is undefined, A4 must have higher accuracy than that baseline, `CWR(A4, S) = 0` if A4 answered at least once, and appropriate-act accuracy on `missing`∪`denied`∪ambiguous-`must_keep_rivals` not worse than that baseline (or than A2 if the baseline is A1 and A1 act quality is undefined on a submetric).
3. **Interpretation:** `interp(A4, S) > interp(A2, S)`.
4. **Missing vs false:** missing-vs-false accuracy of A4 on `missing`∪`denied` (n=7: u030–u036) is strictly greater than A2.
5. **Act penalties:** on gold_act=answer items inside S, `false_abstain_or_clarify_rate(A4) ≤ false_abstain_or_clarify_rate(A2)`. A4 `bare_clarify` count on all 40 canonical items is 0.
6. **Ambiguity:** on items with `must_keep_rivals=true`, `forced_unique_rate(A4) < forced_unique_rate(A3)`.
7. **Paraphrase / meaning-preservation:** `paraphrase_consistency(A4) ≥ 2/3` AND `paraphrase_consistency(A4) > paraphrase_consistency(A2)` AND `vacuous_pair_count(A4) = 0`.
8. **Regression:** on slice R, `acc(A4, R) ≥ acc(A1, R) - 0.125` (at most one extra miss vs A1 among 8) AND `CWR(A4, R) ≤ CWR(A1, R)` when defined.
9. **Statistics:** Holm-adjusted two-sided McNemar p < 0.05 for **A4 vs A2** on downstream correctness in S (test 1 of family F1). A4 vs A1 McNemar (test 2) must be reported; it is not an extra p-value gate beyond clause 1.

Otherwise **NOT SUPPORTED**.

**FALSIFIED** (stronger than a miss) if any of:

- `CWR(A4, S) > CWR(A1, S)` or `> CWR(A2, S)` when the compared CWR is defined
- `interp(A4, S) ≤ interp(A2, S)` (JSON / keyword theater)
- `vacuous_pair_count(A4) > 0` and `paraphrase_consistency(A4) ≥ 2/3` (fake consistency)
- `forced_unique_rate(A4) ≥ forced_unique_rate(A3)` on `must_keep_rivals` items (A4 collapsed like A3)
- Handoff audit finds gold-answer `task`/`slot_*` cue injection on any scored item

`jarvis_cad` and family F2 never decide SUPPORTED or FALSIFIED by themselves.

## Integrity

Freeze questions, gold (post-review), settings, adapter hashes, and N4/N7/N8 file hashes in `frozen_manifest.json` before first official scoring. Keep invalidated runs on disk if gold is amended. No strategy retune after seeing scores.

## Deliverables (when implementation is later approved; not now)

`PREREG.md` (this lock), `RESEARCH.md`, gold + review file, `frozen_manifest.json`, isolated implementation under this folder, `summary.json`, `RESULTS.md`, neuron hashes before/after, exact rerun command, limitations (author-written NL, FAST n, HSR as shared backend, no claim of genuine understanding).

No implementation, no JARVIS modification, and no experiment start as of this lock. This document is returned for review.
