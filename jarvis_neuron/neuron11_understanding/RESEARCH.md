# NEURON-11 — Understanding Engine (design only)

**Status:** design only, 2026-11-06. No code, no locked PREREG, no production JARVIS change, no change to NEURON-4/5/7/8 files.

**Do not assume this architecture produces genuine understanding.** The experiment exists to test whether a Situation Model built *before* reasoning measurably improves interpretation and downstream answers, or whether it is just fancier extraction.

Numbering: NEURON-7 is compositional/HSR reasoning (SUPPORTED on a structured probe). NEURON-8 is corpus-callosum communication (SUPPORTED on partitioned stores). NEURON-9 remains reserved for self-revising reasoning rules (not started). NEURON-10 is the quantum-assist audit (do not spend QPU). This study is **NEURON-11**.

## Why this study exists

N7 showed that a hypothesis-space reasoner can compose supported conclusions when questions already carry shared `task`/`slot_*` cues. Association graphs did not accelerate reasoning; boundaries helped as a reliability brake. The live gap is not “a smarter reasoner.” It is whether JARVIS can build an accurate picture of *what the user meant* from natural language, including ambiguity, missing pieces, and context, *before* N7 (or CAD hybrid) is asked to conclude anything.

If understanding is the bottleneck, a better reasoner on raw text will keep looking strong on templated items and fail on ordinary language. If a Situation Model is only keyword extraction in a new file format, arm 2 (basic extraction) will match arms 3–4 and the study should return NOT SUPPORTED.

## Standing constraints

- Keep existing JARVIS and NEURON systems unchanged. New code lives only under `neuron/neuron11_understanding/`.
- Downstream reasoning is called through a read-only adapter (import N7/reason_sort/`answer_one_mode`; do not edit them).
- Do not promote any arm to JARVIS defaults on the basis of this design or a first probe.
- Do not use Institutional Books. Do not spend QPU.
- Original user input is stored verbatim on every Situation Model and never overwritten by a parse.
- Evaluation gold cannot be read by any understanding or reasoning module (trace IDs only).
- Prefer a later FAST locked probe if this design is approved; do not implement until asked.

---

## Architecture

The Understanding Engine is a pipeline that *writes and revises a Situation Model* (SM). Reasoning modules are consumers of a *handoff packet*, not co-authors of the SM. Each stage is independently replaceable and can be turned off (that is how the four experimental arms are built).

```
user utterance + optional dialogue/context
        │
        ▼
[0] Source lock — store raw text, timestamp, context ids (never mutate)
        │
        ▼
[1] Intent Detector — what kind of ask is this?
        │
        ▼
[2] Semantic Mapper — candidate mentions, types, predicates (extraction only)
        │
        ▼
[3] Context Integrator — attach prior turns, retrieved cards, constraints
        │
        ▼
[4] Situation Model — competing interpretations with evidence and unknowns
        │
        ▼
[5] Understanding Validator — is this representation licensed by evidence?
        │
        ├─ insufficient / conflicting ──► abstain or request clarification
        │                                 (do not invent a single reading)
        ▼
[6] Reasoning Handoff — frozen packet to unchanged N7 / reason_sort / CAD
        │
        ▼
[7] Response Planner — how to speak: answer, abstain, clarify, or show rivals
```

### 0. Source lock (requirement A)

Every SM carries `raw_input` exactly as received, plus `context_raw` (previous user/system turns if any). Later stages may point at character spans in that string. They may not replace, “clean,” or summarize the raw field.

### 1. Intent Detector

Output is a *distribution over intents*, not a single forced label:

- `ask_fact` — retrieve or compose a fact
- `ask_definition`
- `ask_compare` / `ask_cause` / `ask_count`
- `ask_constraint` — what must / must not be true
- `ask_update` — user is asserting or correcting something
- `ask_clarify` — user is answering a previous clarification
- `unknown`

Each intent has confidence, evidence spans, and a short rationale. If the top two intents are close, both stay alive as interpretations rather than collapsing.

This is not understanding by itself. “Who wrote Dracula?” being tagged `ask_fact` does not mean the system knows what a writer or a book is.

### 2. Semantic Mapper

This stage is deliberately *extraction*, and it must stay labeled as extraction:

- mention spans aligned to `raw_input`
- candidate entity types (person, work, place, experiment, metric, date, …)
- surface predicates (“wrote”, “capital of”, “began in”, “did not beat”)
- numeric/literal values
- cue words that look like constraints (“only”, “not”, “before”, “both”)

The mapper **must not** write `understood: true` or promote a mention to a resolved entity. Requirement B: extracted keywords are stored under `extractions[]` with `kind: "mention"` / `"predicate_surface"`. Resolved entities live only inside an interpretation in the Situation Model, with a link back to those extractions.

### 3. Context Integrator

Attaches, without reasoning:

- prior SM snapshots in this dialogue (if any)
- retrieved evidence cards (existing retriever, read-only), tagged by source
- explicit user constraints from earlier turns (“I mean the 1897 novel, not the movie”)
- time/context stamps already on stored facts (reuse N4-style reliability signals as *inputs*, not as rewritten rules)

It records `known_from_context` vs `retrieved` vs `stated_in_utterance`. It does not merge two people who share a name.

### 4. Situation Model (central)

The SM is a versioned, reversible document. One SM can hold several `interpretations[]`. Nothing in later stages is allowed to delete an interpretation; they can only mark it `active`, `rejected`, or `superseded`, with a reason and a pointer to the previous version.

Each interpretation contains:

| Field | Meaning |
|---|---|
| `entities[]` | id, type, properties, aliases, mention-span ids |
| `relations[]` | (head, predicate, tail, attributes) |
| `events[]` | actions and changes (who/what/when/before-after) |
| `constraints[]` | invariants the user or the domain stated (“must be the book”, “before 1914”) |
| `temporal[]` | before/after/during/at; unknown times stay unknown |
| `intent` | copy of the intent hypothesis this reading assumes |
| `known[]` | claims treated as given, each with provenance |
| `unknown[]` | questions the interpretation still needs (slots, referents, time, which-sense) |
| `false_or_denied[]` | claims the user or evidence marked false — **not** the same as `unknown[]` |
| `rivals` | ids of competing interpretations |
| `evidence[]` | support and counter-support for *this* reading |
| `confidence` | calibrated later; start as a named heuristic, locked in PREREG |

**Provenance (requirement E).** Every important claim is a tuple:

`{claim_id, statement, source_kind, source_id, span?, confidence}`

`source_kind` ∈ `user_utterance` | `prior_turn` | `retrieved_card` | `engine_inference` | `unknown`.

Engine inferences are second-class: they cannot be treated as observed user meaning. If a later stage needs them, they must stay tagged `engine_inference` so a failure audit can strip them.

**Missing vs false (requirement D).**

- Missing: “the publication year is not in this interpretation” → `unknown[]`
- False: “the user said it was *not* the 1931 film” → `false_or_denied[]` plus a constraint
- Conflicting evidence for a property → keep both values under `known[]` with opposing evidence; do not average them and do not drop one

**Competing interpretations (requirements C, G).** Ambiguous language produces at least two interpretations whenever a referent, sense, intent, or constraint cannot be uniquely resolved. Example: “when did it start?” after mixed context could yield (a) WWI / 1914 and (b) a named experiment’s start date. The engine may rank them; it may not delete the loser unless the validator finds a contradiction with something the user actually said.

Versioning: `sm_id`, `parent_sm_id`, `ops[]` (append-only). Reversible = replay `ops` or check out `parent_sm_id`.

### 5. Understanding Validator

A gate, not an answerer. It asks:

1. Does every resolved entity trace to a mention or an explicit context object?
2. Are there rival interpretations that still have comparable evidence?
3. Are `unknown[]` items required for a safe downstream answer?
4. Did the mapper promote keywords to entities without evidence (requirement B check)?
5. Is any `engine_inference` being treated as user meaning?

Outcomes (exclusive, locked later):

- `handoff_ready` — one interpretation is uniquely licensed, or the reasoner is explicitly told to consider a named rival set
- `clarify` — ask a targeted question (the missing slot or the fork between two readings)
- `abstain` — not enough to clarify usefully, or evidence conflicts
- `reject_parse` — the SM is malformed or unfaithful to `raw_input`; revert to parent

The validator **never invents a preferred story** to escape `clarify`/`abstain`.

### 6. Reasoning Handoff

Produces a frozen packet. Downstream systems see only this packet plus (if the arm allows) the original question. Packet fields:

- `raw_input` (always)
- `selected_interpretations` (one or more)
- `known[]` / `unknown[]` / `false_or_denied[]`
- `constraints[]`
- `evidence_refs[]` (ids, not rewritten facts)
- `ask_type` (intent)
- `instruction_to_reasoner`: `answer` | `compare_rivals` | `compose` | `abstain`

The adapter then calls, unchanged:

- default JARVIS `answer_one_mode` (CAD hybrid), and/or
- `reason_sort.reason_answer`, and/or
- N7 HSR

on a *derived question or premise list* generated from the packet, never by patching those modules. If HSR would need a structured task cue, the handoff may supply one **only from the SM** — and the eval must include a control where that cue is scrambled, so we can see cue-fabrication.

Requirement F: the reasoner (or the adapter wrapping it) can return `need_more` with a requested unknown slot. That request writes a new SM version (`ops: request_clarification`) and either asks the user (dialogue items) or queries retrieval again. It does not silently fill the slot.

### 7. Response Planner

Decides *how to talk*, not *what is true*:

- answer from reasoner output
- abstain with the listed unknowns
- ask one clarification question (the highest-value unknown or rival fork)
- report that two interpretations remain, if the user asked something that should not be collapsed

The planner cannot add facts. If it would need a new claim, it must send the SM back through handoff or clarification.

---

## Implementation plan (when approved; not now)

Isolated package, roughly:

- `schema.py` — SM JSON schema and provenance types
- `intent.py` — intent detector (start rule/heuristic; no LM fine-tune)
- `mapper.py` — semantic mapper (mentions/predicates; WordNet optional for type hints only)
- `context.py` — integrator over existing retriever (import only)
- `situation.py` — SM store, versioning, rival fork/merge
- `validate.py` — validator outcomes
- `handoff.py` — packet + adapter to frozen N7 / reason_sort / `answer_one_mode`
- `planner.py` — response acts
- `run_neuron11.py` — four arms, seeds, metrics
- `PREREG.md` — locked later, before any scored run

Start training-free and deterministic (same spirit as N7 reason-sort / HSR). Do not fine-tune medium_v3 for this. Do not add an external teacher API.

Build order:

1. Schema + golden SM examples (not test items) so dumps are inspectable.
2. Mapper + intent on a *development* utterance set; freeze rules.
3. Validator + rival fork behavior on ambiguity fixtures.
4. Handoff adapter (read-only calls into current stacks).
5. Four arms wired so arm 1 cannot see SM code paths.
6. Draft PREREG, then a FAST held-out probe if asked.

Reversibility: every run writes `sm_versions/*.json` and the packet that was handed off. A debug flag dumps the SM without scoring.

Production JARVIS stays on CAD hybrid. This engine, if it ever ships, would be opt-in like `--reason` / `--shadow`.

---

## Experimental arms

Same downstream answerer(s), different understanding front-end. Suggested primary downstream: **N7 HSR** for compose/multihop/missing/conflict items, **plus** unchanged CAD hybrid as a secondary report (not mixed into the win rule). That separates “did we understand the question?” from “did the live chat decoder get lucky?”

| Arm | Front-end | What the reasoner receives |
|---|---|---|
| A1 Current JARVIS | none | raw question (today’s default path for that backend) |
| A2 Basic semantic extraction | Intent + Mapper only: keywords, types, surface predicates concatenated into a rewritten query | rewritten query + keyword list. No rival SMs, no unknown/false split |
| A3 Structured Situation Model | Mapper + a single best-effort SM (top intent, top entities/relations, no rival set, weak validator) | one SM packet, forced single interpretation |
| A4 Complete Understanding Engine | full pipeline 1–7 | packet with rivals, known/unknown/false, validator outcome, planner act |

A2 exists so a win cannot be “we extracted the word Dracula.” A3 exists so a win cannot be “we built JSON.” A4 has to beat both on the items that require disambiguation, missingness, or constraint handling.

Optional extra null (only if needed after a first run, not glued to v1): shuffle entity-type labels in A4’s SM before handoff. If accuracy stays high, the reasoner is ignoring the SM.

---

## Evaluation design (to freeze later)

### Item sources

Write a **new held-out natural-language set**. Do not reuse N7’s templated `task`/`slot_*` wording as the primary probe (that would re-measure N7, not understanding). A small N7-overlap slice may be run as a ceiling/regression check only, scored separately.

Target mix (counts locked in PREREG, not here):

- unambiguous NL fact / definition
- compositional / multi-hop NL (“which city did the author of X live in when …”)
- ambiguity / competing referents or senses
- context-dependent (meaning depends on a prior turn or a stated constraint)
- missing information (should abstain or clarify, not guess)
- false/denied information (“not the movie”, “did not beat”)
- constraint / temporal (“before”, “only”, “both”, “after 1914”)
- distractor similarity (related names, wrong entity)

Authors of items must not be the only people who later grade interpretation quality if we later add a human pass (same spirit as N6). For a first FAST machine-scored probe, gold fields are written before the engine exists and stored so the engine process cannot import them.

### Gold fields (hidden from the system)

Per item: `gold_intent`, `gold_entities`, `gold_relations`, `gold_constraints`, `gold_unknowns`, `gold_denied`, `gold_interpretations` (list; can be >1), `gold_answer` or `gold_act` (`answer` | `abstain` | `clarify`), `requires_context`, `n_hops`.

### Metrics (all predeclared)

Understanding layer (graded against gold SM fields, not against whether the final string looked nice):

- Intent accuracy
- Interpretation accuracy (selected reading matches a gold reading; on ambiguous items, credit for *keeping* the gold rival set, not for picking one)
- Relationship extraction accuracy (precision/recall on gold relations)
- Constraint recognition (presence and polarity: must / must-not / temporal)
- Missing-vs-false: unknown slots vs denied claims classified correctly
- Forced-interpretation rate on items whose gold says rivals must remain (A4 should be low; A3 is expected high)

Downstream:

- Reasoning / answer accuracy
- Confident-wrong rate (wrong *and* not abstaining/clarifying)
- Appropriate abstention / clarification (gold_act match)
- Latency
- Memory overhead (SM size, peak RSS vs A1)

Primary win rule (draft, not locked): A4 beats A1 **and** A2 on a predeclared NL primary slice (suggested: compose/multihop + ambiguity + context + missing) in downstream accuracy without raising CWR, **and** A4 beats A2 on interpretation accuracy and missing-vs-false. Beating A1 only via keyword rewrite is not a win (that is A2). Ties on easy unambiguous facts do not count as understanding.

Multiple seeds: anything stochastic (retrieval temperature is already 0; if any ranker is stochastic, ≥8 seeds). If the whole pipeline is deterministic, report one run plus a shuffle-null rather than fake seeds.

Falsifiers (any one can make the study NOT SUPPORTED):

- A4 ≈ A2 on interpretation and downstream (JSON theater)
- A4 accuracy high but relation/constraint scores near chance (answer leakage, not understanding)
- A4 lowers CWR only by abstaining on everything (over-conservative validator)
- A4 forces a single reading on gold-ambiguous items more often than A2 (violates G)
- A4 wins only on items whose wording mirrors the schema field names (same failure mode as N7 cues)
- Downstream HSR + A4 wins solely because handoff injects N7-style `slot_*` strings that encode the answer

---

## Potential failure modes

1. **Keyword theater.** The SM copies nouns from the question into `entities[]`. Looks structured; A2 matches it.
2. **Cue fabrication.** Handoff writes `task=author slot_work=Dracula` and we accidentally re-run N7’s easy probe.
3. **Forced uniqueness (A3 leak into A4).** Validator always picks a winner so the reasoner has “something to do.”
4. **Unknown/false collapse.** Treating “not in the index” as “the user denied it,” or treating a denial as a missing slot.
5. **Provenance amnesia.** Retrieved guesses stored as `user_utterance`. Downstream then treats them as what the user meant.
6. **Context over-merge.** Two mentions of “it” bound to the same entity because they are close in text.
7. **Planner-as-reasoner.** Planner writes the answer string and skips HSR; then we cannot tell who scored the win.
8. **Abstention gaming.** Easy way to cut CWR is to clarify forever. Metric must reward *appropriate* acts, not raw abstention rate.
9. **Author overfitting.** We invent items that fit the seven boxes. Held-out wording must stay ordinary and slightly messy.
10. **Downstream ceiling.** If A1 already answers unambiguous facts, the primary slice must be the hard types above or every arm will tie.
11. **Hidden teacher.** Using medium_v3 generations as “the meaning” would circularly test the weak model we already have.
12. **Irreversible updates.** Overwriting SM fields in place so a bad parse cannot be audited or rolled back.

---

## What would count as a real (not rhetorical) understanding gain

A measurable gain looks like: on messy NL, A4 identifies the intended reading or honestly keeps rivals; it marks what is unknown vs denied; HSR or CAD then answers or abstains appropriately; A2 cannot do that just by stuffing keywords into the same reasoner.

A non-gain looks like: pretty Situation Model dumps, same answers as rewritten-keyword JARVIS, or 100% on items that name their own slots.

This design does not claim a world model, consciousness, or grounded meaning. It claims a testable internal representation and a way to notice if that representation is fake.

## Next step (not taken)

If approved: write `PREREG.md` (lock arms, item counts, win rule, seeds), then a FAST implementation under this folder only. Do not touch JARVIS defaults, N4, N7, or N8.
