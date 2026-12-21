# NEURON-11 FAST preregistration — Amendment 02

Status: ACCEPTED. Records the independently reviewed compose replacement that restores the locked category count. Does not change locked win conditions, thresholds, categories, or scoring rules. Does not authorize implementation, a frozen manifest, or a scored run.

Recorded at 2026-11-06 10:49:05 EST (America/New_York).

Parent lock: `PREREG.md` (locked 2026-11-06 10:32:48 EST, sha256 `bf214707ca36b6167ccaac40ac75f66c05a672a7ef3275d3ba88ab48e1518b8e`). This amendment does not edit that file.

Prior amendment: `AMENDMENT-01.md` (recorded 2026-11-06 10:45:47 EST, sha256 `e7bb6f22bac65df79da5e2b563329b6fcaebfb87c4cbb71c2f3019b4583ad36f`), which accepted `u041` and rejected `u042`. This amendment does not edit that file.

## Purpose

After Amendment 01, compose stood at 6 against the locked count of 7 because `u042` was rejected as two unrelated lookups. One new related multi-card compose item (`u043`) was authored and independently reviewed. This file records that review and the restored counts.

## Permanently excluded (unchanged)

| Id | Reason |
|---|---|
| u011 | Verbatim NEURON-7 q015 (`same_author_both`); failed original rubric row 1 |
| u015 | Verbatim NEURON-7 q014 (`same_author_both`); failed original rubric row 1 |

`u042` remains rejected and is not revived (unrelated direct lookups; Amendment 01).

## Replacement review (Amendment 02)

Reviewer who did not author the item; no arm outputs inspected; no engine code inspected. `author_self_review=false`.

- Review file: `gold/gold_review_amendment02.json` (sha256 `b292a4ff4fa9825e56ee4eb47d6748f8a12af489c2b7a086efa1b2c94ff575db`)
- Reviewed at: 2026-11-06 10:48:48 EST
- Source file reviewed: `gold/replacement_u043.json` (sha256 `263a56ca2604909f2bdbddfcc6e413114d3c066fbd3c1b2daddd3e4284b505f3`)

### Accepted

| Id | Category | Canonical wording | Gold act / answer | Source cards |
|---|---|---|---|---|
| u043 | compose | What are the cells on either side of an axon-to-dendrite synapse specialized to do? | answer / conduct nerve impulses | wn:synapse.n.01, wn:nerve_cell.n.01 |

u043 item digest (canonical JSON, sorted keys): sha256 `a823e7ec2fab27d84b4fd74ce1595040bfb8c752ccca4f19f2484ed33b995762`.

Licensing (from the review): `wn:synapse.n.01` identifies the cells at an axon-to-dendrite synapse as neurons; `wn:nerve_cell.n.01` states that a neuron is specialized to conduct nerve impulses. Both cards are required. The cards are related by that shared cell type. The full answer is not a single stored span. Not a NEURON-7 template or reasoning pattern, and not an unrelated conjunction.

## Effect on locked counts

Win-rule thresholds, scoring tables, arms A1–A4, paraphrase families F01–F12, slices R and X definitions, and statistical tests are unchanged.

Scored compose membership after Amendments 01 and 02:

`{u009, u010, u012, u013, u014, u041, u043}`

Locked compose count: 7. Count after this amendment: **7**. `category_count_broken` is false.

Primary slice S remains compose ∪ multihop ∪ ambiguity ∪ context_dependent ∪ missing with n=25. After excluding `u011` and `u015` and adding `u041` and `u043`:

`S = {u009, u010, u012, u013, u014, u016, u017, u018, u019, u020, u021, u022, u023, u024, u025, u026, u027, u028, u029, u030, u031, u032, u033, u041, u043}` (n=25).

Regression slice R (`u001`–`u008`) and extras X (`u034`–`u040`) are unchanged. Paraphrase families F01–F12 remain intact.

## Amended reviewed gold

Written after acceptance, without modifying first-round or Amendment 01 files:

| File | sha256 | Contents |
|---|---|---|
| `gold/reviewed_situations_amended.json` | `ed0a8882f8dc5147de88b7f3e40f659e8bcdbe36940e97dce9d7915ec1f63430` | 40 situations |
| `gold/reviewed_utterances_amended.jsonl` | `d7640a2ceb6853ed3f13c0da3d18c900839c86a88025ce4f658a2b4574a252e3` | 64 utterances |
| `gold/reviewed_meta_amended.json` | `e6d3c61491db724afeccb8e5b6a7bf4c1a16ce42d0c3580b91a4fc592707fadb` | counts and exclusions |

## What this amendment does not do

- Does not edit `PREREG.md`, `AMENDMENT-01.md`, `gold/situations.json`, `gold/utterances.jsonl`, or prior review files.
- Does not write `frozen_manifest.json`.
- Does not implement the understanding engine or start a scored run.
- Does not modify production JARVIS.

## Remaining blockers

None for gold composition or locked category counts. A later implementation still requires `frozen_manifest.json` before any official scored run, and that run is not authorized by this amendment.
