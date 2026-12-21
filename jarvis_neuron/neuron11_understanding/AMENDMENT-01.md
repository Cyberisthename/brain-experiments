# NEURON-11 FAST preregistration — Amendment 01

Status: PARTIAL. Records accepted and rejected replacement items after independent review. Does not change locked win conditions, thresholds, categories, or scoring rules. Does not authorize implementation, a frozen manifest, or a scored run.

Recorded at 2026-11-06 10:45:47 EST (America/New_York).

Parent lock: `PREREG.md` (locked 2026-11-06 10:32:48 EST, sha256 `bf214707ca36b6167ccaac40ac75f66c05a672a7ef3275d3ba88ab48e1518b8e`). This amendment does not edit that file.

## Purpose

Independent review of the original 40-item gold set (2026-11-06 10:41:17 EST, `gold/gold_review.json`) rejected `u011` and `u015` as verbatim copies of NEURON-7 `q015` and `q014` (`same_author_both`). Those ids remain permanently excluded and were not rewritten.

Two new compose situations were authored and independently reviewed. This file records that review.

## Permanently excluded (unchanged)

| Id | Canonical wording | Reason |
|---|---|---|
| u011 | Who wrote both The Iliad and The Odyssey? | Verbatim NEURON-7 q015 (`same_author_both`); failed rubric row 1 |
| u015 | Who wrote both Crime and Punishment and The Brothers Karamazov? | Verbatim NEURON-7 q014 (`same_author_both`); failed rubric row 1 |

Do not revive, reword, or rescore these items.

## Replacement review (Amendment 01)

Reviewer who did not author the items; no arm outputs inspected; no engine code inspected. `author_self_review=false`.

- Review file: `gold/gold_review_amendment01.json` (sha256 `8cc17962be6f54aae89adc44f11e0b503a6574a690945134646eec286a71b0f4`)
- Reviewed at: 2026-11-06 10:45:23 EST
- Source file reviewed: `gold/replacements_u041_u042.json` (sha256 `2888f58184a941c56347df1f5eba1b490e0d54f02fa29274df9f20441f449d7d`)

### Accepted

| Id | Category | Canonical wording | Gold act / answer | Source cards |
|---|---|---|---|---|
| u041 | compose | What is the Quenari word for the kind of waterway that flows into the Glass Sea? | answer / silu | novel_20, novel_08 |

u041 item digest (canonical JSON, sorted keys): sha256 `a607d44e318d03ff2be566c2891946239e4042356808f80a32b2ec7d86b0e17e`.

Licensing (from the review): novel_20 states that the River Anserine flows into the Glass Sea; novel_08 states that the Quenari word for river is silu. The answer requires both cards and is not a single stored span. Not a NEURON-7 template or reasoning pattern.

### Rejected and dropped (not rewritten)

| Id | Canonical wording | Reason |
|---|---|---|
| u042 | Did Hana Okorie write Bright Circadian, and is Nocturne for Two Moons Joren Vale's famous work? | Not genuine composition: two unrelated direct lookups joined by “and”; fails rubric row 2 and the not-N7-reasoning-pattern check. Wording does not copy a NEURON-7 question. Dropped rather than rewritten. |

## Effect on locked counts

Win-rule thresholds, scoring tables, arms A1–A4, paraphrase families F01–F12, slices R and X, and statistical tests are unchanged.

Intended scored compose membership after this amendment:

`{u009, u010, u012, u013, u014, u041}`

Locked compose count: 7. Count after this amendment: **6**. `category_count_broken` remains true.

Primary slice S is locked as compose ∪ multihop ∪ ambiguity ∪ context_dependent ∪ missing with n=25 (originally u009–u033). After excluding u011 and u015 and adding only u041, that slice has n=24. It cannot be used for the locked win rule until one more accepted compose item restores n=25 and compose=7.

Paraphrase families F01–F12 remain intact (neither excluded original nor u041/u042 belonged to a family).

## What this amendment does not do

- Does not edit `PREREG.md`, `gold/situations.json`, `gold/utterances.jsonl`, or the first-round review files (`gold/gold_review.json`, `gold/reviewed_situations.json`, `gold/reviewed_utterances.jsonl`, `gold/reviewed_meta.json`).
- Does not write `frozen_manifest.json`.
- Does not implement the understanding engine or start a scored run.
- Does not modify production JARVIS.
- Does not invent a substitute for u042.

## Remaining blocker

One additional compose item, with a genuinely new natural-language situation, licensed by existing local cards, not using NEURON-7 templates or reasoning patterns, must be independently reviewed and recorded in a later amendment before category totals are restored and before any freeze or scored experiment.
