# NEURON-7 FAST amendment 1

Time: 2026-11-06 08:08:40 EST (America/New_York), after first scored run, before claiming a win.

## Bug
Question `q004` gold was `3` for "how many of the four chat_rag accuracies are strictly above 0.5?".
Source values: hybrid 0.900, generation 0.300, CAD 0.433, retrieval 0.967.
Strictly above 0.5: hybrid and retrieval only → **2**, not 3. CAD 0.433 is not above 0.5.
This was a dataset gold arithmetic error, not a system change.

## Change
- Set `q004` gold to `2`.
- No change to HSR code, arms, metrics, seeds, or win rule.
- Invalidate the 2026-11-06 08:08:06 EST run (retained under `invalidated_runs/`).
- Re-freeze `questions.json` / audit and re-run once.

## Note
First-run HSR predicted `2` on q004 (factually correct) and was marked wrong under the buggy gold. That does not count as outcome-informed system tuning.
