# Super fly (EMPN) maze video — locked plan

Priority deliverable (after user correction): the embodied EMPN
“super fly” from `/workspace/flybrain/regions/empn/empn_v2b.py`.
`empn_v2b.py` and `empn.py` are imported and not edited.

## Star and control
- **SUPER FLY:** `EMPN+SCNC+ALL3+TR` (best EMPN arm in RESULTS_empn_v2b.md:
  success 0.637 ± 0.170, 8 seeds).
- **RANDOM-WIRED:** `RANDMOD` (same-size random module; best overall in
  that study: 0.700 ± 0.174). Not RANDMOD+TR (that scored worse).
- Train both with `run_fixed(agent, seed=0, use_tr=..., tau=0.85)` —
  seed 0 is the first eval seed; τ=0.85 is the value locked in the v2b
  write-up. NTRAIN×2 = 400 train episodes, 60 eval, as in v2b.
- Published 8-seed scores are the official result. This run’s seed-0
  success is only a sanity check, not a new table.

## Recording (locked before training)
- Monkeypatch `E.Env` / `E.Fly` from the game script to log frames.
  Do not change empn source.
- Video episodes: **first 4 eval episodes** (400–403). Same env seed
  for both arms, so the maze, food, loom, and door match.
- Not cherry-picked for wins.

## Video
- Side-by-side SUPER FLY vs RANDOM-WIRED.
- Show the 7×7 maze, walls, door, food, threat/loom zone, fly, trail,
  step count, and a small inset of cheap group-mean activity
  (PAM / PPL / DN / CX) when recorded.
- MP4 + one PNG frame (side-by-side at step 8 of episode 400, or the
  episode’s last frame if shorter) under `/workspace/flybrain/game/`.

## Honesty
- RANDMOD beat the organ stack in the published table; no contrast
  survived Bonferroni. The video is a demo, not a claim that organs
  outperform random wiring.
- The CX / franken_realmyelin steering game is bonus-only and is not
  the priority.
