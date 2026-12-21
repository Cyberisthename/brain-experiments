# compass_fit

Preregistered test of a P-EN angular-velocity drive plus probability-weighted
synapse signs, aimed at the frozen / too-fast-decay EPG bump in
`activity_validation/RESULTS.md`.

Start with `PREREG.md` (hash and time in `PREREG.freeze`) and, after the run,
`RESULTS.md`. Do not retune after looking at test numbers.

```bash
python3 scripts/prepare_data.py          # already run; exports compact graphs
# freeze PREREG.md first (see PREREG.freeze)
nice -n 19 python3 scripts/run_experiment.py
```

Does not touch JARVIS, ngrok, or `/workspace/flybrain/malecns/` sources.
