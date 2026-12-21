#!/usr/bin/env python3
"""Train-only smoke of run_state2 helpers. Never opens flies 5/6. Does not require a freeze."""
import os, sys, time
import numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/state2")
import run_state2 as R
R.TEST_IDS = ()
R.FAKE = False
t0 = time.time()
sessions = R.load_sessions()
assert {s["subject"] for s in sessions} == {"1","2","3"}, {s["subject"] for s in sessions}
assert all(s["split"]=="train" for s in sessions)
print("loaded", [s["subject"] for s in sessions], "cal", {s["subject"]: s["cal_trials"] for s in sessions})
# kernel on cued
trn = sessions
data_cued = [R.metrics_on_mask(s, s["dec"]["theta"], s["dec"]["amp"], s["cued_all"]) for s in trn]
print("data cued gs", np.nanmean([r["gain_slope"] for r in data_cued]), "delay", np.nanmean([r["delay_s"] for r in data_cued]))
# just check the known 0.12 kernel and alphas, plus one model eval
kp = (0.12, 0.0, 0.0)
for ses in trn:
    th, Rth = R.apply_oracle(ses, kp)
    o = R.metrics_on_mask(ses, th, Rth, ses["cal_mask"])
    d = R.metrics_on_mask(ses, ses["dec"]["theta"], ses["dec"]["amp"], ses["cal_mask"])
    a = R.fit_alpha(d["gain_slope"], o["gain_slope"])
    R.G_ALPHA[ses["subject"]] = a
    print("alpha", ses["subject"], a, "cal data/orc", d["gain_slope"], o["gain_slope"])
R.G_SPEED_REF = float(np.mean(np.concatenate([np.abs(s["om_fly"]) for s in trn])))
R.G_DA_CONST = R.G_SPEED_REF
print("calibrate CHEMFLY...")
cal = R.calibrate("CHEMFLY", 0)
print({c: {k: cal[c][k] for k in ("k","cal_ok","syn_ok")} for c in R.C_GRID})
ses = trn[0]
cfg = [dict(k=cal[0.5]["k"], pol=1.0, c=0.5)]
print("eval session fly", ses["subject"], "T", len(ses["t"]))
tdf, frows = R.eval_session("CHEMFLY", 0, cfg, ses, kp)
print("trial rows", len(tdf[0]), "fly zc", frows[0])
print("SMOKE OK in", time.time()-t0)
