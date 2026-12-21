#!/usr/bin/env python3
"""Train-only smoke: decode, data metrics vs feasibility, one model session, one calib. Never opens flies 5/6."""
import os, sys, time
os.environ["COMPASS_STATE1_FAKE"] = "0"
sys.path.insert(0, "/workspace/flybrain/compass_fit/state1")
# prevent load of 5/6 by temporarily pointing DATA? we'll load via run_state1 after patching want
import run_state1 as R
# monkeypatch IDs so load_sessions cannot open 5/6
R.TEST_IDS = ()  # official IDs unchanged in the file; this is a smoke process only
R.FAKE = False

t0 = time.time()
print("loading train only...", flush=True)
sessions = R.load_sessions()
assert {s["subject"] for s in sessions} == {"1", "2", "3"}, {s["subject"] for s in sessions}
print("n sessions", len(sessions), "subjects", [s["subject"] for s in sessions])

ddf = R.data_trial_rows(sessions)
zc = ddf[ddf["contrast"] == 1]
print("n zc trials", len(zc))
print("data zc gs mean", float(zc["gain_slope"].mean()), "corr", float(zc["corr_w"].mean()))
print("per fly gs", zc.groupby("subject")["gain_slope"].mean().to_dict())
print("high R_off median", float(ddf[ddf["contrast"]==3]["R_off"].median()),
      "zero R_off median", float(ddf[ddf["contrast"]==1]["R_off"].median()))

# oracle at 0.16 s pure delay
kp = (0.16, 0.0, 0.0)
orc = R.oracle_trial_rows(sessions, kp)
oz = orc[orc["contrast"]==1]
print("oracle 0.16 gs", float(oz["gain_slope"].mean()), "corr", float(oz["corr_w"].mean()),
      "abs d", abs(float(oz["gain_slope"].mean())-float(zc["gain_slope"].mean())))

print("model init...", flush=True)
m = R.CM.Model("CHEMFLY", 0)
print("calib c=1...", flush=True)
# light calib
import numpy as np
k = np.array([1.0]); pol = np.array([1.0]); c = np.array([1.0])
g, Rv = R.syn_vel(m, k, pol, c, 1.0, 10.0, 3.0)[0]
print("syn vel k=1 w=1 gain", g, "R", Rv)

print("calibrate CHEMFLY...", flush=True)
cal = R.calibrate("CHEMFLY", 0)
print({c: {k: cal[c][k] for k in ("k","cal_gain","cal_R","cal_ok","syn_ok")} for c in R.C_GRID})

ses = sessions[0]
R.G_SPEED_REF = float(np.mean(np.abs(ses["om_fly"])))
R.G_DA_CONST = R.G_SPEED_REF
cfg = [dict(k=cal[1.0]["k"], pol=1.0, c=1.0)]
print("eval one train session one config, T", len(ses["t"]), flush=True)
t1 = time.time()
dfs = R.eval_session("CHEMFLY", 0, cfg, ses, kp)
print("eval_s", time.time()-t1, "trial rows", len(dfs[0]))
print(dfs[0][["trial","contrast","gain_slope","corr_w","R_off"]].to_string(index=False))
print("SMOKE OK in", time.time()-t0)
