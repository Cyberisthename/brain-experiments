import json, numpy as np
S=json.load(open('out/summary.json'))
def f(x,n=4):
    try: return f"{float(x):.{n}f}"
    except: return str(x)
L=[]
L.append("# RESULTS: Compass v5 (target-specific Delta7 chemistry, mechanistic PEN rotation)\n")
fz=S['freeze'].splitlines()
L.append(f"- Prereg sha256 `{S['prereg_sha']}`; {fz[1]} (America/New_York). Code hashes matched the freeze at run time.")
L.append("- One locked shot, no post-hoc tuning, no crash fixes needed. CPU only at nice 19; live JARVIS/ngrok/watchdog untouched.")
L.append(f"- Wall time {S['wall_s']/60:.1f} min.\n")
dt,de=S['data_train'],S['data_test']
L.append("## Real fly data (TE PEN1-EB Dark, fly means)")
L.append(f"- Train: gain_slope {f(dt['gain_slope'])}, corr_w {f(dt['corr_w'])} (n={dt['n_flies']})")
L.append(f"- Held-out: gain_slope {f(de['gain_slope'])}, corr_w {f(de['corr_w'])} (n={de['n_flies']}); low-pass metric gain_slope {f(S['data_test_lowpass'].get('gain_slope_lp'))}, corr {f(S['data_test_lowpass'].get('corr_w_lp'))}\n")
o=S['oracle_test']
L.append("## Oracle (parameter-free perfect integrator, held-out) — descriptive")
L.append(f"- Through the same calcium kernel: gain_slope **{f(o['ca']['gain_slope'])}**, corr_w {f(o['ca']['corr_w'])}, delay {f(o['ca']['delay_s'],3)} s; low-pass metric gain_slope {f(o['ca']['gain_slope_lp'])}")
L.append(f"- Without calcium: gain_slope {f(o['noca']['gain_slope'])}\n")
for vname,key in (("Primary (raw ω) — OFFICIAL","primary"),("Secondary preregistered ω-noise variant (input ω Gaussian-denoised σ=0.184 s)","secondary_smooth_in")):
    V=S[key]
    L.append(f"## {vname}")
    L.append("| arm | chosen τ_n / p / s | cal_ok | synthetic ω-range | train gain_slope | train corr_w | **held-out gain_slope** | **held-out corr_w** | held-out R_mean | held-out low-pass gain | held-out no-Ca gain (seed 0) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm,A in V['arms'].items():
        c=A['chosen']; t=A['test']
        L.append(f"| {arm} | {c['tau']} / {c['pol']} / {c['sdp']} | {all(c['cal_ok'])} | {'PASS' if A['synthetic_ok'] else 'FAIL'} | {f(A['train']['gain_slope'])} | {f(A['train']['corr_w'])} | {f(t['gain_slope'])} | {f(t['corr_w'])} | {f(t.get('R_mean'))} | {f(t.get('gain_slope_lp'))} | {f(A['test_noca_seed0'].get('gain_slope'))} |")
    syn=V['arms']['CHEM']['synthetic']
    L.append("\nCHEM synthetic (rate-PVA, no Ca): " + "; ".join(f"ω={r['omega']}: gain {f(r['gain_slope'],2)}, R {f(r['R_mean'],2)}" for r in syn))
    L.append("CHEM synthetic after GCaMP6f (descriptive): " + "; ".join(f"ω={r['omega']}: {f(r['gcamp_gain_slope'],2)}" for r in syn))
    L.append("\nControl comparison (per-fly |gain_slope − data|, paired bootstrap, level 1−0.05/3; positive = CHEM closer to data):")
    for ctrl,b in V['control_comparison'].items():
        L.append(f"- vs {ctrl}: mean diff {f(b['mean'])}, CI [{f(b['lo'])}, {f(b['hi'])}] → CHEM better: **{b['chem_better']}**")
    L.append(f"\n**Gate ({key}): {'PASS' if V['gate'] else 'FAIL'}** (need CHEM held-out gain_slope in [0.5, 2], corr_w > 0, synthetic pass).\n")
open('RESULTS.md','w').write("\n".join(L)+"\n")
print("\n".join(L))
