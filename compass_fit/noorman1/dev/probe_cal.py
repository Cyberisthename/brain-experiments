#!/usr/bin/env python3
"""Train-only probes of α windows / kernel styles. Does not open held-out flies."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from dev.feasibility_train import (
    TRAIN_IDS, TRIM_S, TURN_TH, ALPHA_LO, ALPHA_HI, ORACLE_TOL,
    D_GRID, FILTERS, FIT_SCALE_GS, FIT_SCALE_DELAY,
    load_train, gs_corr, apply_oracle, metrics, delay_s,
)
import run_experiment as v1

def set_sign(flies, sign=-1.0):
    for fl in flies:
        for tr in fl["trials"]:
            # load_train stored +rotate; apply sign once
            if tr.get("_signed"):
                continue
            tr["om_fly"] = sign * tr["om_fly"]
            tr["_signed"] = True

def masks(tr, cal_mode):
    tt = tr["t"]; t0 = tt[0]
    raw = tt >= t0 + TRIM_S
    if cal_mode == "A_all":
        cal = raw if tr["is_A"] else np.zeros(len(tt), dtype=bool)
        ev = raw & (~cal)  # B–E only
        early_label, late_label = "B", "E"
        early = ev if tr["label"]=="B" else np.zeros(len(tt), dtype=bool)
        late = ev if tr["label"]=="E" else np.zeros(len(tt), dtype=bool)
    elif cal_mode == "A_5min":
        cal = raw & (tt < t0 + TRIM_S + 300.0) if tr["is_A"] else np.zeros(len(tt), dtype=bool)
        ev = raw & (~cal)
        early = ev if tr["is_A"] else np.zeros(len(tt), dtype=bool)  # rest of A (~15 min)
        # last 15 min of E
        if tr["label"]=="E":
            late = raw & (tt >= tt[-1] - 900.0)
        else:
            late = np.zeros(len(tt), dtype=bool)
    elif cal_mode == "A_2min":
        cal = raw & (tt < t0 + TRIM_S + 120.0) if tr["is_A"] else np.zeros(len(tt), dtype=bool)
        ev = raw & (~cal)
        early = ev if tr["is_A"] else np.zeros(len(tt), dtype=bool)
        if tr["label"]=="E":
            late = raw & (tt >= tt[-1] - (ev.sum()*tr["dt"] if tr["is_A"] else 900))
        else:
            late = np.zeros(len(tt), dtype=bool)
    else:
        raise ValueError(cal_mode)
    return cal, ev, early, late

def oracle_for(flies, kp, cal_mode, alphas=None):
    recs = []
    for fl in flies:
        a = 1.0 if alphas is None else alphas[fl["fly_id"]]
        for tr in fl["trials"]:
            cal, ev, early, late = masks(tr, cal_mode)
            th, Ro = apply_oracle(tr["t"], a*tr["om_fly"], float(tr["phase"][0]), tr["dt"], kp)
            om_b = v1.omega_from_angle(th, tr["t"])
            for name, m in (("cal", cal), ("ev", ev), ("early", early), ("late", late),
                            ("A", ev if tr["label"]=="A" else np.zeros(len(tr["t"]), bool)),
                            ("B", ev if tr["label"]=="B" else np.zeros(len(tr["t"]), bool)),
                            ("C", ev if tr["label"]=="C" else np.zeros(len(tr["t"]), bool)),
                            ("D", ev if tr["label"]=="D" else np.zeros(len(tr["t"]), bool)),
                            ("E", ev if tr["label"]=="E" else np.zeros(len(tr["t"]), bool))):
                if name in "ABCDE" and tr["label"] != name:
                    continue
                rec = metrics(om_b, tr["om_fly"], Ro, tr["t"], m)  # vs unscaled
                rec.update(fly=fl["fly_id"], trial=tr["label"], window=name, n_mask=int(m.sum()))
                recs.append(rec)
    return pd.DataFrame(recs)

def data_for(flies, cal_mode):
    recs = []
    for fl in flies:
        for tr in fl["trials"]:
            cal, ev, early, late = masks(tr, cal_mode)
            for name, m in (("cal", cal), ("ev", ev), ("early", early), ("late", late)):
                rec = metrics(tr["om_bump"], tr["om_fly"], tr["R"], tr["t"], m)
                rec.update(fly=fl["fly_id"], trial=tr["label"], window=name, n_mask=int(m.sum()))
                recs.append(rec)
            if tr["label"] in list("ABCDE"):
                rec = metrics(tr["om_bump"], tr["om_fly"], tr["R"], tr["t"], ev if not (cal_mode=="A_all" and tr["is_A"]) else ev)
                # for A_all, trial A ev is empty; still record trial-level on raw-trim for slopes? skip A
                rec = metrics(tr["om_bump"], tr["om_fly"], tr["R"], tr["t"], (tr["t"]>=tr["t"][0]+TRIM_S) & (~cal) if cal_mode!="A_all" or not tr["is_A"] else np.zeros(len(tr["t"]), bool))
                rec.update(fly=fl["fly_id"], trial=tr["label"], window="trial_ev", n_mask=int(((tr["t"]>=tr["t"][0]+TRIM_S)&(~cal)).sum() if not (cal_mode=="A_all" and tr["is_A"]) else 0))
                recs.append(rec)
    return pd.DataFrame(recs)

def fit_kernel(flies, cal_mode, family="full"):
    ddf = data_for(flies, cal_mode)
    ev = ddf[ddf.window=="ev"]
    # mean of per-fly means of trial ev — but ev rows are per trial; take trial rows with n_mask>0
    ev = ev[ev.n_mask>=100]
    data_fly = ev.groupby("fly")[["gain_slope","delay_s"]].mean()
    dgs = float(data_fly.gain_slope.mean()); ddl = float(data_fly.delay_s.mean())
    filts = FILTERS if family=="full" else ((0.0, 0.0),)
    best = None
    for d in D_GRID:
        for ton, toff in filts:
            kp = (d, ton, toff)
            odf = oracle_for(flies, kp, cal_mode, alphas=None)
            oev = odf[(odf.window=="ev") & (odf.n_mask>=100)]
            ofly = oev.groupby("fly")[["gain_slope","delay_s"]].mean()
            gs = float(ofly.gain_slope.mean()); dl = float(ofly.delay_s.mean())
            loss = ((gs-dgs)/FIT_SCALE_GS)**2 + ((dl-ddl)/FIT_SCALE_DELAY)**2
            rec = dict(d=d, tau_on=ton, tau_off=toff, gs=gs, dl=dl, dgs=dgs, ddl=ddl, loss=loss)
            if best is None or (loss, d, ton, toff) < (best["loss"], best["d"], best["tau_on"], best["tau_off"]):
                best = rec
    return best, dgs, ddl

def alphas_from(flies, kp, cal_mode, min_orc=0.05):
    odf = oracle_for(flies, kp, cal_mode, alphas=None)
    ddf = data_for(flies, cal_mode)
    out = {}
    for fid in TRAIN_IDS:
        d = ddf[(ddf.fly==fid)&(ddf.window=="cal")&(ddf.n_mask>0)]
        o = odf[(odf.fly==fid)&(odf.window=="cal")&(odf.n_mask>0)]
        if len(d)==0 or len(o)==0:
            out[fid]=1.0; continue
        dg, og = float(d.iloc[0].gain_slope), float(o.iloc[0].gain_slope)
        nt = int(d.iloc[0].n_turn)
        if np.isfinite(og) and abs(og) >= min_orc and np.isfinite(dg) and nt >= 30:
            a = float(np.clip(dg/og, ALPHA_LO, ALPHA_HI))
        else:
            a = 1.0
        out[fid]=a
        print(f"    α fly {fid}: cal data={dg:.3f} orc={og:.3f} n_turn={nt} α={a:.3f}")
    return out

def s1_report(flies, kp, cal_mode, alphas, tag):
    odf = oracle_for(flies, kp, cal_mode, alphas=alphas)
    ddf = data_for(flies, cal_mode)
    ev_d = ddf[(ddf.window=="ev")&(ddf.n_mask>=100)]
    ev_o = odf[(odf.window=="ev")&(odf.n_mask>=100)]
    rows=[]
    for fid in TRAIN_IDS:
        dmean = ev_d[ev_d.fly==fid].gain_slope.mean()
        omean = ev_o[ev_o.fly==fid].gain_slope.mean()
        ocw = ev_o[ev_o.fly==fid].corr_w.mean()
        de = ddf[(ddf.fly==fid)&(ddf.window=="early")&(ddf.n_mask>0)]
        dl = ddf[(ddf.fly==fid)&(ddf.window=="late")&(ddf.n_mask>0)]
        oe = odf[(odf.fly==fid)&(odf.window=="early")&(odf.n_mask>0)]
        ol = odf[(odf.fly==fid)&(odf.window=="late")&(odf.n_mask>0)]
        ok = bool(np.isfinite(omean) and abs(omean-dmean)<=ORACLE_TOL and ocw>0)
        rec=dict(fly=fid, data=dmean, orc=omean, d=omean-dmean, corr=ocw, ok=ok)
        if len(de) and len(dl) and len(oe) and len(ol):
            rec.update(data_dgs=float(dl.iloc[0].gain_slope-de.iloc[0].gain_slope),
                       orc_dgs=float(ol.iloc[0].gain_slope-oe.iloc[0].gain_slope),
                       data_dR=float(dl.iloc[0].R_mean-de.iloc[0].R_mean),
                       orc_dR=float(ol.iloc[0].R_mean-oe.iloc[0].R_mean),
                       data_dd=float(dl.iloc[0].drift_still-de.iloc[0].drift_still),
                       orc_dd=float(ol.iloc[0].drift_still-oe.iloc[0].drift_still))
        rows.append(rec)
        print(f"    fly {fid}: data={dmean:.3f} orc={omean:.3f} Δ={omean-dmean:+.3f} corr={ocw:.3f} ok={ok}")
    mean_o=float(np.nanmean([r["orc"] for r in rows])); mean_d=float(np.nanmean([r["data"] for r in rows]))
    med=float(np.nanmedian([abs(r["d"]) for r in rows])); n_ok=sum(r["ok"] for r in rows)
    S1m=abs(mean_o-mean_d)<=ORACLE_TOL and np.nanmean([r["corr"] for r in rows])>0
    print(f"  {tag}: mean data={mean_d:.3f} orc={mean_o:.3f} |Δ|={abs(mean_o-mean_d):.3f} med|Δ|={med:.3f} n_ok={n_ok}/5  S1_mean={S1m} S1_med={med<=ORACLE_TOL} S1_maj={n_ok>=4} -> {S1m and med<=ORACLE_TOL and n_ok>=4}")
    return rows

def main():
    flies = load_train(); set_sign(flies, -1.0)
    variants = [
        ("A_all", "full"),
        ("A_all", "pure"),
        ("A_5min", "full"),
        ("A_5min", "pure"),
    ]
    for cal_mode, fam in variants:
        print(f"\n======== {cal_mode} / kernel={fam} ========")
        best, dgs, ddl = fit_kernel(flies, cal_mode, fam)
        kp = (best["d"], best["tau_on"], best["tau_off"])
        print(f"  kernel {kp} loss={best['loss']:.3f} orc_gs={best['gs']:.3f} data_gs={dgs:.3f} orc_del={best['dl']:.3f} data_del={ddl:.3f}")
        alphas = alphas_from(flies, kp, cal_mode, min_orc=0.05)
        s1_report(flies, kp, cal_mode, alphas, tag=f"{cal_mode}/{fam}")
        # also α with min_orc=0.2 like state2 (fallback 1)
        print("  -- α fallback |gs_orc|<0.2 -> 1 --")
        alphas2 = alphas_from(flies, kp, cal_mode, min_orc=0.2)
        s1_report(flies, kp, cal_mode, alphas2, tag=f"{cal_mode}/{fam}/min0.2")

if __name__ == "__main__":
    main()
