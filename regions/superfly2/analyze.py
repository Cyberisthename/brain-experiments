import json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu
H = os.path.dirname(os.path.abspath(__file__))
D = pd.read_json(os.path.join(H, "out", "eval.jsonl"), lines=True)
ORDER = ["SUPERFLY2", "SUPERFLY2_RANDWIRE", "EMPN+SCNC+ALL3+TR", "RANDMOD", "FLY"]
PUB = {"EMPN+SCNC+ALL3+TR": 0.637, "RANDMOD": 0.700, "FLY": 0.562}
rows = []
for a in ORDER:
    x = D[D.arm == a]
    rows.append(dict(arm=a, n=len(x), success=x.success.mean(), sd=x.success.std(), train_food=x.train_food_rate.mean(),
                     threat_loom=x.threat_hit_loom.mean(), steps=x.steps_to_food.mean(), wq=x.wq_final.mean(),
                     sec=x.sec.mean(), v2b_published=PUB.get(a, np.nan)))
T = pd.DataFrame(rows)
P = D.pivot_table(index="seed", columns="arm", values="success")
C = []
for b in ["EMPN+SCNC+ALL3+TR", "RANDMOD", "SUPERFLY2_RANDWIRE"]:
    x, y = P["SUPERFLY2"], P[b]
    d = x - y
    try:
        pw = float(wilcoxon(x, y, alternative="two-sided").pvalue) if (d != 0).any() else 1.0
    except ValueError:
        pw = 1.0
    pm = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
    C.append(dict(contrast=f"SUPERFLY2 vs {b}", mean_a=x.mean(), mean_b=y.mean(), delta=d.mean(),
                  seeds_a_better=int((d > 0).sum()), seeds_tied=int((d == 0).sum()), seeds_b_better=int((d < 0).sum()),
                  p_wilcoxon=pw, p_bonf=min(1, 3 * pw), p_mw=pm, p_mw_bonf=min(1, 3 * pm), sig=min(1, 3 * pw) < 0.05))
C = pd.DataFrame(C)
pd.set_option("display.width", 250)
print(T.round(3).to_markdown(index=False)); print(); print(C.round(4).to_markdown(index=False)); print(); print(P.round(3).to_markdown())
json.dump(dict(table=T.to_dict("records"), contrasts=C.to_dict("records"), per_seed=P.reset_index().to_dict("records")),
          open(os.path.join(H, "out", "summary.json"), "w"), indent=1, default=float)
