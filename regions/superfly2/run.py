"""Runner. `python3 run.py tune` then `python3 run.py eval`. Resumable via jsonl."""
import os, sys, json, hashlib
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "out")
TUNE_SEEDS = [90, 91, 92]; EVAL_SEEDS = list(range(8))
DMAX = 3; K_CX = 32; RCX_GRID = [0.5, 0.7, 0.85]
ARMS = ["SUPERFLY2", "SUPERFLY2_RANDWIRE", "EMPN+SCNC+ALL3+TR", "RANDMOD", "FLY"]
W = int(os.environ.get("WORKERS", 3))


def _job(a):
    import superfly2 as S
    return S.job(a)


def run(jobs, path):
    have = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); have.add((r["arm"], r["seed"], json.dumps(r["cfg"], sort_keys=True)))
    jobs = [j for j in jobs if (j[0], j[1], json.dumps({k: v for k, v in j[2].items() if k != "save"}, sort_keys=True)) not in have]
    print("jobs", len(jobs), flush=True)
    with Pool(W, maxtasksperchild=1) as P, open(path, "a") as fh:
        for r in P.imap_unordered(_job, jobs, chunksize=1):
            fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            print(r["arm"], r["seed"], r["cfg"], round(r["success"], 3), round(r["sec"]), "s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tune":
        J = [("SUPERFLY2", s, dict(r_cx=rc, dmax=DMAX, k_cx=K_CX)) for rc in RCX_GRID for s in TUNE_SEEDS]
        run(J, os.path.join(OUT, "tune.jsonl"))
        import pandas as pd
        T = pd.read_json(os.path.join(OUT, "tune.jsonl"), lines=True)
        T["r_cx"] = T.cfg.apply(lambda c: c["r_cx"])
        m = T.groupby("r_cx").success.mean().sort_index()
        best = float(m[m == m.max()].index.min())   # tie -> smaller r_cx (closer to v2b)
        lock = dict(r_cx=best, dmax=DMAX, k_cx=K_CX, tune_means={str(k): float(v) for k, v in m.items()})
        s = json.dumps(lock, sort_keys=True)
        lock["sha256"] = hashlib.sha256(s.encode()).hexdigest()
        json.dump(lock, open(os.path.join(OUT, "recipe_lock.json"), "w"), indent=1)
        print("LOCKED", lock, flush=True)
    elif cmd == "eval":
        L = json.load(open(os.path.join(OUT, "recipe_lock.json")))
        kw = dict(r_cx=L["r_cx"], dmax=L["dmax"], k_cx=L["k_cx"])
        J = []
        for s in EVAL_SEEDS:
            for a in ARMS:
                k = dict(kw) if a.startswith("SUPERFLY2") else {}
                if a == "SUPERFLY2" and s == 0: k["save"] = True
                J.append((a, s, k))
        # slow arms first
        order = {"SUPERFLY2": 0, "SUPERFLY2_RANDWIRE": 0, "EMPN+SCNC+ALL3+TR": 1, "RANDMOD": 2, "FLY": 2}
        J.sort(key=lambda j: order[j[0]])
        run(J, os.path.join(OUT, "eval.jsonl"))
        open(os.path.join(OUT, "eval.done"), "w").write("ok\n")
