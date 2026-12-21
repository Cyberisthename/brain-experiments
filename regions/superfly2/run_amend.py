"""Amendment runner. `python3 run_amend.py eval` (or `python3 run_amend.py smoke`).

Resumable via jsonl. Official eval uses locked recipe + frozen PREREG_AMEND.md.
Set OUT_DIR, WORKERS, FLYBRAIN_ROOT, SMOKE as needed. Do not retune.
"""
import os, sys, json, hashlib, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT_DIR", os.path.join(H, "out_amend"))
os.makedirs(OUT, exist_ok=True)

EVAL_SEEDS = list(range(8))
SMOKE_SEEDS = [99]
ARMS = [
    "SUPERFLY2_MALE",
    "SUPERFLY2_MALE_RANDWIRE",
    "SUPERFLY3_RULES",
    "SUPERFLY3_RULES_RANDWIRE",
    "EMPN+SCNC+ALL3+TR",
    "RANDMOD",
    "FLY",
]
ORDER = {a: i for i, a in enumerate(ARMS)}
# slow arms first
for a in ("SUPERFLY2_MALE", "SUPERFLY2_MALE_RANDWIRE", "SUPERFLY3_RULES", "SUPERFLY3_RULES_RANDWIRE", "EMPN+SCNC+ALL3+TR"):
    ORDER[a] = 0 if "SUPERFLY" in a else 1
ORDER["RANDMOD"] = 2
ORDER["FLY"] = 2

RECIPE_PATH = os.path.join(H, "out", "recipe_lock.json")
PREREG_FREEZE = os.path.join(H, "PREREG_AMEND.freeze")


def _job(a):
    # Import inside the worker so each process has its own empn/superfly2 globals.
    # Re-apply the smoke budget here because maxtasksperchild=1 starts a fresh process.
    if os.environ.get("SMOKE") == "1":
        apply_smoke_budget()
    import amend as A
    return A.job(a)


def load_recipe():
    L = json.load(open(RECIPE_PATH))
    return dict(r_cx=L["r_cx"], dmax=L["dmax"], k_cx=L["k_cx"])


def write_rules_lock():
    import rules as RL
    freeze = open(PREREG_FREEZE).read().strip() if os.path.exists(PREREG_FREEZE) else ""
    lock = dict(RL.RULES_LOCK)
    lock["prereg_freeze"] = freeze
    lock["recipe"] = load_recipe()
    s = json.dumps({k: lock[k] for k in lock if k != "sha256"}, sort_keys=True)
    lock["sha256"] = hashlib.sha256(s.encode()).hexdigest()
    path = os.path.join(OUT, "rules_lock.json")
    if os.path.exists(path):
        prev = json.load(open(path))
        if prev.get("sha256") != lock["sha256"]:
            raise SystemExit(f"rules_lock.json already exists and differs: {path}")
        return lock
    json.dump(lock, open(path, "w"), indent=1)
    print("WROTE", path, "sha256", lock["sha256"], flush=True)
    return lock


def apply_smoke_budget():
    """Tiny episode budget for a packaging smoke test. Not an eval. Leftover seed only."""
    import superfly2 as S
    S.E.NTRAIN = 3
    S.E.NEVAL = 2
    # v2b multiplies NTRAIN by NTRAIN_MUL (2) -> 6 train + 2 eval episodes
    print("SMOKE budget: NTRAIN", S.E.NTRAIN, "NEVAL", S.E.NEVAL, "NTRAIN_MUL", S.V.NTRAIN_MUL, flush=True)


def run(jobs, path):
    have = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            have.add((r["arm"], r["seed"], json.dumps(r.get("cfg", {}), sort_keys=True)))
    def key(j):
        arm, seed, kw = j
        cfg = {k: v for k, v in kw.items() if k != "save"}
        return (arm, seed, json.dumps(cfg, sort_keys=True))
    jobs = [j for j in jobs if key(j) not in have]
    print("jobs", len(jobs), "out", path, flush=True)
    if not jobs:
        return
    W = int(os.environ.get("WORKERS", "1"))
    W = max(1, min(W, len(jobs)))
    with Pool(W, maxtasksperchild=1) as P, open(path, "a") as fh:
        for r in P.imap_unordered(_job, jobs, chunksize=1):
            # drop bulky rule arrays if any slipped in
            fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            print(r["arm"], r["seed"], round(r["success"], 3), round(r["sec"]), "s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    smoke = cmd == "smoke" or os.environ.get("SMOKE") == "1"
    if smoke:
        os.environ["SMOKE"] = "1"
        apply_smoke_budget()
        seeds = SMOKE_SEEDS
        done_name = "smoke.done"
        eval_name = "smoke.jsonl"
    else:
        seeds = EVAL_SEEDS
        done_name = "eval.done"
        eval_name = "eval.jsonl"
    lock = write_rules_lock()
    kw = lock["recipe"]
    # Build / cache the male circuit in the parent before workers start.
    if not smoke or True:
        import amend as A
        t0 = time.time()
        W, grp, IX, CXT, info = A.male_circuit()
        print("male circuit N", info.get("N"), "nnz", info.get("nnz"),
              "unmatched", round(float(info.get("frac_unmatched", 0)), 4),
              "sec", round(time.time() - t0, 1), flush=True)
    J = []
    for s in seeds:
        for a in ARMS:
            k = dict(kw) if a.startswith("SUPERFLY") else {}
            if a in ("SUPERFLY2_MALE", "SUPERFLY3_RULES") and s == 0 and not smoke:
                k["save"] = True
            J.append((a, s, k))
    J.sort(key=lambda j: (ORDER[j[0]], j[1]))
    run(J, os.path.join(OUT, eval_name))
    open(os.path.join(OUT, done_name), "w").write("ok\n")
    print("DONE", cmd, flush=True)
