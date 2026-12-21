from __future__ import annotations
import os, sys, json
from multiprocessing import Pool
from pathlib import Path
import robust as R
OUT = Path(__file__).resolve().parent / "out"
JF = OUT / "noise.jsonl"
DONE = OUT / "noise.done"

def main():
    jobs = [(a, s) for a in R.ARMS for s in R.SEEDS]
    done = set()
    if JF.exists():
        for line in JF.open():
            try:
                r = json.loads(line)
                if r.get("error"): continue
                if r.get("test") == "noise_auc" and r.get("channel") == "input" and r.get("task") == "MC":
                    done.add((r["arm"], r["seed"]))
            except Exception:
                pass
    jobs = [j for j in jobs if j not in done]
    workers = int(os.environ.get("WORKERS", "2"))
    print(f"noise jobs={len(jobs)} skip={len(done)} workers={workers}", flush=True)
    with JF.open("a") as f:
        if workers <= 1 or len(jobs) <= 1:
            for j in jobs:
                for r in R._job_noise(j):
                    f.write(json.dumps(r, default=float) + "\n"); f.flush()
                print("done", j, flush=True)
        else:
            with Pool(workers) as pool:
                for rows in pool.imap_unordered(R._job_noise, jobs):
                    for r in rows: f.write(json.dumps(r, default=float) + "\n")
                    f.flush()
                    print("done", rows[0].get("arm"), rows[0].get("seed"), flush=True)
    DONE.write_text("ok\n"); print("noise batch done", flush=True)
if __name__ == "__main__":
    main()
