#!/usr/bin/env python3
"""Trainable bio-wired rate RNN. Prereg: PREREG_bio_wired_net.md (frozen before eval)."""
from __future__ import annotations
import os, json, time, math, argparse
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
FIGS = HERE / "figs"; FIGS.mkdir(exist_ok=True)
DATA = HERE / "data"

FRAC_E = 0.5916521739130435
EI_DENS = {
    (-1, -1): 0.05329380104015534,
    (-1,  1): 0.025838593792407914,
    ( 1, -1): 0.03148563776994593,
    ( 1,  1): 0.03885880278037141,
}
GRAPH_SEED = 7
N = 512
DMAX = 5
XOR_D = 5
TUNE_SEEDS = [90, 91, 92]
EVAL_SEEDS = list(range(1100, 1112))
ARMS = ["EI_SBM", "DEPTH", "BOTH", "RAND_MATCH", "DENSE"]
PRIMARY_TASKS = ["XOR", "CHAR"]
SECONDARY_TASKS = ["NARMA"]

DEFAULT_HP = dict(
    lr=5e-3, leak=0.5, epochs=80, steps_per_epoch=3, trunc=32, batch_xor=64, batch_narma=32,
    batch_char=64, seq_xor=24, seq_narma=80, seq_char=64, n_xor_train=2048,
    n_narma_train=512, char_train_chars=40000, wd=0.0, emb_dim=32,
)

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)

def _sample_block_edges(g, pre, post, dens):
    if len(pre) == 0 or len(post) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    same = np.array_equal(pre, post)
    n_pos = len(pre) * len(post) - (len(pre) if same else 0)
    n_e = int(round(dens * max(n_pos, 1)))
    if n_e <= 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    rows, cols = [], []
    got = 0
    chunk = max(n_e * 3, 1000)
    while got < n_e:
        rr = g.choice(pre, size=chunk, replace=True)
        cc = g.choice(post, size=chunk, replace=True)
        ok = rr != cc
        rr, cc = rr[ok], cc[ok]
        take = min(n_e - got, len(rr))
        rows.append(rr[:take]); cols.append(cc[:take])
        got += take
    return np.concatenate(rows)[:n_e], np.concatenate(cols)[:n_e]

def build_ei_sbm(n=N, seed=GRAPH_SEED):
    g = np.random.default_rng(seed)
    n_E = int(round(FRAC_E * n))
    sign = np.ones(n, dtype=np.int8); sign[n_E:] = -1
    g.shuffle(sign)
    props = {"L2/3": 0.70, "L4": 0.14, "L5": 0.10, "L6": 0.06}
    layer = np.array(["L2/3"] * n, dtype=object)
    order = g.permutation(n); cut = 0
    for L, p in props.items():
        k = int(round(p * n)); layer[order[cut:cut+k]] = L; cut += k
    idx_E = np.where(sign == 1)[0]; idx_I = np.where(sign == -1)[0]
    class_idx = {1: idx_E, -1: idx_I}
    rows, cols, esign = [], [], []
    for a in (1, -1):
        for b in (1, -1):
            rr, cc = _sample_block_edges(g, class_idx[a], class_idx[b], EI_DENS[(a, b)])
            rows.append(rr); cols.append(cc); esign.append(np.full(len(rr), a, dtype=np.int8))
    rows = np.concatenate(rows); cols = np.concatenate(cols); esign = np.concatenate(esign)
    key = rows.astype(np.int64) * n + cols
    _, keep = np.unique(key, return_index=True)
    rows, cols, esign = rows[keep], cols[keep], esign[keep]
    return dict(rows=rows, cols=cols, esign=esign, sign=sign, layer=layer, n=n, nnz=len(rows))

def bfs_depth(n, rows, cols, sources):
    adj = [[] for _ in range(n)]
    for r, c in zip(rows, cols):
        adj[int(r)].append(int(c))
    depth = np.full(n, -1, dtype=np.int32)
    from collections import deque
    q = deque()
    for s in sources:
        depth[int(s)] = 0; q.append(int(s))
    while q:
        u = q.popleft()
        for v in adj[u]:
            if depth[v] < 0:
                depth[v] = depth[u] + 1; q.append(v)
    mx = int(depth[depth >= 0].max()) if (depth >= 0).any() else 0
    depth[depth < 0] = mx + 1
    return depth

def delays_from_depth(depth, dmax=DMAX):
    mx = max(int(depth.max()), 1)
    return (1 + np.rint((depth.astype(float) / mx) * (dmax - 1))).astype(np.int32)

def edge_delays_from_pre(rows, depth, dmax=DMAX):
    return delays_from_depth(depth, dmax)[rows]

def build_rand_match(template, seed):
    g = np.random.default_rng(seed + 999)
    n = template["n"]; nnz = template["nnz"]
    sign = template["sign"].copy()
    rows = np.empty(nnz, dtype=np.int64); cols = np.empty(nnz, dtype=np.int64)
    got = 0; seen = set()
    while got < nnz:
        r = int(g.integers(0, n)); c = int(g.integers(0, n))
        if r == c: continue
        k = r * n + c
        if k in seen: continue
        seen.add(k); rows[got] = r; cols[got] = c; got += 1
    esign = sign[rows]
    return dict(rows=rows, cols=cols, esign=esign, sign=sign, layer=template["layer"], n=n, nnz=nnz)

def make_wiring(arm, seed_eval):
    tmpl = build_ei_sbm(N, GRAPH_SEED)
    if arm == "EI_SBM":
        w = tmpl
        delays = np.ones(w["nnz"], dtype=np.int32)
    elif arm == "DEPTH":
        w = build_rand_match(tmpl, seed_eval + 12345)
        depth = bfs_depth(w["n"], w["rows"], w["cols"], np.where(w["layer"] == "L4")[0])
        delays = edge_delays_from_pre(w["rows"], depth)
    elif arm == "BOTH":
        w = tmpl
        depth = bfs_depth(w["n"], w["rows"], w["cols"], np.where(w["layer"] == "L4")[0])
        delays = edge_delays_from_pre(w["rows"], depth)
    elif arm == "RAND_MATCH":
        w = build_rand_match(tmpl, seed_eval)
        delays = np.ones(w["nnz"], dtype=np.int32)
    elif arm == "DENSE":
        nnz = tmpl["nnz"]
        nd = max(8, int(round(math.sqrt(nnz))))
        return dict(kind="dense", n=nd, nnz=nd * nd)
    else:
        raise KeyError(arm)
    return dict(kind="sparse", n=w["n"], nnz=w["nnz"], rows=w["rows"], cols=w["cols"],
                esign=w["esign"], delays=delays)

class SparseDelayRNN(nn.Module):
    def __init__(self, wiring, n_in, leak, out_dim, dmax=DMAX, emb_dim=0, vocab=0):
        super().__init__()
        self.kind = wiring["kind"]
        self.leak = leak
        self.dmax = dmax
        self.use_emb = emb_dim > 0 and vocab > 0
        if self.use_emb:
            self.emb = nn.Embedding(vocab, emb_dim)
            n_in_eff = emb_dim
        else:
            self.emb = None
            n_in_eff = n_in
        if self.kind == "dense":
            self.n = wiring["n"]
            self.W = nn.Parameter(0.05 * torch.randn(self.n, self.n))
        else:
            self.n = wiring["n"]
            self.register_buffer("rows", torch.as_tensor(wiring["rows"], dtype=torch.long))
            self.register_buffer("cols", torch.as_tensor(wiring["cols"], dtype=torch.long))
            self.register_buffer("esign", torch.as_tensor(wiring["esign"], dtype=torch.float32))
            self.register_buffer("delays", torch.as_tensor(wiring["delays"], dtype=torch.long))
            self.raw_mag = nn.Parameter(torch.full((wiring["nnz"],), -1.5))  # softplus(-1.5)~0.20
        self.Win = nn.Parameter(0.5 * torch.randn(self.n, n_in_eff))
        self.b = nn.Parameter(torch.zeros(self.n))
        self.gain = nn.Parameter(torch.tensor(5.0))
        self.readout = nn.Linear(self.n, out_dim)

    def _recurrent(self, hist):
        if self.kind == "dense":
            return hist[1] @ self.W.t()
        mag = F.softplus(self.raw_mag) * self.gain.abs().clamp_min(1e-3)
        w = mag * self.esign
        batch = hist.shape[1]
        out = hist.new_zeros(batch, self.n)
        for d in range(1, self.dmax + 1):
            m = self.delays == d
            if not bool(m.any()):
                continue
            # rows=pre, cols=post (from SBM builder); activity flows pre → post
            src = hist[d][:, self.rows[m]] * w[m]
            out.index_add_(1, self.cols[m], src)
        return out

    def forward_sequence(self, u):
        if self.use_emb:
            T, B = u.shape
        else:
            T, B, _ = u.shape
        x = u.new_zeros(B, self.n) if not self.use_emb else torch.zeros(B, self.n, device=u.device)
        if self.use_emb:
            x = torch.zeros(B, self.n, device=u.device, dtype=torch.float32)
        else:
            x = torch.zeros(B, self.n, device=u.device, dtype=u.dtype)
        hist = torch.zeros(self.dmax + 1, B, self.n, device=u.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            hist = torch.roll(hist, 1, dims=0)
            hist[1] = x
            rec = self._recurrent(hist)
            ut = self.emb(u[t]) if self.use_emb else u[t]
            drive = ut @ self.Win.t() + self.b
            x = (1 - self.leak) * x + self.leak * torch.tanh(rec + drive)
            outs.append(self.readout(x))
        return torch.stack(outs, 0)

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

_CHAR_CACHE = {}
def load_alice():
    if "t" not in _CHAR_CACHE:
        text = (DATA / "alice.txt").read_text(errors="ignore")
        chars = sorted(set(text))
        stoi = {c: i for i, c in enumerate(chars)}
        _CHAR_CACHE.update(text=text, chars=chars, stoi=stoi, V=len(chars))
    return _CHAR_CACHE

def make_xor_batch(d, seq_len, batch, rng):
    T = seq_len
    u = rng.integers(0, 2, size=(T, batch, 1)).astype(np.float32)
    y = np.zeros((T, batch, 1), dtype=np.float32)
    for t in range(d, T):
        y[t] = np.logical_xor(u[t] > 0.5, u[t - d] > 0.5).astype(np.float32)
    mask = np.zeros((T, batch), dtype=np.float32); mask[d:] = 1.0
    return torch.from_numpy(u), torch.from_numpy(y), torch.from_numpy(mask)

def make_narma_batch(seq_len, batch, rng):
    T = seq_len
    u = rng.uniform(0, 0.5, size=(T, batch, 1)).astype(np.float32)
    y = np.zeros((T, batch, 1), dtype=np.float32)
    for b in range(batch):
        for t in range(10, T - 1):
            y[t + 1, b, 0] = (0.3 * y[t, b, 0] + 0.05 * y[t, b, 0] * y[t - 9:t + 1, b, 0].sum()
                              + 1.5 * u[t - 9, b, 0] * u[t, b, 0] + 0.1)
    mask = np.zeros((T, batch), dtype=np.float32); mask[20:] = 1.0
    return torch.from_numpy(u), torch.from_numpy(y), torch.from_numpy(mask)

def make_char_batch(seq_len, batch, start_limit, rng):
    C = load_alice()
    text = C["text"][:start_limit]
    stoi = C["stoi"]
    u = np.zeros((seq_len, batch), dtype=np.int64)
    y = np.zeros((seq_len, batch), dtype=np.int64)
    for b in range(batch):
        s = 0 if len(text) <= seq_len + 1 else int(rng.integers(0, len(text) - seq_len - 1))
        chunk = text[s:s + seq_len + 1]
        for t in range(seq_len):
            u[t, b] = stoi[chunk[t]]
            y[t, b] = stoi[chunk[t + 1]]
    return torch.from_numpy(u), torch.from_numpy(y)

def eval_metric(model, task, seed, hp, n_batches=4):
    rng = np.random.default_rng(seed)
    metrics = []
    model.eval()
    with torch.no_grad():
        for _ in range(n_batches):
            if task == "XOR":
                u, y, mask = make_xor_batch(XOR_D, hp["seq_xor"], hp["batch_xor"], rng)
                logits = model.forward_sequence(u).squeeze(-1)
                pred = (logits > 0).float(); target = y.squeeze(-1); m = mask
                acc = ((pred == target).float() * m).sum() / m.sum().clamp_min(1.0)
                metrics.append(float(acc.item()))
            elif task == "NARMA":
                u, y, mask = make_narma_batch(hp["seq_narma"], hp["batch_narma"], rng)
                pred = model.forward_sequence(u).squeeze(-1)
                target = y.squeeze(-1); m = mask
                mse = (((pred - target) ** 2) * m).sum() / m.sum().clamp_min(1.0)
                var = (((target - target.mean()) ** 2) * m).sum() / m.sum().clamp_min(1.0)
                metrics.append(float(torch.sqrt(mse / var.clamp_min(1e-8)).item()))
            else:
                u, y = make_char_batch(hp["seq_char"], hp["batch_char"], hp["char_train_chars"], rng)
                pred = model.forward_sequence(u)
                ce = F.cross_entropy(pred.reshape(-1, pred.shape[-1]), y.reshape(-1))
                metrics.append(float(ce.item()))
    return float(np.mean(metrics))

def train_task(arm, task, seed, hp, epochs=None, record_curve=True):
    set_seed(seed)
    epochs = epochs if epochs is not None else hp["epochs"]
    wiring = make_wiring(arm, seed)
    if task == "XOR":
        n_in, out_dim, emb_dim, vocab = 1, 1, 0, 0
    elif task == "NARMA":
        n_in, out_dim, emb_dim, vocab = 1, 1, 0, 0
    elif task == "CHAR":
        C = load_alice(); n_in, out_dim = hp["emb_dim"], C["V"]
        emb_dim, vocab = hp["emb_dim"], C["V"]
    else:
        raise KeyError(task)
    model = SparseDelayRNN(wiring, n_in, hp["leak"], out_dim, emb_dim=emb_dim, vocab=vocab)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    curve = []; rng = np.random.default_rng(seed + 17); best = None
    steps = int(hp.get("steps_per_epoch", 1))
    for ep in range(epochs):
        model.train()
        last_loss = None
        for _step in range(steps):
            if task == "XOR":
                u, y, mask = make_xor_batch(XOR_D, hp["seq_xor"], hp["batch_xor"], rng)
                logits = model.forward_sequence(u).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, y.squeeze(-1), reduction="none")
                loss = (loss * mask).sum() / mask.sum().clamp_min(1.0)
            elif task == "NARMA":
                u, y, mask = make_narma_batch(hp["seq_narma"], hp["batch_narma"], rng)
                pred = model.forward_sequence(u).squeeze(-1)
                loss = (((pred - y.squeeze(-1)) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)
            else:
                u, y = make_char_batch(hp["seq_char"], hp["batch_char"], hp["char_train_chars"], rng)
                pred = model.forward_sequence(u)
                loss = F.cross_entropy(pred.reshape(-1, pred.shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            last_loss = loss
        model.eval()
        with torch.no_grad():
            metric = eval_metric(model, task, seed + 1000 + ep, hp, n_batches=2)
        curve.append({"epoch": ep, "train_loss": float(last_loss.item()), "metric": metric})
        if task == "XOR":
            best = metric if best is None else max(best, metric)
        else:
            best = metric if best is None else min(best, metric)
    final = eval_metric(model, task, seed + 777, hp, n_batches=6)
    return dict(arm=arm, task=task, seed=seed, metric=final, best_epoch_metric=best,
                n_params=count_params(model), nnz=int(wiring["nnz"]), n_hidden=int(wiring["n"]),
                curve=curve if record_curve else [])

def tune():
    grid = [
        dict(DEFAULT_HP, lr=1e-3, leak=0.5, epochs=8),
        dict(DEFAULT_HP, lr=3e-3, leak=0.5, epochs=8),
        dict(DEFAULT_HP, lr=5e-3, leak=0.35, epochs=8),
    ]
    scores = []
    for i, hp in enumerate(grid):
        vals = []
        for arm in ("EI_SBM", "RAND_MATCH"):
            for s in TUNE_SEEDS:
                r_xor = train_task(arm, "XOR", s, hp, epochs=hp["epochs"], record_curve=False)
                r_ch = train_task(arm, "CHAR", s, hp, epochs=6, record_curve=False)
                vals.append(r_xor["metric"] - 0.05 * r_ch["metric"])
                print(f"  tune{i} {arm} seed{s} xor={r_xor['metric']:.3f} char={r_ch['metric']:.3f}", flush=True)
        scores.append((float(np.mean(vals)), i, hp))
        print("tune", i, "score", scores[-1][0], flush=True)
    scores.sort(reverse=True)
    best = dict(scores[0][2]); best["epochs"] = 60
    OUT.mkdir(exist_ok=True)
    (OUT / "hparams.json").write_text(json.dumps(best, indent=2))
    print("froze hparams", best, flush=True)
    return best

def load_hp():
    p = OUT / "hparams.json"
    return json.loads(p.read_text()) if p.exists() else dict(DEFAULT_HP)

def _worker(arm, task, seed, hp):
    t0 = time.time()
    r = train_task(arm, task, seed, hp, record_curve=True)
    r["wall_s"] = time.time() - t0
    return r

def run_eval(arms=None, tasks=None, seeds=None, workers=2):
    hp = load_hp()
    arms = arms or ARMS
    tasks = tasks or (PRIMARY_TASKS + SECONDARY_TASKS)
    seeds = seeds or EVAL_SEEDS
    jobs = [(a, t, s) for a in arms for t in tasks for s in seeds]
    jf = OUT / "runs.jsonl"
    done = set()
    if jf.exists():
        for line in jf.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done.add((r["arm"], r["task"], r["seed"]))
    todo = [j for j in jobs if j not in done]
    print(f"jobs {len(jobs)} todo {len(todo)} workers {workers}", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = {ex.submit(_worker, a, t, s, hp): (a, t, s) for a, t, s in todo}
        for fut in as_completed(futs):
            r = fut.result()
            with open(jf, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{r['arm']} {r['task']} seed={r['seed']} metric={r['metric']:.4f} {r['wall_s']:.1f}s", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True); FIGS.mkdir(exist_ok=True)
    if args.smoke:
        hp = dict(DEFAULT_HP, epochs=2, batch_xor=16, batch_char=16, batch_narma=8, seq_narma=40)
        for arm in ("EI_SBM", "RAND_MATCH", "DENSE"):
            for task in ("XOR", "CHAR"):
                r = train_task(arm, task, 90, hp, epochs=2)
                print("smoke", r["arm"], r["task"], r["metric"], r["n_params"], flush=True)
        return
    if args.tune:
        tune()
    if args.eval:
        run_eval(args.arms, args.tasks, args.seeds, workers=args.workers)

if __name__ == "__main__":
    main()
