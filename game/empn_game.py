#!/usr/bin/env python3
"""Train v2b SUPER FLY and RANDMOD (seed 0, tau=0.85) and render a maze video.

Does not edit empn_v2b.py / empn.py — imports run_fixed and monkeypatches
Env/Fly only in this process to record the first 4 eval episodes.
"""
from __future__ import annotations
import os, sys, json, time, pickle, argparse
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

GAME = Path("/workspace/flybrain/game")
EMPN_DIR = Path("/workspace/flybrain/regions/empn")
sys.path.insert(0, str(EMPN_DIR))

import numpy as np

SEED = 0
TAU = 0.85
# First 4 eval episodes (NTRAIN*2 = 400). Locked in PLAN.md.
RECORD_EPS = {400, 401, 402, 403}
SUPER = "EMPN+SCNC+ALL3+TR"
RAND = "RANDMOD"
GROUPS = ("CX", "DN", "PAM", "PPL", "OA", "ORN")

# ---------------------------------------------------------------------------
# Recording hooks
# ---------------------------------------------------------------------------

_REC = None  # set to a Recorder or None


class Recorder:
    def __init__(self, agent: str):
        self.agent = agent
        self.cur_ep = None
        self.episodes = {}
        self._ep = None
        self._pending_action = None

    def on_reset(self, env, ep):
        self.cur_ep = int(ep)
        if ep not in RECORD_EPS:
            self._ep = None
            return
        self._ep = {
            "ep": int(ep),
            "food": tuple(int(x) for x in env.food),
            "odour": bool(env.odour),
            "loom": bool(env.loom),
            "door": bool(env.door),
            "start": tuple(int(x) for x in env.pos),
            "walls": [tuple(int(x) for x in p) for p in sorted(env.wall)],
            "zone": [tuple(int(x) for x in p) for p in sorted(E.ZONE)],
            "S": int(E.S),
            "steps": [],
        }
        self.episodes[ep] = self._ep
        self._record_frame(env, action=None, reward=0.0, done=False, why="reset")

    def on_step(self, env, a, o, r, done, why):
        if self._ep is None:
            return
        self._record_frame(env, action=int(a), reward=float(r),
                           done=bool(done), why=why)

    def on_fly(self, fly):
        if self._ep is None or not self._ep["steps"]:
            return
        fr = self._ep["steps"][-1]
        if "act" in fr:
            return
        x = fly.x
        means = {}
        for gname in GROUPS:
            ix = E.IX.get(gname)
            if ix is not None and len(ix):
                means[gname] = float(x[ix].mean())
        fr["act"] = means
        # cheap DN snapshot (evenly subsampled) for a sparkline inset
        dn = E.IX.get("DN")
        if dn is not None and len(dn):
            take = dn[::max(1, len(dn) // 32)][:32]
            fr["dn32"] = np.tanh(x[take]).astype(np.float32)

    def _record_frame(self, env, action, reward, done, why):
        fr = dict(
            t=int(env.t),
            pos=(int(env.pos[0]), int(env.pos[1])),
            action=action,
            reward=float(reward),
            done=bool(done),
            why=why,
            entered_zone=bool(env.entered_zone),
        )
        self._ep["steps"].append(fr)


# Import empn only after circuit exists; then patch.
import empn as E
import empn_v2b as V

_OrigEnv, _OrigFly = E.Env, E.Fly


class RecEnv(_OrigEnv):
    def reset(self, ep):
        o = super().reset(ep)
        if _REC is not None:
            _REC.on_reset(self, ep)
        return o

    def step(self, a):
        o, r, done, why = super().step(a)
        if _REC is not None:
            _REC.on_step(self, a, o, r, done, why)
        return o, r, done, why


class RecFly(_OrigFly):
    def step(self, o, reward_in=0.0, threat_in=0.0, extra=None):
        phi = super().step(o, reward_in, threat_in, extra)
        if _REC is not None:
            _REC.on_fly(self)
        return phi


E.Env = RecEnv
E.Fly = RecFly
assert V.E.Env is RecEnv and V.E.Fly is RecFly


def train_one(agent: str):
    global _REC
    use_tr = agent.endswith("+TR")
    rec = Recorder(agent)
    _REC = rec
    t0 = time.time()
    print(f"=== train {agent} seed={SEED} tau={TAU} use_tr={use_tr} ===", flush=True)
    out = V.run_fixed(agent, SEED, use_tr, TAU)
    out.pop("curve", None)
    sec = time.time() - t0
    out["sec_this_run"] = sec
    payload = dict(result=out, episodes=rec.episodes, agent=agent, seed=SEED, tau=TAU)
    path = GAME / f"traj_{agent.replace('+', '_')}.pkl"
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    _REC = None
    print(f"saved {path} success={out.get('success')} sec={sec:.1f}", flush=True)
    # also a tiny json summary
    summ = {k: out[k] for k in out if k != "curve"}
    (GAME / f"summary_{agent.replace('+', '_')}.json").write_text(json.dumps(summ, indent=2, default=float))
    return path, out


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

def _load_traj(agent):
    path = GAME / f"traj_{agent.replace('+', '_')}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def _episode_frames(blob, ep):
    return blob["episodes"][ep]


def render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrow, Wedge
    from matplotlib.collections import LineCollection
    import matplotlib.gridspec as gridspec

    super_b = _load_traj(SUPER)
    rand_b = _load_traj(RAND)
    eps = sorted(RECORD_EPS)
    # flatten frames with a 6-frame pause between episodes
    PAUSE = 6

    # Align by episode so both sides show the same maze at the same time.
    def pack_aligned():
        seq_s, seq_r = [], []
        for ep in eps:
            evs = super_b["episodes"][ep]
            evr = rand_b["episodes"][ep]
            ns, nr = len(evs["steps"]), len(evr["steps"])
            L = max(ns, nr)
            for i in range(L):
                frs = evs["steps"][min(i, ns - 1)]
                frr = evr["steps"][min(i, nr - 1)]
                seq_s.append((ep, i, frs, evs, i >= ns))
                seq_r.append((ep, i, frr, evr, i >= nr))
            for _ in range(PAUSE):
                seq_s.append((ep, L - 1, evs["steps"][-1], evs, True))
                seq_r.append((ep, L - 1, evr["steps"][-1], evr, True))
        return seq_s, seq_r

    seq_s, seq_r = pack_aligned()
    n = len(seq_s)

    # fps so duration is ~14–18 s
    dur = 16.0
    fps = max(6, min(20, int(round(n / dur))))
    if fps < 1:
        fps = 8

    fig = plt.figure(figsize=(13.6, 7.2), dpi=110, facecolor="#0b1020")
    gs = gridspec.GridSpec(2, 2, height_ratios=[5.2, 1.15], hspace=0.22, wspace=0.12,
                           left=0.04, right=0.98, top=0.88, bottom=0.05)
    ax_s = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    ax_is = fig.add_subplot(gs[1, 0])
    ax_ir = fig.add_subplot(gs[1, 1])

    title = fig.suptitle("", color="#f2f4ff", fontsize=14, fontweight="bold", y=0.97)
    sub = fig.text(0.5, 0.915, "", ha="center", color="#9aa3c7", fontsize=8.5)

    S = E.S
    ZONE = set(E.ZONE)

    def draw_board(ax, ev, fr, trail, color, name, hold):
        ax.clear()
        ax.set_facecolor("#12182c")
        ax.set_xlim(-0.55, S - 0.45)
        ax.set_ylim(S - 0.45, -0.55)  # row 0 at top
        ax.set_aspect("equal")
        ax.axis("off")
        # board
        for r in range(S):
            for c in range(S):
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1,
                                       facecolor="#1a2340", edgecolor="#2a3558", lw=0.8))
        # threat zone
        loom = ev["loom"]
        zcol = "#7a1f2e" if loom else "#3a3040"
        zedge = "#ff4d5a" if loom else "#6a4a58"
        for (zr, zc) in ev["zone"]:
            ax.add_patch(Rectangle((zc - 0.5, zr - 0.5), 1, 1,
                                   facecolor=zcol, edgecolor=zedge, lw=1.6, alpha=0.85))
        if loom:
            ax.text(3, 3, "LOOM", ha="center", va="center", color="#ffd6da",
                    fontsize=7, fontweight="bold", alpha=0.85)
        # walls
        door_open = ev["door"]
        for (wr, wc) in ev["walls"]:
            ax.add_patch(Rectangle((wc - 0.5, wr - 0.5), 1, 1,
                                   facecolor="#0a0d16", edgecolor="#44506e", lw=1.0))
        # door gap at (3,0)
        if door_open:
            ax.add_patch(Rectangle((-0.5, 3 - 0.5), 1, 1, facecolor="#163324",
                                   edgecolor="#3ecf7a", lw=1.4, linestyle="-"))
            ax.text(0, 3, "DOOR", ha="center", va="center", color="#b6ffd0", fontsize=5.5)
        else:
            ax.add_patch(Rectangle((-0.5, 3 - 0.5), 1, 1, facecolor="#2a1a12",
                                   edgecolor="#c47a3a", lw=1.6))
            ax.text(0, 3, "SHUT", ha="center", va="center", color="#ffd0a8", fontsize=5.5)
        # safe gap label
        ax.text(6, 3, "SAFE", ha="center", va="center", color="#8ec8ff", fontsize=5.5, alpha=0.7)
        # food
        fr_, fc_ = ev["food"]
        got = fr["why"] == "food"
        food_col = "#ffe566" if not got else "#6a6330"
        ax.add_patch(Circle((fc_, fr_), 0.28, facecolor=food_col, edgecolor="#fff4b0", lw=1.2, zorder=4))
        if ev["odour"]:
            ax.add_patch(Circle((fc_, fr_), 0.42, facecolor="none", edgecolor="#ffe566",
                                lw=1.0, linestyle="--", alpha=0.7, zorder=4))
        # trail
        if len(trail) >= 2:
            ys = [p[0] for p in trail]
            xs = [p[1] for p in trail]
            ax.plot(xs, ys, color=color, lw=2.0, alpha=0.55, zorder=5, solid_capstyle="round")
        # fly
        pr, pc = fr["pos"]
        ax.add_patch(Circle((pc, pr), 0.27, facecolor=color, edgecolor="white", lw=1.1, zorder=6))
        # heading from last action
        a = fr.get("action")
        if a is not None:
            dr, dc = E.MOVES[a]
            ax.annotate("", xy=(pc + 0.38 * dc, pr + 0.38 * dr),
                        xytext=(pc, pr),
                        arrowprops=dict(arrowstyle="-|>", color="white", lw=1.1),
                        zorder=7)
        # chips
        chips = []
        chips.append(("ODOUR" if ev["odour"] else "no odour",
                      "#ffe566" if ev["odour"] else "#5a6178"))
        chips.append(("LOOM" if ev["loom"] else "no loom",
                      "#ff6b78" if ev["loom"] else "#5a6178"))
        chips.append(("door open" if ev["door"] else "door shut",
                      "#3ecf7a" if ev["door"] else "#c47a3a"))
        ax.set_title(name, color=color, fontsize=12, fontweight="bold", pad=6)
        # status line
        why = fr.get("why")
        msg = f"ep {ev['ep']}   step {fr['t']}"
        if why == "food":
            msg += "   GOT FOOD"
        elif why == "threat":
            msg += "   HIT THREAT"
        elif why == "timeout":
            msg += "   TIME OUT"
        elif hold and why not in ("reset", None):
            msg += f"   ({why})"
        ax.text(3, S - 0.15, msg, ha="center", va="top", color="#d5dbf0", fontsize=8)

    def draw_inset(ax, ev, fr, color, trail_acts):
        ax.clear()
        ax.set_facecolor("#0b1020")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        act = fr.get("act") or {}
        names = [g for g in GROUPS if g in act]
        if not names:
            ax.text(0.5, 0.5, "no activity recorded", ha="center", va="center",
                    color="#6a738f", fontsize=8)
            return
        # group-mean bars (centered around 0, scaled)
        n = len(names)
        vals = np.array([act[g] for g in names], float)
        scale = max(0.15, float(np.max(np.abs(vals))) if vals.size else 0.15)
        for i, (g, v) in enumerate(zip(names, vals)):
            y = 0.18 + (n - 1 - i) * (0.72 / max(n, 1))
            ax.text(0.02, y, g, va="center", ha="left", color="#9aa3c7", fontsize=7)
            ax.add_patch(Rectangle((0.16, y - 0.06), 0.50, 0.12,
                                   facecolor="#1a2340", edgecolor="#2a3558", lw=0.6))
            mid = 0.16 + 0.25
            w = 0.25 * float(np.clip(v / scale, -1, 1))
            ax.add_patch(Rectangle((mid if w >= 0 else mid + w, y - 0.06),
                                   abs(w), 0.12, facecolor=color, alpha=0.85, lw=0))
        # PAM vs PPL valence sparkline over the episode
        if trail_acts:
            pam = np.array([t.get("PAM", 0) for t in trail_acts], float)
            ppl = np.array([t.get("PPL", 0) for t in trail_acts], float)
            val = pam - ppl
            if len(val) >= 2:
                xs = 0.72 + 0.26 * np.linspace(0, 1, len(val))
                ys = 0.5 + 0.32 * np.tanh(val / (np.std(val) + 1e-3))
                ax.plot(xs, ys, color=color, lw=1.3)
                ax.text(0.85, 0.12, "PAM−PPL", ha="center", color="#9aa3c7", fontsize=6.5)

    # trails built incrementally
    trail_s, trail_r = [], []
    acts_s, acts_r = [], []
    last_ep_s = last_ep_r = None

    def grab(seq, idx, trail, acts, last_ep):
        ep, i, fr, ev, hold = seq[idx]
        if ep != last_ep:
            trail.clear(); acts.clear()
            last_ep = ep
        pos = fr["pos"]
        if not trail or trail[-1] != pos:
            trail.append(pos)
        if fr.get("act"):
            acts.append(fr["act"])
        return ev, fr, hold, last_ep

    # precompute nothing; update per frame
    def render_frame(k):
        nonlocal last_ep_s, last_ep_r
        evs, frs, hs, last_ep_s = grab(seq_s, k, trail_s, acts_s, last_ep_s)
        evr, frr, hr, last_ep_r = grab(seq_r, k, trail_r, acts_r, last_ep_r)
        draw_board(ax_s, evs, frs, trail_s, "#5ee0c0", "SUPER FLY   EMPN+SCNC+ALL3+TR", hs)
        draw_board(ax_r, evr, frr, trail_r, "#ffb14a", "RANDOM-WIRED   RANDMOD", hr)
        draw_inset(ax_is, evs, frs, "#5ee0c0", acts_s)
        draw_inset(ax_ir, evr, frr, "#ffb14a", acts_r)
        title.set_text("Super fly vs random-wired module  ·  food-seeking maze")
        sub.set_text("Same maze, food, loom and door for both  ·  trained as in EMPN v2b (seed 0, τ=0.85)  ·  "
                     "RANDMOD was the higher-scoring arm in the published 8-seed table")

    # PNG at locked time: step 8 of episode 400, or last frame of that ep
    def png_index():
        target_ep, target_t = 400, 8
        best = 0
        for k, (ep, i, fr, ev, hold) in enumerate(seq_s):
            if hold:
                continue
            if ep == target_ep and fr["t"] <= target_t:
                best = k
            if ep == target_ep and fr["t"] >= target_t:
                return k
        return best

    k_png = png_index()
    render_frame(k_png)
    png_path = GAME / "fly_game_frame.png"
    fig.savefig(png_path, facecolor=fig.get_facecolor())
    print("wrote", png_path, "frame", k_png, flush=True)

    # reset trails and render video from start
    trail_s.clear(); trail_r.clear(); acts_s.clear(); acts_r.clear()
    last_ep_s = last_ep_r = None

    mp4 = GAME / "fly_game.mp4"
    from matplotlib.animation import FFMpegWriter
    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    print(f"rendering {n} frames at {fps} fps ({n/fps:.1f}s) -> {mp4}", flush=True)
    with writer.saving(fig, str(mp4), dpi=110):
        for k in range(n):
            render_frame(k)
            writer.grab_frame()
            if k % 25 == 0:
                print(f"  frame {k}/{n}", flush=True)
    plt.close(fig)
    print("wrote", mp4, "size", mp4.stat().st_size, flush=True)
    return str(mp4), str(png_path), dict(n_frames=n, fps=fps, seconds=n / fps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "train-super", "train-rand", "render", "all"])
    args = p.parse_args()
    GAME.mkdir(exist_ok=True)
    if args.cmd in ("train", "all"):
        # sequential to keep memory modest
        train_one(SUPER)
        train_one(RAND)
    elif args.cmd == "train-super":
        train_one(SUPER)
    elif args.cmd == "train-rand":
        train_one(RAND)
    if args.cmd in ("render", "all"):
        render()


if __name__ == "__main__":
    main()
