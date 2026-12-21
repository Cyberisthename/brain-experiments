"""Render one test episode of trained SUPERFLY2 seed 0. Episode chosen in advance: first eval episode (400)."""
import os, sys, pickle, numpy as np
sys.path.insert(0, "/workspace/flybrain/regions/empn")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle
H = os.path.dirname(os.path.abspath(__file__))
B = pickle.load(open(os.path.join(H, "out", "trained_SUPERFLY2_seed0.pkl"), "rb"))
ep = B["traj"][0]; S = 7
wall = {(3, c) for c in range(S)} - {(3, 3), (3, 6), (3, 0)}
zone = {(2, 3), (3, 3), (4, 3)}
pos = ep["pos"]; n = len(pos)
fps = 12; hold = max(1, int(np.ceil(14 * fps / max(1, n))))
fig, ax = plt.subplots(figsize=(6, 6.6), dpi=110)
def draw(i):
    ax.clear(); ax.set_xlim(-0.5, S - 0.5); ax.set_ylim(S - 0.5, -0.5); ax.set_aspect("equal"); ax.axis("off")
    for r in range(S):
        for c in range(S):
            col = "#f4f1e8"
            if (r, c) in wall: col = "#333"
            if (r, c) == (3, 0): col = "#7aa8d6" if ep["door"] else "#333"
            if (r, c) in zone: col = "#f2b2a8" if ep["loom"] else "#f7e0d9"
            ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fc=col, ec="#ccc"))
    fr, fc = ep["food"]; ax.add_patch(Circle((fc, fr), 0.28, fc="#3fae49")); ax.text(fc, fr + .42, "food", ha="center", fontsize=8)
    if ep["loom"]: ax.text(3, 2.0, "THREAT\n(loom)", ha="center", va="center", fontsize=8, color="#a11")
    tr = np.array([(c, r) for r, c in pos[:i + 1]], float)
    if len(tr) > 1: ax.plot(tr[:, 0], tr[:, 1], "-", color="#e08a00", lw=3, alpha=.7)
    r, c = pos[i]; ax.add_patch(Circle((c, r), 0.22, fc="#222")); ax.plot([c - .25, c + .25], [r - .1, r - .1], color="#9cf", lw=4, alpha=.8)
    end = "" if i < n - 1 else {"food": "  — got the food!", "threat": "  — hit the threat", "timeout": "  — timed out"}.get(ep["why"], "")
    ax.set_title(f"Super Fly 2 (seed 0), test episode {ep['ep']}\nstep {i}/{n - 1}{end}", fontsize=11)
w = FFMpegWriter(fps=fps)
with w.saving(fig, os.path.join(H, "superfly2.mp4"), dpi=110):
    for i in range(n):
        draw(i)
        for _ in range(hold if i < n - 1 else 2 * fps): w.grab_frame()
draw(n - 1); fig.savefig(os.path.join(H, "superfly2_last_frame.png"))
print("episode", ep["ep"], "steps", n - 1, "outcome", ep["why"], "frames/step", hold)
