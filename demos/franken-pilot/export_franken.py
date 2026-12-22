"""Export the MEGA Frankenstein graft for the drone simulator.

Builds the same graft mega_extra.py scores: fly CX, mouse, human, and the
extra public pieces, including fish and macaque. Writes franken.bin with
the signed weights already scaled to the graft spectral radius.

This is a reservoir export. It is not a claim that the grafted animals fly.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "regions" / "smart_franken"))

import mega_extra as M  # noqa: E402
import smart_franken as S  # noqa: E402

SEED = 0
# The scored graft uses leak 0.2 with delays. The drone step has no delay
# buffers, so the live demo uses leak 0.5, matching the fly pilot that
# already flies this course. Wiring and spectral radius stay the graft's.
LEAK = 0.5


def main() -> None:
    W, drive = M.build("MEGA_FIXED", SEED)
    W = W.tocsr()
    coo = W.tocoo()
    n = int(W.shape[0])
    if n > 65535:
        raise SystemExit(f"graft has {n} units; exporter stores indices as uint16")
    pre = coo.col.astype(np.uint16)
    post = coo.row.astype(np.uint16)
    weight = coo.data.astype(np.float32)

    names = list(M.BASE + M.EXTRA)
    sizes = [int(M.load_mod(name)[0].shape[0]) for name in names]
    offsets = np.cumsum([0] + sizes)
    pieces = []
    types = [""] * n
    fly_off = None
    for i, name in enumerate(names):
        start = int(offsets[i])
        stop = int(offsets[i + 1])
        pieces.append({"name": name, "start": start, "n": stop - start})
        z = np.load(M.DATA / f"{name}_module.npz", allow_pickle=True)
        if "cell_type" in z.files:
            labels = [str(t) for t in z["cell_type"].tolist()]
            types[start:stop] = labels
        if name == "fly_cx":
            fly_off = start

    epg = [
        i
        for i, label in enumerate(types)
        if fly_off is not None and label in {"EPG", "EPGt"}
    ]
    meta = {
        "source": "MEGA Frankenstein graft, seed 0, public modules",
        "n": n,
        "edges": int(len(pre)),
        "rho": S.RHO,
        "leak": LEAK,
        "seed": SEED,
        "drive": int(len(drive)),
        "pieces": pieces,
        "types": types,
        "epg": epg,
        "note": "Scored graft wiring. The drone readout is trained separately.",
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    out = HERE / "franken.bin"
    with out.open("wb") as f:
        f.write(b"FRNK0001")
        f.write(struct.pack("<II", n, len(pre)))
        f.write(struct.pack("<ff", LEAK, S.RHO))
        f.write(pre.astype("<u2").tobytes())
        f.write(post.astype("<u2").tobytes())
        f.write(weight.astype("<f4").tobytes())
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
    print(
        f"wrote {out} n={n} edges={len(pre)} pieces={len(pieces)} "
        f"epg={len(epg)} bytes={out.stat().st_size}"
    )


if __name__ == "__main__":
    main()
