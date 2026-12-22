"""Collect teacher flights in the simulator and fit the Frankenstein stick readout."""
from __future__ import annotations

import argparse
import base64
import struct
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


def serve(directory: Path, port: int) -> ThreadingHTTPServer:
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, fmt, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """Return weights shaped [features+1, outputs]. Uses the dual form when wide."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    n, d = Xb.shape
    if d > n:
        gram = Xb @ Xb.T
        gram.flat[:: n + 1] += lam
        alpha = np.linalg.solve(gram, Y)
        return Xb.T @ alpha
    gram = Xb.T @ Xb + lam * np.eye(d)
    return np.linalg.solve(gram, Xb.T @ Y)


def open_pilot(browser, url: str):
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.goto(url, wait_until="domcontentloaded", timeout=120000)
    page.wait_for_function(
        "() => window.__flyPilotStatus && window.__flyPilotStatus().ready",
        timeout=120000,
    )
    return page


def write_readout(X: np.ndarray, Y: np.ndarray, lam: float) -> float:
    split = int(len(X) * 0.8)
    B = ridge(X[:split], Y[:split], lam)
    pred = np.hstack([X[split:], np.ones((len(X) - split, 1))]) @ B
    mse = float(np.mean((pred - Y[split:]) ** 2))
    weights = B.T.astype("<f4").reshape(-1)
    out = HERE / "readout.bin"
    with out.open("wb") as f:
        f.write(b"FRNKRD01")
        f.write(struct.pack("<II", X.shape[1] + 1, 4))
        f.write(weights.tobytes())
    print("wrote", out, "bytes", out.stat().st_size)
    return mse


def collect_samples(page) -> tuple[np.ndarray, np.ndarray]:
    info = page.evaluate("() => window.__flyCollectInfo()")
    n = int(info["n"])
    count = int(info["count"])
    if count <= 0 or n <= 0:
        raise SystemExit(f"no samples: {info}")
    xs = []
    ys = []
    step = 40
    for start in range(0, count, step):
        raw = base64.b64decode(page.evaluate("(s) => window.__flyCollectChunk(s.start, s.count)", {"start": start, "count": step}))
        packed = np.frombuffer(raw, dtype="<f4")
        width = n + 4
        if packed.size % width:
            raise SystemExit("collect chunk size mismatch")
        block = packed.reshape(-1, width)
        xs.append(block[:, :n].astype(np.float64))
        ys.append(block[:, n:].astype(np.float64))
    return np.vstack(xs), np.vstack(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seconds", type=float, default=70)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--mode", choices=["teacher", "fly"], default="teacher")
    ap.add_argument("--dagger", action="store_true", help="Also collect states visited by the Frankenstein readout")
    args = ap.parse_args()

    httpd = serve(HERE, args.port)
    url = f"http://127.0.0.1:{args.port}/index.html"
    if args.mode == "teacher":
        url += "?collect=1&pilot=teacher"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = open_pilot(browser, url)
            if args.mode == "fly":
                page.click('button[data-mode="fly"]')
            page.wait_for_timeout(int(args.seconds * 1000))
            status = page.evaluate("() => window.__flyPilotStatus()")
            sample = page.evaluate(
                """() => {
                  const f = document.getElementById('sim').contentWindow;
                  return f && f.__flySample ? f.__flySample : null;
                }"""
            )
            print("status", status)
            print("sim", sample)
            if args.mode == "teacher":
                X, Y = collect_samples(page)
                if len(X) < 200:
                    raise SystemExit(f"too few samples: {len(X)}")
                mse = write_readout(X, Y, args.lam)
                print(f"teacher samples {len(X)} holdout_mse {mse:.4f} rings {status.get('rings')}")
                if args.dagger:
                    fly = open_pilot(
                        browser,
                        f"http://127.0.0.1:{args.port}/index.html?collect=1&pilot=fly",
                    )
                    fly.wait_for_timeout(int(args.seconds * 1000))
                    extra_x, extra_y = collect_samples(fly)
                    print("dagger samples", len(extra_x), fly.evaluate("() => window.__flyPilotStatus()"))
                    X = np.vstack([X, extra_x])
                    Y = np.vstack([Y, extra_y])
                    fly.close()
                    mse = write_readout(X, Y, args.lam)
                    print(f"dagger refit samples {len(X)} holdout_mse {mse:.4f}")
            browser.close()
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
