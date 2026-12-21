"""Collect teacher flights in the simulator and fit the fly-brain stick readout."""
from __future__ import annotations

import argparse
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
    Xb = np.hstack([X, np.ones((len(X), 1))])
    gram = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    return np.linalg.solve(gram, Xb.T @ Y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seconds", type=float, default=70)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--mode", choices=["teacher", "fly"], default="teacher")
    ap.add_argument("--dagger", action="store_true", help="Also collect states visited by the fly-brain readout")
    args = ap.parse_args()

    httpd = serve(HERE, args.port)
    url = f"http://127.0.0.1:{args.port}/index.html"
    if args.mode == "teacher":
        url += "?collect=1&pilot=teacher"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(url, wait_until="networkidle")
            page.wait_for_function("() => window.__flyPilotStatus && window.__flyPilotStatus().ready", timeout=30000)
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
                samples = page.evaluate("() => window.__flyCollectDump()")
                if args.dagger:
                    fly = browser.new_page(viewport={"width": 1280, "height": 900})
                    fly.goto(
                        f"http://127.0.0.1:{args.port}/index.html?collect=1&pilot=fly",
                        wait_until="networkidle",
                    )
                    fly.wait_for_function(
                        "() => window.__flyPilotStatus && window.__flyPilotStatus().ready",
                        timeout=30000,
                    )
                    fly.wait_for_timeout(int(args.seconds * 1000))
                    extra = fly.evaluate("() => window.__flyCollectDump()")
                    print("dagger samples", 0 if not extra else len(extra), fly.evaluate("() => window.__flyPilotStatus()"))
                    samples = list(samples or []) + list(extra or [])
                    fly.close()
                if not samples or len(samples) < 200:
                    raise SystemExit(f"too few samples: {0 if not samples else len(samples)}")
                X = np.array([s["x"] for s in samples], dtype=np.float64)
                Y = np.array([s["y"] for s in samples], dtype=np.float64)
                split = int(len(X) * 0.8)
                B = ridge(X[:split], Y[:split], args.lam)
                pred = np.hstack([X[split:], np.ones((len(X) - split, 1))]) @ B
                mse = float(np.mean((pred - Y[split:]) ** 2))
                print(f"samples {len(X)} holdout_mse {mse:.4f} rings {status.get('rings')}")
                # Store as [out][feature] to match fly-pilot.js
                weights = B.T.astype("<f4").reshape(-1)
                out = HERE / "readout.bin"
                with out.open("wb") as f:
                    f.write(b"FLYRD001")
                    f.write(struct.pack("<II", X.shape[1] + 1, 4))
                    f.write(weights.tobytes())
                print("wrote", out, "bytes", out.stat().st_size)
            browser.close()
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
