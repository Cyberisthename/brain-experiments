#!/usr/bin/env python3
"""JARVIS-2 + NEURON-12 CLI.  nice -n 19 python3 /workspace/jarvis/neuron/neuron12_acquisition/chat.py [--script ...]"""
import os, sys
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from n12.live import JarvisN12
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--script", nargs="*"); ap.add_argument("--debug", action="store_true"); a = ap.parse_args()
j = JarvisN12(shadow_n11=True)
print(f"JARVIS-2+N12 ready ({j.diag['total_load_ms']/1000:.1f}s; N12 store {j.diag['n12']})")
turns = a.script if a.script is not None else iter(lambda: input("you> "), "/quit")
for u in turns:
    if u.strip() == "/new": j.new_session(); continue
    t = j.chat(u); print(f"YOU: {u}\nJARVIS: {t.response}" + (f"\n   [{t.act} | {t.decided_by} | {getattr(t,'n12',{}).get('speech_act')} | {t.latency_ms:.0f}ms]" if a.debug else ""))
