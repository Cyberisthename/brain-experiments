#!/bin/bash
cd /workspace/flybrain/regions/superfly2
WORKERS=5 python3 -u run.py tune > tune.log 2>&1 && WORKERS=5 python3 -u run.py eval > eval.log 2>&1
echo "exit $?" >> eval.log
