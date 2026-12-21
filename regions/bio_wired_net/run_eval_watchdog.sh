#!/usr/bin/env bash
# Resume-safe eval: primary XOR+CHAR first, then NARMA; never redoes finished seeds.
set -u
cd "$(dirname "$0")"
mkdir -p out
LOG=out/eval.log
PIDFILE=out/eval.pid

count_done() {
  python3 - <<'PY'
import json
from pathlib import Path
p=Path("out/runs.jsonl")
rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
done=set((r["arm"],r["task"],r["seed"]) for r in rows)
arms=["EI_SBM","DEPTH","BOTH","RAND_MATCH","DENSE"]
seeds=list(range(1100,1112))
prim=sum(1 for a in arms for t in ("XOR","CHAR") for s in seeds if (a,t,s) in done)
full=sum(1 for a in arms for t in ("XOR","CHAR","NARMA") for s in seeds if (a,t,s) in done)
print(prim, full, len(rows))
PY
}

still_running() {
  if [[ -f "$PIDFILE" ]]; then
    local pid; pid=$(cat "$PIDFILE" 2>/dev/null || true)
    if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

launch() {
  local tasks="$1"
  echo "[$(date '+%F %T %Z')] launch tasks=$tasks" >> "$LOG"
  nice -n 5 python3 -u bio_wired_net.py --eval --workers 2 --tasks $tasks >> "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  echo "[$(date '+%F %T %Z')] pid=$(cat "$PIDFILE")" >> "$LOG"
}

# If an outside eval is already running, adopt it
if pgrep -f 'bio_wired_net.py --eval' >/dev/null 2>&1; then
  pid=$(pgrep -f 'bio_wired_net.py --eval' | head -1)
  echo "$pid" > "$PIDFILE"
  echo "[$(date '+%F %T %Z')] adopting existing pid=$pid" >> "$LOG"
fi

while true; do
  read PRIM FULL NROWS < <(count_done)
  echo "[$(date '+%F %T %Z')] progress primary=$PRIM/120 full=$FULL/180 rows=$NROWS" >> "$LOG"
  if [[ "$FULL" -ge 180 ]]; then
    echo "[$(date '+%F %T %Z')] COMPLETE full=180" >> "$LOG"
    nice -n 10 python3 analyze_bio_wired_net.py >> "$LOG" 2>&1 || true
    rm -f "$PIDFILE"
    exit 0
  fi
  if still_running; then
    sleep 60
    continue
  fi
  # choose phase
  if [[ "$PRIM" -lt 120 ]]; then
    launch "XOR CHAR"
  else
    launch "NARMA"
  fi
  sleep 30
done
