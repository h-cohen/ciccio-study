#!/usr/bin/env bash
# Spec x4_grabmyo: GrabMyo Q1-Q4 in order, then the best GrabMyo probe on WISDM.
# Writes the incremental report after every probe (src/x4_grabmyo.py does it).
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python -m src.x4_grabmyo --datasets grabmyo --probes Q1-Q4 --threads 12

BEST=$(uv run python - <<'PY'
import glob, json
rows = []
for p in glob.glob('results/raw_x4/grabmyo_Q*_s0/metrics.json'):
    m = json.load(open(p))
    if m['probe'] in ('Q1', 'Q2', 'Q3') and not m['dry_run']:
        rows.append(m)
order = {'Q1': 0, 'Q2': 1, 'Q3': 2}
best_base = max(rows, key=lambda m: (m['val_acc_ext'], -order[m['probe']]))
rows4 = [json.load(open(p)) for p in glob.glob('results/raw_x4/grabmyo_Q4_s0/metrics.json')]
best = best_base['probe']
if rows4 and not rows4[0]['dry_run'] and rows4[0]['val_acc_ext'] > best_base['val_acc_ext']:
    best = 'Q4'
print(best)
PY
)
echo "[x4] best GrabMyo probe by val acc: $BEST"

if [ "$BEST" = "Q4" ]; then
  # Q4's base is re-selected on WISDM val (never test)
  uv run python -m src.x4_grabmyo --datasets wisdm --probes Q1-Q4 --threads 12
else
  uv run python -m src.x4_grabmyo --datasets wisdm --probes "$BEST" --threads 12
fi
echo "[x4] all done"
