#!/usr/bin/env bash
# N3-WISDM finish (PREREG_N3_WISDM.md): assemble the 25 confirmatory runs into
# results/raw_n3w/wisdm_o<o>_s<s>/metrics.json.
#
#   - seeds 1-4: converted from the x25 runner outputs in
#     results/raw_x25/wisdm_F2_H3_o<o>_s<s>/metrics.json (marked seed <s>)
#   - seed 0: copied/converted from the existing x25 results
#     results/raw_x25/wisdm_F2_H3_o<o>_s0/metrics.json (marked seed 0, reused)
#
# Read-only on the x25 results; writes only under results/raw_n3w/.  No source
# code is modified.  uv only.
set -u
cd "$(dirname "$0")/.." || exit 1

uv run python - <<'PY'
import json, shutil
from pathlib import Path

root = Path("results")
src_dir = root / "raw_x25"
dst = root / "raw_n3w"

for o in range(5):
    for s in range(5):
        src = src_dir / f"wisdm_F2_H3_o{o}_s{s}" / "metrics.json"
        if not src.is_file():
            print(f"MISSING {src}")
            continue
        m = json.loads(src.read_text())
        assert m["feature"] == "F2" and m["head"] == "H3", (src, m["feature"], m["head"])
        assert int(m["order_idx"]) == o and int(m["seed"]) == s, src
        m["stage"] = "n3_confirmatory"
        m["config"] = "F2 + H3 (PREREG_N3_WISDM.md)"
        m["prereg"] = "PREREG_N3_WISDM.md"
        m["seed"] = int(s)
        m["order_idx"] = int(o)
        m["note_seed0"] = ("reused x25 exploration run, included in the "
                           "confirmatory means per PREREG_N3_WISDM.md"
                           if s == 0 else "new confirmatory run")
        out_dir = dst / f"wisdm_o{o}_s{s}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
        print(f"ok wisdm_o{o}_s{s} A_T={m['final_acc']:.2f}")
PY
echo "[n3w_finish] done"
