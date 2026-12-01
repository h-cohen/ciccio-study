"""N4-DET: one user-authorized determinism rerun of N4 WISDM o0 s0 (Option A).

Redirects the N4 output tree to results/n4_det WITHOUT editing src/: patches
the module attributes that ``run_job_n4`` reads at call time, runs the exact
same job the launcher uses, and asserts the run of record in results/raw_n4
was not touched. The x26-written raw record line goes to a scratch jsonl so
the pre-registered experiments/results.jsonl stays clean (one n4_det line is
appended by the operator afterwards).
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import n4_run  # noqa: E402

n4_run.N4_DIR = REPO_ROOT / "results" / "n4_det"
n4_run.JSONL = REPO_ROOT / "experiments" / "n4_det_results.jsonl"
target = REPO_ROOT / "results" / "raw_n4" / "wisdm_o0_s0" / "metrics.json"
mt0 = target.stat().st_mtime_ns

job = {"dataset": "wisdm", "order": 0, "seed": 0, "dry": False,
       "rules": list(n4_run.RULES), "branches": ["G", "R"]}
out = n4_run.run_job_n4(job, verbose=True)

assert target.stat().st_mtime_ns == mt0, "raw_n4/wisdm_o0_s0 was touched!"
r3 = out["n4"]["final_A_T"]
print(f"[n4_det] DONE R3_A_T={r3:.10f} raw_n4_mtime_unchanged=True", flush=True)
