"""Reference numbers from the literature (single source for all tables).

All values are copied verbatim from ``experiments/reports/lit_report.md`` section 2
(TRACE, arXiv 2610.35727v1, Table 2) and are labelled "reported in [TRACE]" in the
generated tables.  Nothing here is measured by this project.
"""

from __future__ import annotations

import json

DATASETS = ["har", "uwave", "dailysports", "wisdm", "grabmyo"]

# Final test accuracy after all tasks, mean over 5 orders x 5 seeds (TRACE Table 2).
TRACE_FINAL = {
    "har": 90.06,
    "uwave": 93.22,
    "dailysports": 98.52,
    "wisdm": 80.02,
    "grabmyo": 82.46,
}
TRACE_FINAL_SD = {
    "har": 1.10,
    "uwave": 0.58,
    "dailysports": 0.26,
    "wisdm": 2.34,
    "grabmyo": 0.90,
}
TRACE_MEAN = 88.85

# TRACE with a random CNN backbone (N = 0 pretraining), Table 2.  Informational
# only: WISDM is not reported for N = 0.
TRACE_N0_FINAL = {
    "har": 89.55,
    "uwave": 92.79,
    "dailysports": 98.69,
    "grabmyo": 73.82,
}
# Mean over the four reported datasets (WISDM excluded).
TRACE_N0_MEAN = round(sum(TRACE_N0_FINAL.values()) / len(TRACE_N0_FINAL), 2)

# Retained memory, MiB (TRACE Table 2 / Figure 1).
TRACE_MEMORY_MIB = {
    "har": 4.94,
    "uwave": 6.10,
    "dailysports": 12.01,
    "wisdm": 11.96,
    "grabmyo": 10.82,
}
TRACE_MEMORY_MEAN = 9.17

# Best analytic baseline without pretraining (TS-ACL).
TS_ACL_FINAL = {
    "har": 89.81,
    "uwave": 93.83,
    "dailysports": 97.41,
    "wisdm": 80.22,
    "grabmyo": 61.80,
}
TS_ACL_MEAN = 84.61

# Joint (offline) training upper reference.
OFFLINE_FINAL = {
    "har": 92.06,
    "uwave": 95.02,
    "dailysports": 98.50,
    "wisdm": 85.83,
    "grabmyo": 87.73,
}
OFFLINE_MEAN = 91.83

# PREREG.md section 5 thresholds (TRACE mean = STRONG GO, TS-ACL mean = GO).
STRONG_GO_MEAN = TRACE_MEAN
GO_MEAN = TS_ACL_MEAN


def as_dict() -> dict:
    return {
        "trace_final": TRACE_FINAL,
        "trace_final_sd": TRACE_FINAL_SD,
        "trace_mean": TRACE_MEAN,
        "trace_n0_final": TRACE_N0_FINAL,
        "trace_n0_mean": TRACE_N0_MEAN,
        "trace_memory_mib": TRACE_MEMORY_MIB,
        "trace_memory_mean": TRACE_MEMORY_MEAN,
        "ts_acl_final": TS_ACL_FINAL,
        "ts_acl_mean": TS_ACL_MEAN,
        "offline_final": OFFLINE_FINAL,
        "offline_mean": OFFLINE_MEAN,
        "strong_go_mean": STRONG_GO_MEAN,
        "go_mean": GO_MEAN,
    }


if __name__ == "__main__":
    print(json.dumps(as_dict(), indent=2))
