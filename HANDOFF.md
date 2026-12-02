# Handoff — 2026-12-01 (+0200)

## Resume task (specific and bounded)
1. Read the N5-RANK worker result (`experiments/agent_logs/n5_rank.log` tail, `experiments/AGENT_STATUS.md` last
   line, `experiments/reports/n5_dup_audit.md`). Accept if: tests pass; WISDM o0s0 M=10k t6 back on zero-identity
   with avg-inc ~83.0; duplicate audit shows no conflicting-label duplicate groups (else the guard handles them —
   report counts).
2. ONE combined review (N5 r2 final + N8 r1) auto-runs after N8-IMPL: `PROMPTS/review_r2.md` -> `experiments/reviews/review_r2.md`. (old:
   `PROMPTS/n5_review.md` plus the r1 issues list; output `experiments/reviews/n5_code_review_r2.md`.
3. On APPROVE: commit N5 code (`src/n5_*.py`, `tests/test_n5.py`, `scripts/n5_launch.sh`) and `PREREG_N5.md`
   (fill the budget line from E1 timings: M=10k primal ~0.2-0.7 h/run on GPU), then launch N5 with
   `--g-input n4` (main method branch G, D21): M=15000 x 125 confirmatory, M in {2500, 5000, 10000, 20000} x 25 exploratory (D23).
   Launch via `scripts/n5_launch.sh` with `nohup`, pid files in `experiments/pids/`.

4. N8 STOPPED (D27). Ignore the rest of this item. (Old: N8-IMPL (D24) auto-launched after N5-PACK (`PROMPTS/n8_impl.md`, log
   `experiments/agent_logs/n8_impl.log`). Then independent review, then launch the pilot (10 runs: WISDM + GrabMyo,
   orders 0-4, seed 0) via `scripts/n8_launch.sh`. Pilot adopt rule is in the spec; compare to the N5 M=10k curve.

## Decision this informs
Memory-accuracy trade-off of the main method (paper figure + TS-ACL memory-matched comparison). Headline is N4.

## Escalate / stop if
Review r2 not APPROVE (max two rounds reached -> report to user); duplicate audit finds conflicting duplicates the
guard does not catch; any N5 run fails twice. Do not improvise new experiments.

## Hygiene
- Workers must be told "do it yourself, no delegation, no automations" (one worker self-relaunched and created an
  opencode automation `aut_22e955ef1001PvhfYDYk45hzT6`; verify it is deleted).
- Results dirs (`results/raw_n4`, `raw_n5_*`, `raw_n6`, `raw_n7`, `n4_det`, `n4_posthoc`) are not in git.
