# Handoff — 2026-12-09 (+0200)

## Resume task
1. Check `experiments/AGENT_STATUS.md` for `PUBLIC-N10` and `N10-RECORDS` lines.
2. PUBLIC-N10 ok: in `/mnt5/home/hadar/projects/ciccio` review `git diff --stat`, commit (no attribution lines),
   push to main (user consented). Expected README mean 93.00 [92.73, 93.27], ~665 MiB.
3. N10-RECORDS ok: commit `experiments/results.jsonl`.
4. Paper: memory-curve figure incl. 18.5k point (93.00, ~665 MiB); w-sensitivity figure; overview diagram.

## Main result (D41)
N10 M=18500, 125 runs: WIN 5/5 vs TRACE; mean 93.00 [92.73, 93.27]. Paper numbers filled (commit 3957e99).

## Escalation
Any new experiment needs user authorization. Paper uses primal-route results only (D40).
