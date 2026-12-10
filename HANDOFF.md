# Handoff — 2026-12-10 (+0200)

## State
- **No process is running.** All experiments are complete; nothing is queued.
- Main result: N10, M=18500, 125 runs, WIN 5/5 vs TRACE, mean 93.00 [92.73, 93.27] (D41).
- Main-width analyses done (N11, D42): w sweep (93.02 at 0.70, 93.00 at 0.75, >= 92.40 on [0.50, 0.80]);
  ablations at 18.5k 125 runs/arm, alignment 5/5 (K=1 87.61, no whitening 92.74, x_w 92.58, raw x 92.50,
  rank fusion 89.27 — all hurt); per-class diagnostic. Paper ablation/w tables are now at 18.5k.
- Low-memory result done (N12, D43): M=5000, 125 runs, mean 91.38 [91.04, 91.73], +2.53 vs TRACE; H2 4/5 with
  WISDM 75.01 LOSS (-5.01, pre-declared); retained state 50.0-58.5 MiB.
- Paper `paper/main.pdf` at commit **55d7814** on `origin/main`: body ends p8, 12 pages total, PDF rebuilt.
- Public repo https://github.com/h-cohen/ciccio at af9dc25: M=18500 default, README table = D41.
  Study repo pushed to https://github.com/h-cohen/ciccio-study (branch `master` -> remote `main`).

## Next action (not authorized yet — user to choose)
1. Paper pass: ICML checker on 55d7814 + deadline check; then hand the open text items to a worker.
   Expected output: checker report + one-commit fix list. Blocker: none technical.
2. Open paper items: Ng & Jordan 2001 citation unverified; AI-disclosure wording is a Claude draft
   (needs approval); humanizer pass not yet applied to the N11/N12 additions.
3. If asked about memory: state is 50-58.5 MiB at M=5000 vs TRACE ~9 MiB; do not tune M=5000 (WISDM LOSS is
   a pre-declared, reported finding).

## Escalation
- Any new experiment, rerun at M=5000, or change of the reported numbers needs user authorization
  (`CLAUDE.md`); classify first (`WORKFLOWS/failure-recovery.md`), then recommend and wait.
- Recording caveats already documented (D43): `raw_n12/*/metrics.json` says `exp_id = "n5"` (ledger says n12);
  non-uniform `git_hash` (numerically neutral); N11b arms 124/125 in `results.jsonl` (`har_o0_s0` missing).
  Do not "fix" these silently — a ledger backfill needs authorization.

## Rules to keep
Paper: primal-route results only (D40); lambda-guard amendment not described (D31); w=0.75 is a hyperparameter;
M=40000 rows labelled superseded; M=5000 reported as 4/5.
