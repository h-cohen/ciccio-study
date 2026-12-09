# Handoff — 2026-12-09 (+0200)

## State
- **No process is running.** All experiments are complete; nothing is queued.
- Main result done: PREREG_N10, M=18500, 125 runs, WIN 5/5 vs TRACE, mean 93.00 [92.73, 93.27] (D41).
- Paper (`paper/main.pdf`) complete: all numbers filled, figures in place (overview, memory curve, w sensitivity),
  no `[PENDING]` or stubs. Numbers trace to `results/raw_n10/m18500/`, N5, N6, N7, N4 post-hoc (see `paper/FACTS.md`,
  `PAPER_EVIDENCE.md`).
- Public repo https://github.com/h-cohen/ciccio (local `/mnt5/home/hadar/projects/ciccio`) at af9dc25: M=18500
  default, README main table = D41, 125-run CSV `results/main_m18500.csv`.
- Study repo pushed to https://github.com/h-cohen/ciccio-study (branch `master` -> remote `main`).

## Next actions (user to choose; none authorized yet)
1. Paper polish / submission target (venue, page limit); internal read-through.
2. Optional (not required, D40 + finalize ruling): ablations remain at M=40000 dual route, labelled as such.
3. (done 2026-12-09) Stray opencode automation `aut_22e955ef1001PvhfYDYk45hzT6` deleted via
   `opencode api DELETE /api/experimental/automation/<id>`; list with `opencode api GET /api/experimental/automation`.

## Rules to keep
Paper: primal-route results only (D40); lambda-guard amendment not described (D31); w=0.75 is a hyperparameter.
Any new experiment needs user authorization + spec/pre-registration (`CLAUDE.md`).
