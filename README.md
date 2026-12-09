# ciccio-study

Private research record for CICCIO ("Class-Incremental Classification with Closed-form, Iteration-free
Optimization"): a training-free, exemplar-free random-kernel method for time-series class-incremental learning
(TSCIL). The clean public method code is in a separate public repository, https://github.com/h-cohen/ciccio. This
repository keeps the full study: pre-registrations, decisions, run records, reports, and the paper.

## Main result (PREREG_N10, decision D41)
Lift width M=18500, 125 runs (5 datasets x 5 class orders x 5 seeds). Final accuracy A_T, 95% CI t(df=4):

| Dataset | CICCIO | 95% CI | TRACE |
|---|---|---|---|
| HAR | 95.78 | [95.13, 96.44] | 90.06 |
| UWave | 97.87 | [97.80, 97.94] | 93.22 |
| DailySports | 99.50 | [99.42, 99.59] | 98.52 |
| WISDM | 81.37 | [80.70, 82.03] | 80.02 |
| GrabMyo | 90.49 | [89.51, 91.46] | 82.46 |
| Mean | 93.00 | [92.73, 93.27] | 88.85 (TS-ACL 84.61) |

Retained state 656-666 MiB. Memory-matched point: M=15000, 441 MiB, mean 91.96 [89.44, 94.47] (PREREG_N5).

## Where to start
- `HANDOFF.md`: current state and the exact next action.
- `RESEARCH_STATE.md`: compact state, main method, key evidence.
- `DECISIONS.md`: all decisions and user rulings (D1-D41+).
- `CLAUDE.md`, `AGENT_ROUTING.md`, `WORKFLOWS/`: roles, rules, agent workflow.

## Layout
| Path | Content |
|---|---|
| `PREREG*.md` | pre-registrations, committed before confirmatory runs |
| `experiments/specs/` | experiment specs (exploratory) |
| `experiments/reports/`, `experiments/reviews/` | analysis reports, independent code reviews |
| `experiments/results.jsonl` | one line per run (all experiments) |
| `experiments/SUMMARY.md`, `EXPERIMENT_MAP.md` | experiment index with outcomes |
| `experiments/AGENT_STATUS.md`, `experiments/agent_logs/` | agent status lines and logs |
| `results/raw_*/` | per-run `metrics.json` (N10 main: `results/raw_n10/m18500/`) |
| `src/`, `scripts/`, `tests/` | study code (N5 primal solver: `src/n5_primal.py`, `src/n5_run.py`) |
| `paper/` | LaTeX paper (`main.tex`, build `pdflatex main && bibtex main && pdflatex main` x2), `FACTS.md` |
| `PROMPTS/` | task prompts given to execution agents |
| `research_log.md` | append-only history |

`RUNBOOK_AGENT.md` is historical (N4 execution, Nov 2026).
