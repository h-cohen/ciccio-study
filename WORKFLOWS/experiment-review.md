# Experiment review workflow

Run this review before any full-scale experiment. Review the implementation against the experiment spec; do not broaden scope.


## Checklist
- Implementation matches the specification and intended claim.
- Mathematical formulation, signs, units, tensor shapes, dimensions, indexing, and edge cases are correct.
- Data splits and preprocessing prevent leakage; evaluation protocol is respected.
- Seeds are explicit and recorded.
- Shapes, invariants, and input assumptions are validated at module boundaries.
- Parameters are configurable rather than silently hard-coded.
- Logging and artifacts follow project conventions.
- Dry run succeeds.
- Relevant fast tests pass.
- Dependency lock is consistent with project manifest.
- Compute/runtime assumptions are reasonable and within budget.

## Review output
Write `experiments/reviews/<exp_id>_r<N>.md` containing concise findings. Return only one of:

`VERDICT: APPROVE`

or

`VERDICT: CHANGES_REQUIRED`

For changes required, list numbered issues, severity (blocker/major/minor), file and location, and a one-sentence explanation. Keep the report concise, ideally <=20 lines.

## Review limits
- Maximum two review rounds.
- If still blocked, stop and report options: revise spec, focused investigation, or ask the user.
- Reviewer should be independent and preferably from a different model family than implementer.
