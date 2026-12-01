# Paper workflow (load only for manuscript tasks)

## Principle
The evidence package is the source of truth; chat history is not. Never invent results, citations, settings, data, methods, or conclusions. Mark missing items `[NEEDS INPUT]`. Quantitative claims must trace to run IDs and analysis artifacts. Classify claims as demonstrated, supported, hypothesis, or speculative.

## Efficient sequence
1. Ensure `PAPER_EVIDENCE.md` is complete and verified. If not, ask a cheap agent to compile and cross-check it from specs, run records, analysis artifacts and verified sources; do not draft yet.
2. Use an economical capable model to create the paper outline from evidence, with each section's key claims and evidence links.
3. Draft Methods and Results first, section by section, tightly grounded in the ledger.
4. Draft Introduction and Discussion after results/contribution boundaries are clear. Related work citations must be verified; no fabricated references.
5. Economical model performs integration/editing, consistency, style, reference formatting and missing-input check. Avoid full-paper rewrites; edit only changed sections.
6. Opus performs one focused skeptical scientific audit (claims, validity, stats, leakage, alternatives, limitations, novelty, consistency, reproducibility). It reports actionable issues; does not rewrite the paper.
7. Economical model applies fixes and records disposition of each audit issue. Opus re-check only material scientific corrections or unresolved issues, not routine edits.

## Drafting report format
- Section drafted/edited
- Evidence used (IDs/run IDs)
- `[NEEDS INPUT]` items
- Claims that need verification
- Changes made


## Final audit scope
Prioritize scientific severity and cite manuscript sections and evidence. Do not stylistically rewrite. Return: severity, location, issue, evidence, recommended correction. Stop after actionable audit unless user requests further iteration.
