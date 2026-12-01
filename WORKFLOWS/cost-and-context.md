# Context and cost economy

## Context diet
- Load only current state, the task's spec, and compact evidence needed to decide.
- Avoid full source, diffs, logs, raw datasets, raw JSON/CSV, and long history in the orchestrator context.
- Ask worker agents to inspect locally and return evidence, conclusions, affected paths, and recommended action in a concise report.
- Keep recurring project context in stable files, not repeated prompts.

## Delegation
- Batch related work into one task with clear scope, allowed files, acceptance criteria, required checks, and report format.
- Avoid multiple vague agents doing overlapping work.
- Use an independent reviewer only at meaningful gates, not for every trivial edit.
- Follow up only to resolve specific missing evidence or blocking questions.

## Caching and API work
- For API-based repeated tasks, cache stable context where supported: conventions, schema, evaluation protocol, report format, style guide, and checklists.
- Do not resend large identical context unnecessarily.
- Prefer batch processing for repetitive work and cheaper suitable models.

## Stop rules
- Stop after the requested task and relevant verification.
- Avoid speculative cleanup and low-information iterations.
- Stop research when marginal information gain is low or the predefined stopping criterion is met.
- Record durable decisions in `RESEARCH_STATE.md` so future sessions do not re-derive them.

## Usage-limit / agent budget
- Premium model calls should have an explicit decision or audit deliverable. Avoid using it for status, routine summaries, coding, formatting, logs, bulk review, or first manuscript drafts.
- Default agent count: one. Use a second independent reviewer only for a meaningful correctness/scientific gate. No nested agents unless user-approved.
- No automatic premium fallback, retry chain, or effort escalation. After two failures, narrow scope/evidence; ask user before escalating.
- Avoid parallel agents unless outputs are independent and parallelism saves meaningful time without duplicating context.
- Each delegation includes objective, bounded scope, relevant files, constraints, acceptance criteria, report format and line/token budget.
- Use fresh sessions for distinct tasks. Reset/clear when changing tasks; compact only when continuing same task. Resume from `RESEARCH_STATE.md`/`HANDOFF.md`, not chat history.
- Experiments need a decision impact, minimum discriminating run, budget, and stop condition. Stop when outcomes won't change decisions or marginal information gain is low.
