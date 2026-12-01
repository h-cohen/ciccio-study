# Agent routing — verify model IDs before use

Carried over from the previous CLAUDE.md "Model Selection Matrix" (used in this project 2026-11-25..27; slugs worked
in practice, see `experiments/agent_logs/*.log`). Formal catalog verification date: [NEEDS INPUT] — re-verify against
`https://opencode.ai/inference/go/v1/models` before a new batch. Do not invent slugs.

| Role | Primary | Fallback 1 | Fallback 2 | Effort guidance |
|---|---|---|---|---|
| Implementation | `opencode-go/deepseek-v4.1-flash#high` | `opencode-go/glm-5.3-flash#high` | `opencode-go/minimax-m3.1-flash#high` | `#low` for trivial edits |
| Independent review | `opencode-go/mimo-v2.6-pro` | `opencode-go/glm-5.3#high` | `opencode-go/qwen4-max#high` | different family from implementer |
| Debugging | `opencode-go/glm-5.3#high` | `opencode-go/mimo-v2.6-pro` | `opencode-go/deepseek-v4-pro#high` | start narrow |
| Ops / launch / monitor | `opencode-go/glm-5.3-flash#low` | `opencode-go/mimo-v2.6-flash` | `opencode-go/deepseek-v4.1-flash#low` | low |
| Log / result parsing | `opencode-go/hy4-flash-free` | `opencode-go/mimo-v2.6-flash` | `opencode-go/qwen3.8-flash#low` | low |
| Plot / report | Implementation row | — | — | low/medium |
| Paper first draft / edit | [NEEDS INPUT: economical writing model] | — | — | medium |
| Scientific audit | Opus (only when justified) | user-approved alternative | — | high, focused single pass |

Notes: `mimo-v2.6-pro`, `mimo-v2.6-flash`, `hy4-flash-free` take no `#effort` suffix.
Model families: DeepSeek, GLM, MiniMax, MiMo, Qwen, Hy. Reviewer must differ in family from the implementer.

## Invocation
`opencode run --auto -m <slug> -f <prompt_file> "<short message>" > experiments/agent_logs/<task>.log 2>&1`
(prompt in a file; no stdin flag). Fresh session = omit `-c`/`-s`.

## Policy
- No automatic premium fallback or effort escalation; ask the user.
- Fallback when the primary errors, is rate-limited, or fails the same task twice; log to
  `experiments/agent_logs/fallbacks.log` (timestamp, role, from, to, reason). Retry primary at each new batch.
- DeepSeek peak pricing (2x weekdays 01:00–04:00 and 06:00–10:00 UTC): start new implementation tasks on Fallback 1.
- One worker per task; one reviewer at a gate; no nested agents without approval. Compact output.
