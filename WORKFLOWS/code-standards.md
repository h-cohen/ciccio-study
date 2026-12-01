# Code and Python conventions

- Prefer simple, deterministic, modular code; explicit types where useful.
- Use explicit seeds for stochastic work.
- Validate inputs early; use clear actionable errors.
- Add assertions for shapes/invariants at module boundaries.
- Make parameters configurable via CLI/config.
- Write focused tests for critical logic.
- Avoid speculative abstractions, hidden global state, and unrelated refactoring.

## Python environment
- `uv` is the default environment and package manager.
- Declare dependencies in `pyproject.toml`; commit `uv.lock`.
- Add dependencies with `uv add <package>` and development dependencies with `uv add --dev <package>`.
- Synchronize with `uv sync`; in unattended/CI use `uv sync --frozen`.
- Run tools and project commands through `uv run <command>`.
- Do not use bare `python`, `pytest`, or `pip`; do not manually activate environments.
- Avoid conda or `requirements.txt` unless project requirements justify them.
- Pin interpreter compatibility with `.python-version` and/or `requires-python`.
- For CLI tools, prefer `uvx <tool>` or `uv tool run <tool>` where suitable.

Follow the repository's actual setup if it differs; document the reason in the task report rather than changing setup by assumption.
