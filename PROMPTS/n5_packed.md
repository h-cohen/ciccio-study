# Sub-agent task: N5-PACK — store the branch-R Gram as a packed symmetric triangle (user-authorized, D22)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Always `cd` there first.
Do it YOURSELF: no spawning/relaunching agents, no automations, no HANDOFF/research/paper edits.

## Do
1. In `src/n5_primal.py`, the retained Gram G ((M+1)x(M+1) fp32) becomes a packed upper triangle, 1-D fp32 array
   of length (M+1)(M+2)/2. Fold-in of task t: compute the task's block Phi_t^T Phi_t (dense, transient) and add its
   upper triangle into the packed array. For the solve: unpack transiently to a dense symmetric fp64 matrix for
   `eigh` (as today), then free. Peak RAM during the solve may stay as today; the RETAINED state between tasks must
   be the packed array only. C, counts unchanged.
2. Memory accounting: `mib_state_R` uses the packed size; add `gram_storage: "packed_upper_fp32"`; keep the old
   `state_mib` field but compute it from the packed size and add `state_mib_dense` for reference.
3. Numerics must be unchanged: the packed->dense reconstruction must be bit-identical to the current dense fp32 G
   (same accumulation order per element). Test: fast synthetic multi-task test asserting the reconstructed G equals
   the dense-path G exactly (`np.array_equal`) and lambdas/weights/predictions identical; test that no dense
   (M+1)^2 array is retained between tasks.
4. `uv run pytest -m 'not slow' -q` all pass; `--dry-run` ok. Re-run primal M=10000 WISDM o0s0 `--g-input n4` into
   `results/raw_n5_pack/` and confirm A_T, per-task lambdas and per-task accuracies are identical to
   `results/raw_n5_rank/wisdm_o0_s0` (bit-exact expected); report mib_state_R.

## Report (<= 10 lines) + status line
`<YYYY-MM-DD HH:MM> | N5-PACK | STATUS ok|failed | <one line> | NEXT review r2` in `experiments/AGENT_STATUS.md`.
## Allowed
Edit `src/n5_primal.py`, `src/n5_run.py`, `tests/test_n5.py`; write `results/raw_n5_pack/`, `experiments/logs/n5_pack*`.
## Forbidden
Everything else; changing GCV/rank logic; `rm` of files you did not create; `pkill`; git commit/push/reset/clean;
package changes.
