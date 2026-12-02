# N8 — Sketched branch-R Gram (Frequent Directions) — STOPPED (D27): no better than smaller M at equal memory

Status: draft 2026-12-01, proposed after the user's request for a sketch / low-rank Gram and an accuracy-memory curve.
Pilot authorized 2026-12-01 (D24). Framing: complementary memory result, not a novelty claim.

## Decision it informs
Should the paper's memory story use a sketched Gram (memory ~ l*M) or only a smaller feature count M
(memory ~ M^2/2, N5)? The sketch belongs in the method only if it beats plain smaller M at equal retained memory
(minimalism rule).

## Method change (branch R only; G-branch, fusion and w = 0.75 unchanged)
- Replace G = Phi^T Phi ((M+1)^2) with a Frequent Directions sketch B (l x (M+1), fp32). Stream each task's lifted
  rows into B. Shrink via SVD of the (2l x (M+1)) buffer. Track the cumulative shrink Delta.
- Guarantee (Ghashami et al. 2016): 0 <= G - B^T B <= Delta*I, Delta <= ||Phi - Phi_k||_F^2 / (l - k) for every k < l.
  Delta is known a posteriori from retained state only (no data).
- Variant RFD (Luo et al. 2019): G_hat = B^T B + (Delta/2) I. This halves the two-sided error.
- C = Phi^T Y and counts stay exact. GCV is evaluated on G_hat via the eigendecomposition of B B^T (l x l). The solve
  is O(l^2 M) instead of O(M^3).
- Retained state: l(M+1) fp32. At M = 40k: l=256 39 MiB, 512 78 MiB, 1024 156 MiB, 2048 313 MiB, 4096 625 MiB.
  The sketch is lossless whenever the number of rows seen is <= l (e.g. UWave fit set).

## Bound (paper; cite, not claimed: Shi & Phillips AISTATS 2021 Lemma 1 / Thm 4-5; Ghashami 2016; Luo 2019 RFD)
With fixed lambda, exact C and 0 <= G - G_hat <= Delta*I: w_hat - w = (G_hat + lambda I)^-1 (G - G_hat) w, so
||w_hat - w|| <= (Delta/lambda) ||w||, and each class score moves by at most (Delta/lambda) ||w_c|| ||phi(x)||.
A test prediction is certified unchanged when its top-2 margin exceeds 2 (Delta/lambda) max_c ||w_c|| ||phi(x)||.
Report the certified-agreement rate next to accuracy. Caveat: GCV picks lambda on G_hat, so the bound holds
conditional on lambda.

## Pilot (exploratory, disclosed)
- WISDM and GrabMyo (largest n, hardest), orders 0-4, seed 0 = 10 runs, M = 40k, `--g-input n4`.
- One feature pass per run feeds all arms: exact; FD and RFD at l in {256, 512, 1024, 2048}.
- Compare with the N5 curve (same orders and seed; M in {2.5k, 5k, 10k, 20k}) at equal retained MiB.
- Log per task: Delta, lambda, ||w||, certified-agreement rate, A_T per arm.

## Stop / adopt rule (fixed before the pilot)
Adopt the sketch only if, at the matched memory point FD/RFD l=1024 (156 MiB) vs plain M=10k (191 MiB), the
sketch's 10-run mean A_T is >= 0.3 pt higher on both datasets. Otherwise drop the sketch: the memory curve
is N5 (M only).
If adopted: write PREREG_N8 for the confirmatory 125 runs at a single a-priori l, all 5 datasets, with H1 vs TRACE
per dataset and H2 vs TS-ACL at equal memory.

## Budget
Pilot ~10 runs; GrabMyo ~3-4 h/run on CPU (the lift dominates; the sketch solve is cheap). About 1 day of wall time.
Needs: implementation + tests (FD exactness when rows <= l; Delta bound check on synthetic data); review; dry run.

## Prerequisite (running now, no experiment)
Literature novelty check -> `experiments/reports/n8_novelty.md` (FD/RFD ridge bounds, LoRanPAC, analytic-CIL
memory compression, TRACE's memory critique wording).
