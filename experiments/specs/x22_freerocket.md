# Spec x22_freerocket — calibration-free pooling test (FreeRocket-CIL proposal, N1 + mechanism) (EXPLORATORY)

Source: external proposal FreeRocket-CIL (2026-11-27). Training-free; no SGD. Not part of the pre-registered decision.

## Hypothesis
MiniRocket's quantile biases are anchored to task-0 amplitude; on unseen classes PPV saturates (near 0/1), which is
why all-class bias calibration was worth ~8 pt to the per-class GMM (x17 leaky 81.95 vs x18 legit 73.95, GrabMyo o0).
Bias-free pooling removes the anchor.

## Part M — mechanism diagnostic (GrabMyo, order 0, seed 0)
MiniRocket on [x,|x|,env] raw input, biases from (a) task-0 fit rows, (b) all classes' fit rows.
For TEST samples, split into task-0 classes vs unseen classes; report the fraction of PPV features with value < 0.02
or > 0.98, and the mean per-feature variance of PPV, for (a) and (b). Hypothesis supported only if (a) saturates
clearly more than (b) on unseen classes.

## Part N1 — bias-free pooling (GrabMyo, order 0, seed 0; then WISDM order 0)
Kernels: K1 MiniRocket fixed kernels (84 x dilations, weights {-1,2}, sum-to-zero); K2 random N(0,1) kernels of
length {7,9,11}, mean-centred to sum to zero, random dilation/padding (ROCKET-style, ~10k). GPU torch implementation
(reuse x13 GPU MiniRocket conv code). NO bias / threshold other than 0. Input [x,|x|,env], identity input norm
(GrabMyo), TSCIL norm (WISDM).
Pooling sets per conv output C (all per-sample, no training statistics):
 P1 MPV0 = mean(C*[C>0]);  P2 MAX;  P3 PPV0 = mean(C>0);  P4 shape: robust spread s=q90-q10, L-skew
 (q90+q10-2q50)/s, tail (q90-q10)/(q75-q25), zero-crossing rate, normalized quantiles {q10,q25,q50,q75,q90}/s;
 P5 = P1+P2+P3+P4. Also log1p on MPV0/MAX/spread. Reference P0 = MiniRocket PPV with task-0 quantile biases.
Heads: H-G per-class GMM full cov K=16 on PCA-128 fitted on task-0 fit rows (x18 code); H-R ridge on ReLU lift 20k
with per-task GCV (x9). Standardization from task-0 fit rows.
Incremental protocol (2 classes/task, A_T). Gate: GrabMyo order-0 > 76 -> orders 0-4 seed 0; > 80 -> all datasets.

## Tests (tests/test_x22.py)
Pooling functions take a single sample and no fitted state (assert identical output whether computed alone or in a
batch); PCA/standardization receive only task-0 rows; no autograd/optimizer; batch-vs-incremental head equality.

## Output
experiments/reports/x22_report.md: Part M table, then rows kernel | pooling | d | head | order | A_T | avg inc | forget
| MiB | time. New code src/x22_*.py; GPUs by UUID (< 500 MiB used).
