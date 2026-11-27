# Spec x13_novel — novel training-free, analytic recipes for GrabMyo / WISDM (EXPLORATORY, GPU)

Context. Hydra and full MultiRocket do not help (x10b). Best GrabMyo offline s0: MiniRocket+extras+lift20k
73.11; exact arc-cos kernel 82.86 (TRACE 82.46). TS-ACL = trained CNN + 8k ReLU expansion + recursive
ridge; TRACE = frozen CNN on raw+rFFT-magnitude input + per-class AEs. Our novelty must come from a
training-free, amplitude-aware, exactly-updatable design. Working hypothesis: PPV pooling discards
amplitude, which carries the EMG gesture signal; finite random-feature width is the second bottleneck.

## Infrastructure
Use the x12 GPU path (src/featcache.py, src/gpu_ridge.py, src.gpu_probe). First confirm the x12 acceptance
(arc-cos 82.86 +-0.3) has passed; if not, wait for it / fix it. One GPU per process, GPUs from
{0,1,2,4,6,7} with < 500 MiB used. New code in new files only. Offline, seed 0, same 80/10/10 split,
lambda on val (logspace(-6,7,27)), test for reporting only. GrabMyo first, then repeat the top-3 on WISDM.

## Probes
N1 Amplitude-aware MiniRocket (core novelty). Re-implement MiniRocket's transform in torch on GPU
   (84 fixed kernels, length 9, weights {-1,2}, dilations and quantile biases exactly as MiniRocket,
   biases fitted on fit data) and pool each (kernel, dilation, bias) output with PPV + MAX + MPV
   (mean of positive values) + LSPV (longest stretch of positive values). Validate: the PPV columns
   must match aeon MiniRocket's output to < 1e-5 on a small batch. Ablate pooling sets: PPV; PPV+MAX;
   PPV+MPV; all four. Heads: ridge and lift 20k.
N2 Spectral channels (TRACE-inspired, training-free): add per-channel log rFFT-magnitude (resampled to
   length L) as extra input series and per-channel log band powers (8 bands). With N1's best pooling.
N3 Spatial EMG features: bipolar differences of adjacent electrodes (channel i minus i+1 within the
   forearm block 0-15 and wrist block 16-27, as documented in the TSCIL GrabMyo loader; if adjacency
   is unknown, use all-pairs within block for the covariance only) fed as extra channels; plus
   filter-bank covariance log-map (4 equal FFT bands, 406 features each).
N4 Lift ensemble: K independent ReLU lifts (M=20k each, different seeds), separate ridge heads, logits
   averaged. K in {2,4,8}. Compare with a single lift of width K*20k (from x8: 40k 75.92, 80k 78.00,
   160k 79.29). Each member is an exact recursive ridge, so the ensemble stays forgetting-free.
N5 Class-Gaussian head (exemplar-free, order-invariant): PCA to p dims fitted on task-0 fit features
   (p in {256, 512, 1024}), then per-class mean + shrinkage covariance (Ledoit-Wolf), classify by
   Gaussian log-likelihood (QDA) and by Mahalanobis to class mean with a pooled covariance (LDA).
   Class statistics are computed once when the class arrives, so this is forgetting-free by
   construction. Use the best feature set from N1-N3.
N6 Combine the best of N1-N5 (choose by VAL only).

## Output
experiments/reports/x13_report.md (<= 40 lines), one row per run: probe | dataset | features | pooling |
head | d | val | test | lambda | memory MiB (fp32, retained state for an incremental deployment) | time.
Update after each run. Bars: GrabMyo 73.11 (TRACE 82.46), WISDM offline 81.59 (TRACE 80.02).
