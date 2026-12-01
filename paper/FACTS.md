# PAPER-FACTS — exact method/protocol facts (read-only extraction, 2026-12-01)

## 1. Branch-R per-channel EMG features
- Branch R input channels: `[x, |x|, MA(|x|, 8)]` on the TSCIL-normalised signal; dim = 3C (src/x26_br.py:8,78; src/x4_grabmyo.py:97-105).
- Envelope MA(|x|, 8) is the centered moving average of |x| over 8 samples, edge-replicated (src/x2_probe.py:21,133-134).
- Classic EMG features, 8 per raw channel, all data-free: log(mean x^2 + 1e-12), mean|x|, waveform length (sum |dx|), zero-crossing rate, and log band power in 4 equal FFT bands (log(+1e-12)) (src/x4_grabmyo.py:82-84,108-135).
- Branch-R block F2 = [PPV, classic EMG, covariance tangent, MPV] columns in that order (src/x26_br.py:75-87).

## 2. Channel-covariance features
- Per sample C = x x^T / L + 1e-6 I on the raw (identity-norm) channels; matrix log via symmetric eigh (exact symmetric matrix log, re-symmetrised); upper triangle incl. diagonal, dim C(C+1)/2 (src/x4_grabmyo.py:83,162-175,138-159).
- No Frechet mean / tangent space at a reference point: the matrix log is applied directly per sample (src/x4_grabmyo.py:162-175).

## 3. MiniRocket settings per branch
- Both branches: MiniRocket's 84 fixed kernels, length 9, weights {-1 x 6, +2 x 3} at the C(9,3) alpha positions; parameters (channel combinations, dilations, biases) fitted exactly by aeon `MiniRocket.fit` with `np.random.seed(seed)` (src/x13_minirocket.py:2-7,32-34,112-140; src/x26_rocket.py:3-5,18-22).
- Bias quantile biases source: fitted on the task-0 fit rows only (branch R: `mr.fit_params(A_fit[rows0])`, src/x26_br.py:129-130; branch G: `mr.fit_params(chans["fit"][rows0])`, src/x26_bg.py:55-56).
- Branch R poolings at the fitted biases: PPV = fraction of convolution values > bias (strict, as aeon _PPV); MPV = sum of positive values / count of positive values (x13_minirocket.py:166-174).
- Branch G transform: bias-free threshold 0, one column per (kernel, dilation) = 84 * n_dilations; MPV0 = clamp(C, 0).sum(t) / L (src/n2_method.py:14,166-167; src/x26_rocket.py:98-116; src/x26_bg.py:57-58).
- Branch G kernels run on whitened channels `[x_w, |x|, MA(|x|,8)]` with x_w = W(x-mu), W = (Sigma0 + sI)^(-1/2), Sigma0 = Ledoit-Wolf channel covariance of the task-0 fit rows only (src/n2_method.py:8-12,52-53; src/x21_feats.py:72-107).
- Max dilations 32 (src/x13_minirocket.py:33).

## 4. Raw feature dimension d_raw (before PCA)
- Branch G d_raw = 84 * n_dilations, one MPV0 column per (kernel, dilation); PCA to p = 64 fitted on task-0 fit rows (src/x26_rocket.py:103; src/n2_method.py:49,61-64,16-20).
- Branch R d_raw = 2 * n_features + 8C + C(C+1)/2 with n_features = 9996 = 84 * 119 (aeon rounds 10 000 down to a multiple of 84; d_raw values in x26_report.md confirm the arithmetic) (src/x26_br.py:84-86; experiments/reports/x26_report.md:128-139).
- Branch R d_raw per dataset: har 20109, uwave 20022, dailysports 21387, wisdm 20022, grabmyo 20622 (experiments/reports/x26_report.md:130-139).
- Branch G d_raw per dataset (dilations): har 1260 (15), uwave 1764 (21), dailysports 1176 (14), wisdm 1512 (18), grabmyo 1260 (15) (experiments/reports/x26_report.md:130-139; experiments/reports/n7_report.md:28-30).

## 5. ReLU lift
- Lift phi(x) = [relu(z R), 1]: R is a fixed Gaussian d x M matrix, entries N(0, 1/d), seeded per member (`lift_seed = seed + member`); standardised z enters; no bias in R (src/x2_probe.py:103-110; src/x25_heads.py:8-10,115-117).
- Appended constant column: yes — d' = M + 1, the last column of phi is 1 (src/x25_heads.py:9-12,132,151-160).
- Entry variance 1/d gives Var(z R_j) = 1 for unit-variance z (src/x2_probe.py:103-110).
- Branch R head H3: one member, M = 40 000 (src/x26_br.py:48; src/x25_heads.py:52-58).
- Exact recursive ridge state G = sum phi phi^T (fp32, d' x d') + C = sum phi y^T (label expansion), no SGD anywhere (src/x25_heads.py:12-34,143); per-task solve W = Phi^T V (V^T Y) / (s + lambda) in float64 (src/x25_heads.py:36).

## 6. GCV lambda grid
- Grid = np.logspace(-3, 7, 41): min 1e-3, max 1e7, 41 points, log-spaced (ratio 10^(10/40) ≈ 1.778 per step) (src/x9_gcv.py:100; src/x25_heads.py:50; src/x26_br.py:223).
- GCV(lambda) = n * RSS(lambda) / (n - df(lambda))^2 computed exactly from the dual spectrum of the fit statistics only (no val/test) (src/x25_heads.py:68-112; src/x9_gcv.py:16-25).
- Tie-break: `np.argmin(gcv)` over the ascending grid — the first (smallest lambda) minimum wins; grid-edge selection is recorded as a flag (src/x25_heads.py:226; src/x9_gcv.py:20).
- Lambda is re-selected after every task (src/x25_heads.py:15-20; src/x26_br.py:246-251).

## 7. GMM (branch G head)
- One full-covariance GMM per class, fitted once when the class arrives on that class's fit rows only, never updated (src/n2_method.py:21-27,325-350).
- K = 32 capped at floor(n_c/10), min 1 (variant A) (src/n2_method.py:49-53,262-269).
- EM: max_iter = 10 (n2.MAX_ITER passed to GMMHead), tolerance tol = 5e-4 with break when `it > 2 and cur_ll - ll < tol` (src/n2_method.py:52,80,101; src/x14_heads.py:474-482,719-727).
- Covariance regularisation: Ledoit-Wolf shrinkage (data-driven, from moments) toward mu*I, then a jitter floor cov += max(1e-8 * tr/p, 1e-10) * I (src/x14_heads.py:538-544; src/x14_heads.py:666-669 GPU path).
- Init: seeded k-means++ + Lloyd (max_iter 100, tol 1e-8, empty cluster -> farthest point), seed = self.seed + 1000 * c; E-step responsibilities start from the k-means hard labels; class-covariance init for component covariances (src/x14_heads.py:324-365,621-638,703-716).

## 8. z-score fusion
- z(s): per-row standardisation over seen-class columns, ddof = 0; epsilon = SD_FLOOR = 1e-12 — rows with SD below it are centred but not scaled; no fitted state (src/x26_rules.py:33,40-55).
- R2: f = 0.5 z(s_G) + 0.5 z(s_R); R3: f = w z(s_G) + (1-w) z(s_R), w grid (0.0, 0.25, 0.5, 0.75, 1.0) chosen on task-0 VAL only (src/x26_rules.py:16-17,31,129-133,170).
- R5 (not selected): log softmax(s_G) + log softmax(s_R / tau), tau = SD of s_R over the task-0 fit rows (src/x26_rules.py:19,102-110; src/x26_br.py:266-269).
- s_G = per-class mixture log-likelihood: logsumexp over K components of log(w_k) + log N(x; mu_k, Sigma_k); component weights included, but no class-prior term (equal priors, argmax over seen classes) (src/n2_method.py:14-16,352-362; src/x14_heads.py:750-772,805-817).

## 9. Dataset table
- Source: experiments/reports/data_report.md:12-18,29-35; input norm: src/features.py:31-36.
- har: 6 classes, 9 channels, L=128, train 6616 / val 736 / test 2947, LayerNorm over channels per sample (data_report.md:14,31,64-65; features.py:32).
- uwave: 8 classes, 3 channels, L=315, train 806 / val 90 / test 3582, InstanceNorm over time per sample (data_report.md:15,32,64-65; features.py:33).
- dailysports: 18 classes, 45 channels, L=125, train 6480 / test 2160 (no x_val), LayerNorm over channels (data_report.md:16,33; features.py:34).
- wisdm: 18 classes, 3 channels, L=200, train 18184 / test 6062 (no x_val), no normalisation (identity) (data_report.md:17,34; features.py:35).
- grabmyo: 16 classes, 28 channels, L=128, train 36120 / test 12040 (no x_val), LayerNorm over channels (data_report.md:18,35; features.py:36; src/x22_features.py:32-49 overrides grabmyo to identity in the method pipeline).
- Note: in the method pipeline branch G/R, `x22_features.input_norm` applies identity for grabmyo and the TSCIL per-sample norm elsewhere; wisdm is identity via the TSCIL table (src/x22_features.py:32-49).
- Protocol: 2 classes/task, class order `np.random.RandomState(1234+o).permutation(C)`, o=0..4 x seeds 0..4, per-class 80/10/10 fit/early-stop/val, official test only, metric A_T, 95% CI = t (df=4) over the 5 order-level means (data_report.md:32,41-57; experiments/reports/n7_report.md:32-35).
