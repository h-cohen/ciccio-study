# Sub-agent task: PAPER-FACTS — extract exact method/protocol facts from code (read-only)

Repo root: `/mnt5/home/hadar/projects/minirocket-incremental-learning`. Read-only. Do it YOURSELF, no delegation,
no automations. Cite `file:line` for every fact. Code: `src/x25_*.py`, `src/x26_*.py`, `src/n2_method.py`,
`src/x21_feats.py`, `src/x22_features.py`, `src/x2_probe.py`, `src/x9_gcv.py`, `src/features.py`, `src/featcache.py`,
`src/x13_minirocket.py`, `src/x14_heads.py`; data facts from `experiments/reports/data_report.md`.

## Extract
1. Branch-R per-channel EMG features: exact definition (which statistics, on which signal, dimension).
2. Channel-covariance features: exact definition (log-Euclidean/tangent? upper triangle? dimension).
3. MiniRocket settings for each branch: number of kernels/features, PPV/MPV definitions, bias quantiles source.
4. Raw feature dimension d_raw per dataset for branch R and branch G (before PCA).
5. ReLU lift: weight distribution and variance, bias term (yes/no), appended constant column.
6. GCV lambda grid: min, max, number of points, spacing; tie-break rule.
7. GMM: EM iterations/tolerance, covariance regularization (reg_covar value), init (kmeans++ seeds), K cap rule.
8. z-score fusion: exact formula incl. epsilon; scoring of s_G (log-likelihood incl. priors or not).
9. Dataset table: per dataset #classes, #channels, length, #train/#test samples, input normalization used.

## Output
Write `paper/FACTS.md` (<= 80 lines, one fact per line with citation). Chat report <= 10 lines.
## Forbidden
Any edit except creating `paper/FACTS.md`; running code; `rm`; git operations.
