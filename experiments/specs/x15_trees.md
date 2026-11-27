# Spec x15_trees — gradient-boosted trees as an offline ceiling + a legal per-class tree head (EXPLORATORY)

User question (2026-11-26): use LightGBM / XGBoost? Joint GBDT and one-vs-rest trees need all classes' data
at fit time (replay), so they are NOT legitimate exemplar-free CIL methods. Use them only as an OFFLINE
CEILING on our training-free rocket features (compare: exact arc-cos kernel ridge 82.86 on GrabMyo).

## Runs (offline, seed 0, same 80/10/10 split; early stopping and hyperparameters on VAL only; test for reporting)
T1 XGBoost (GPU, tree_method hist, device cuda) multi-class softprob on the cached x4 Q3 GrabMyo features;
   small VAL search: max_depth {6, 10}, learning_rate {0.1, 0.05}, n_estimators up to 3000 with early stopping
   (50 rounds), subsample 0.8, colsample_bytree {0.3, 1.0}.
T2 LightGBM (CPU, 16 threads or GPU if built) same features, num_leaves {63, 255}, same search style.
T3 Same as T1 best config on WISDM (x2 P4 / x4 Q3 feature set).
T4 Legal tree head: per-class IsolationForest (sklearn, 256 trees, seeded) fitted on each class's
   standardized PCA-256 features (PCA from task-0 fit data); predict argmax of the class's score_samples
   after z-scoring each class's scores with its own fit-data mean/std. Forgetting-free by construction.
Install packages via uv only (uv add xgboost lightgbm); do not break running jobs.

## Output
experiments/reports/x15_report.md (<= 20 lines): run | dataset | model | config | val | test | time.
New code src/x15_trees.py; one GPU from {0,1,2,4,6,7} with < 500 MiB used.
