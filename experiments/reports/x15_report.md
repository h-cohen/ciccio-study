# x15_trees — tree ceilings + legal tree head (EXPLORATORY); spec experiments/specs/x15_trees.md
| run | dataset | model | config | val | test | time |
|---|---|---|---|---|---|---|
| T1 | grabmyo | xgboost-gpu | depth6 lr0.1 col0.3 | 0.81 | - | 759s |
| T1 | grabmyo | xgboost-gpu | depth6 lr0.1 col1 | 0.81 | - | 893s |
| T1 | grabmyo | xgboost-gpu | depth6 lr0.05 col0.3 *best* | 0.82 | 0.82 | 1199s |
| T1 | grabmyo | xgboost-gpu | depth6 lr0.05 col1 | 0.81 | - | 1617s |
| T1 | grabmyo | xgboost-gpu | depth10 lr0.1 col0.3 | 0.81 | - | 936s |
| T1 | grabmyo | xgboost-gpu | depth10 lr0.1 col1 | 0.80 | - | 1055s |
| T1 | grabmyo | xgboost-gpu | depth10 lr0.05 col0.3 | 0.81 | - | 1675s |
| T1 | grabmyo | xgboost-gpu | depth10 lr0.05 col1 | 0.80 | - | 2077s |
| T2 | grabmyo | lightgbm-gpu | blocked: 745s/boost-round at d=10626 (max_bin63 ff0.3); projected 1655.6h | - | - | 745s |
| T3 | wisdm | xgboost-gpu | depth6 lr0.05 col0.3 | 0.81 | 0.83 | 1431s |
| T4 | grabmyo | iforest-perclass | pca256 trees256 task0_rows3611 | 0.16 | 0.15 | 260s |

T2 blocked: LightGBM 4.7.0 pip wheel has no CUDA learner; its OpenCL GPU path measured 745 s per boost round (d=10626, 16 classes, max_bin 63), CPU path slower on this host; full 3000-round search projected 1656 h, so not run.
T4 legal head: input standardisation + PCA-256 frozen on task-0 fit rows (classes 0-1, n=3611); each class's IsolationForest (256 trees) sees only its own fit rows; argmax of per-class z-scored score_samples.
T1 test 81.62 vs exact arc-cos kernel-ridge reference 82.86 on GrabMyo; T3 test 83.49 vs WISDM bar 81.59. Seed 0, same per-class 80/10/10 split; val used for all choices, test reporting only.
