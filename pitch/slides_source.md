# Training-free random-kernel features for time-series class-incremental learning

Source for slide generation. Content mirrors `pitch/pitch.pdf`. All numbers are from the pre-registered N4 confirmatory
sweep (`experiments/reports/n4_report.md`). Suggested: 6 slides.

---

## Slide 1 — Problem: time-series class-incremental learning (TSCIL)
- Data arrive in tasks of 2 new classes each.
- After every task: classify ALL classes seen so far, no task id, no stored old samples (exemplar-free).
- Core difficulty: learning new classes overwrites old ones.
- Reference methods: TRACE (strongest published), TS-ACL. Both train a CNN encoder on the first task(s).
- Our question: is a trained encoder needed at all?

## Slide 2 — Idea and why we expected it to work
- Use MiniRocket (ROCKET family): fixed random convolution kernels, no training. Add closed-form heads. No gradient step anywhere.
- Encoder is learned from the least representative data (2 classes) -> random kernels are class-agnostic and cover many scales.
- Frozen features cannot drift under old classes.
- Recursive ridge from sufficient statistics = the joint solution on all data seen, in any order. Per-class density models are fitted once.
- ROCKET-type features are known to match deep nets on standard time-series classification at tiny cost.
- Early sign: plain MiniRocket + ridge already beat TRACE on HAR, UWave, DailySports.

## Slide 3 — Setting and metric
- Benchmark: TSCIL (Qiao et al., KDD 2024), TRACE protocol, 2 classes per task.
- Datasets: HAR (3 tasks), UWave (4), DailySports (9), WISDM (9), GrabMyo EMG (8).
- 5 class orders x 5 seeds = 25 runs per dataset; official test set used only for final evaluation.
- Metric: final accuracy A_T = accuracy over all classes on the test set after the last task, no task id.
- 95% CI: t-interval over the 5 order-level means. "Win" = CI lower bound above the reference.
- Constraints: no SGD/backprop, no stored samples, every shared statistic fitted on task-0 data only.
- References: TRACE mean 88.85 (~9 MiB), TS-ACL mean 84.61 (~525 MiB).

## Slide 4 — Method: two closed-form heads, one fused decision
- Shared: fixed MiniRocket random-kernel front end, calibrated on task 0.
- Branch G (per-class Gaussian mixtures): whitened, bias-free features -> PCA-64 -> full-covariance mixture (up to 32 components) per class, fitted once. Captures multimodal classes (EMG).
- Branch R (recursive ridge): PPV+MPV pooling on signal, |signal|, moving average -> 40k random ReLU lift -> exact recursive ridge, penalty re-chosen per task by GCV. Strong on smooth, linearly separable data.
- Fusion: z-score each branch's class scores over seen classes, then f(c) = 0.75 z(s_G) + 0.25 z(s_R); predict argmax.
- Why combine: complementary strengths; one rule for all five datasets, no per-dataset tuning, no extra parameters to learn.

## Slide 5 — Results (125 pre-registered runs)
| Dataset | Ours A_T [95% CI] | TRACE | Delta |
|---|---|---|---|
| HAR | 95.84 [95.04, 96.64] | 90.06 | +5.78 |
| UWave | 97.88 [97.77, 97.98] | 93.22 | +4.66 |
| DailySports | 99.52 [99.46, 99.58] | 98.52 | +1.00 |
| WISDM | 82.87 [82.03, 83.71] | 80.02 | +2.85 |
| GrabMyo | 90.89 [89.97, 91.82] | 82.46 | +8.43 |
| **Mean** | **93.40 [93.07, 93.73]** | 88.85 | **+4.55** |
- CI lower bound above TRACE on every dataset and on the mean; mean also well above TS-ACL (84.61).
- Chart idea: grouped bars, ours vs TRACE per dataset, with CI whiskers.
- Retained state ~6.1 GiB (reported alongside accuracy).

## Slide 6 — Takeaways
- A pipeline with no trained encoder, no gradients and no stored exemplars beats the trained-encoder references on all five datasets.
- Mean A_T 93.40 vs 88.85 (TRACE) and 84.61 (TS-ACL).
- Progression: MiniRocket + ridge 82.27 mean -> mixture head GrabMyo 90.17 -> richer ridge features WISDM 83.48 -> fusion, one method for all.
- Ask: approval to proceed with the paper write-up.
