# 18 - Does offline world-model accuracy predict control performance? (2026-12-04, cloud workspace)

Script: offline_vs_control.py (output offline_vs_control.json). 21 trained BOXHEAD world models = 5 training setups x up to 5 seeds (non-polar mix 3 seeds, polar mix 5, long-hold only 3, mix+long-hold 5, mix+long-hold+aim2 5). For each model: (a) its own validation error as printed by training, (b) the real-vs-model action-response diagnostic (docs/11), (c) new metrics on a COMMON fresh test set (30 episodes each of mix, holdlong, aim2 data, collect seeds 77-79, never used for training): ball-position error after 10 model steps (2 s) given the true actions, split near (< 4 m from the ball at window start); sign agreement of the predicted vs true change in ball range; correlation of predicted vs true range change. Control outcome = the model's MPC (learned reward head) return, ball progress and closest approach over 30 held-out episodes (mean per model).

## Why a common test set
Each setup's own validation split holds different episodes (the last 10% of its data), so the printed validation error is not comparable across setups. Example: the aim2 setup prints 1.15 vs 0.37-0.52 for the others, only because its validation episodes are different/harder.

## Results (Spearman rho, uncorrected p; about 11 metrics x 3 outcomes were examined, so treat single p-values loosely)
All 21 models:
| metric | return | ball progress | closest approach |
|---|---|---|---|
| own validation error, 2 s | +0.04 [0.88] | +0.18 [0.44] | +0.26 [0.26] |
| action-response diagnostic error | -0.27 [0.24] | +0.24 [0.30] | +0.66 [0.001] |
| ball position error, common test set | -0.59 [0.005] | -0.13 [0.58] | +0.74 [<0.001] |
| ball position error, near ball | -0.66 [0.001] | -0.34 [0.13] | +0.68 [0.001] |
(lower position error goes with higher return and smaller closest approach)

The non-polar models are far worse and far weaker players (return -1.3 vs 14-19), so they inflate these numbers. Polar models only (18 models, 4 setups):
| metric | return | ball progress | closest approach |
|---|---|---|---|
| own validation error, 2 s | +0.15 [0.56] | +0.25 [0.31] | +0.25 [0.31] |
| action-response diagnostic error | +0.15 [0.54] | +0.55 [0.019] | +0.46 [0.054] |
| ball position error, common test set | -0.35 [0.16] | +0.05 [0.83] | +0.59 [0.010] |
| ball position error, near ball | -0.46 [0.056] | -0.24 [0.33] | +0.49 [0.041] |
| range-change sign agreement | +0.61 [0.008] | +0.53 [0.023] | -0.15 [0.57] |
| range-change correlation | +0.53 [0.025] | +0.32 [0.19] | -0.33 [0.18] |
Within a setup (seed-to-seed variation only, pooled after demeaning by setup, n=18): none of the metrics predict return or closest approach reliably (all |rho| <= 0.53, and the one nominally significant case has the wrong sign: larger position error, higher return, rho +0.53, p 0.023).

## Reading (honest)
- The validation error I reported throughout the project does not predict control performance (rho about 0.0-0.25, all not significant). It is also not comparable across setups.
- Metrics that look at the ball's range relative to the agent on a common test set do track control quality across setups: the polar models' range-change sign agreement correlates +0.61 with return, and position error tracks closest approach (+0.59). This is consistent with docs 12-16: the planner needs to know whether a driving action brings the ball closer.
- Caveats that limit the claim: only 4-5 independent training setups (seeds within a setup are not independent evidence of a setup effect), no metric explains seed-to-seed differences, the diagnostic error is positively (not negatively) related to ball progress, and many correlations were looked at. A fair summary is: "standard validation error is uninformative here; a ball-range sign/position check on a common set is a promising candidate that needs more setups to confirm".
- Not done: more training setups (e.g. varying data size, model size, steps), a predeclared metric, held-out confirmation.
