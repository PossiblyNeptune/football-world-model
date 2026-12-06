# 20 - Cross-embodiment test: BOXHEAD + ANT in one world model (2026-12-04, cloud workspace)

Question: when ANT data is scarce, does training one model jointly with BOXHEAD data help predict ANT dynamics?
Setup: ANT data = 50% sticky + 50% long-hold random-action episodes (20, 50 or 150 episodes, ANT state 55 -> 61 with polar features, action dim 8). Arms: (a) ANT only, 4000 steps; (b) joint with 400 BOXHEAD episodes (mix+holdlong), 8000 steps so ANT sees about the same number of ANT updates. Polar, d64, 2 layers, repeat 8, 2 seeds per cell = 12 models. Scored on 30 fresh ANT test episodes (collect seeds 91, 92; 15 sticky + 15 long-hold) with true actions: mean ball-position error after 10 model steps (2 s), plus the predictor "nothing changes". Script ant_eval.py, data ant_results.json.

| ANT episodes | ANT-only error (m) | joint error (m) | no-change (m) | range-change corr (both arms) |
|---|---|---|---|---|
| 20 | 15.13 (14.15, 16.11) | 14.08 (13.38, 14.77) | 7.20 | -0.03 to 0.03 |
| 50 | 9.96 (10.09, 9.84) | 9.36 (8.90, 9.81) | 7.20 | -0.01 |
| 150 | 7.61 (7.44, 7.77) | 7.98 (7.84, 8.13) | 7.20 | 0.00 to 0.01 |

## Reading (honest)
- Both arms are WORSE than the trivial no-change baseline (7.20 m) at every data size, and the correlation between predicted and true change in ball range is about zero. So none of these ANT models has learned ball motion usable for planning; the comparison between arms is a comparison of two failures.
- Joint training lowers the error at 20 and 50 ANT episodes (by about 1.0 and 0.6 m, lower in both seeds at 20 and in 1 of 2 at 50 with one overlap) and is slightly worse at 150 (+0.4 m). That is weak, inconsistent evidence of benefit from sharing data when ANT data is tiny, not a demonstrated transfer effect.
- Likely reasons (untested): the random/sticky ANT policies rarely bring the ANT near the ball (no windows had the ball within 4 m, so near-ball error could not be computed), so there is little ball dynamics in the data; the model is small; ANT has 8 actions and a larger state.
- What this does not show: any result about control with ANT, or ANT with purposeful play data. A meaningful transfer test needs ANT data with real ball contact (e.g. a scripted approach policy for ANT), a no-change-beating ANT model first, and fine-tuning from a BOXHEAD-pretrained model rather than joint training.
