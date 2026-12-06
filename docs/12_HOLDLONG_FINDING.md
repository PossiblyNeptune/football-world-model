# 12 - Forward-effect error: cause and fix (2026-12-03)

## Cause (corrected 2026-12-03 after doc 16)
In the training data, "drive forward" was confounded with "the ball is BEHIND". Measured frame: forward is -x (doc 16). Among raw steps with roll > 0.5 and ball > 5 m away, the ball was behind (x > 0.7 r) in 84% of aim-bot steps, versus 24-26% for random/sticky data; this is because the old aim bot used the wrong frame and was often driving away from the ball. The earlier version of this section wrongly said "ahead" after I flipped the sign; the first reading was right.
Consequence: in the aim data forward-driving mostly increased the range, so a model fit on it could not learn that forward normally closes the range, and it predicted forward = farther (+2.3 m / +5.6 m vs real -2.6 / -5.2 m).
Sign check of the polar baseline on validation windows (x<-0.5 r = ball ahead): with the ball ahead and driving forward the model was right (100%, n=425); with the ball behind it was right in only 28% of windows (n=23, a small sample).

## Fix
New scripted policy `holdlong` (collect_data.py): hold one random action for 24-120 steps (0.6-3 s). 200 episodes, seed 4, BOXHEAD.
World models trained on this data only (polar, d64, 2 layers, 4000 steps, repeat 8).

Single-seed screening (diagnose_model.py, 8 starts, H=10; mean abs error over 8 rows, m):
| data | mean abs err | standstill/forward model (real -2.56) | moving/forward model (real -5.22) |
|---|---|---|---|
| mix (polar baseline p1) | 3.21 | +2.29 | +5.61 |
| sticky | 1.56 | -0.89 | -0.94 |
| holdlong | 1.29 | -1.12 | -3.90 |

## 3-seed result (results_hold/, runs_hold/; same settings and eval seeds as results_polar/)
| Controller | Return (v2) | Ball progress (m) | Closest approach (m) | Goals for |
|---|---|---|---|---|
| MPC learned reward head, mix data (polar) | 14.59 (sd 4.30) | +0.97 | 9.4 | 1 in 90 runs |
| MPC learned reward head, holdlong data | 14.00 (sd 1.35) | -0.33 (0.47) | 5.51 (0.67) | 0 |
| aim bot | 18.73 (se 5.38) | -0.19 | 1.25 | 0 |
| BC | 16.82 (sd 5.94) | -0.35 | 0.71 | 0 |
MPC with reward computed from predicted states: -1.00 (0.94), about random.
Seed-averaged model error: 0.049 / 0.177 / 0.369 / 0.639 at horizons 1/5/10/20 vs no-change 0.58 / 1.19 / 1.35 / 1.51.
Averaged over seeds, forward rows now have the right sign (-1.68 vs real -2.63; -3.53 vs real -5.24) but still underestimate the size; back/standstill is -> +0.81 vs +1.56.

## Interpretation (honest)
- The sign error is fixed and the planner reaches the ball more consistently and closer (5.5 m vs 9.4 m, lower seed variance).
- Return is statistically unchanged (14.0 vs 14.6; difference far below the seed spread of the baseline), ball progress is not better, and goals remain ~0. The MPC return mostly comes from shaping reward for approaching the ball, not from scoring.
- The model still under-predicts how far driving forward moves the agent (about 60-70% of real).
- Holdlong-only data has no aim-style play near the ball, so kicking/dribbling dynamics are probably poorly covered. Untested hypothesis: training on mix + holdlong should combine both.
Next candidates: mix+holdlong data, more steps / larger model, then ablations.
