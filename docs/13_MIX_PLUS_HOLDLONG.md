# 13 - Mixed + long-hold data (2026-12-03, cloud workspace)

Data: 200 `mix` episodes + 200 `holdlong` episodes (400 total). Polar, d64, 2 layers, 4000 steps, repeat 8, 3 seeds, 30 eval episodes per seed, same held-out seeds as results_polar/ and results_hold/. Results: results_mh/, runs_mh/.

| MPC (learned reward head) | Return (v2) | Ball progress (m) | Closest approach (m) | Goals |
|---|---|---|---|---|
| mix only (results_polar) | 14.59 (sd 4.30) | +0.97 | 9.4 | 1 in 90 runs |
| holdlong only (results_hold) | 14.00 (sd 1.35) | -0.33 (0.47) | 5.51 (0.67) | 0 |
| mix + holdlong (results_mh) | 18.19 (sd 3.16) | +0.48 (0.59) | 4.61 (1.18) | 0 |
Reference: aim bot 18.73 (se 5.38), BC 16.82 (sd 5.94), random -2.06 (se 1.38). MPC with state-computed reward: -1.15 (2.40), about random.

Model quality (3-seed mean): normalised error 0.061 / 0.219 / 0.382 / 0.694 at horizons 1/5/10/20 (no-change 0.56 / 1.13 / 1.37 / 1.55); slightly worse than holdlong-only (0.049 / 0.177 / 0.369 / 0.639).

## Important caveat: the diagnostic and the planner disagree
Action-response diagnostic (3-seed mean) for this model: standstill/forward model +0.42 vs real -2.67; moving/forward model +2.66 vs real -5.25. The forward sign is wrong again, so the model is NOT fixed by adding holdlong data to the mix. Yet the planner scored best here.
Honest reading: the planner's 18.19 is statistically indistinguishable from the other two settings given 3 seeds and sd 1.4-4.3 (differences of 3-4 are about one seed sd), and it cannot be credited to a more accurate action model. The learned reward head and the closing-in shaping reward likely carry much of the return. Do not claim this as evidence that the world model is correct; it is evidence that MPC with this model matches the scripted aim bot on this shaped return, with 0 goals.
Untested: more seeds (5+) for a significance test; a paired comparison per eval episode; a larger model.
