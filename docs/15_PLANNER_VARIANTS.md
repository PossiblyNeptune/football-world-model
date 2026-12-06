# 15 - Planner variants aimed at ball progress (2026-12-03, cloud workspace)

Models: the 5 mix+holdlong world models (runs_mh/bh_r8_s0..4). MPC with learned reward head; 30 held-out episodes per seed, seeds 900000+. Mean of 5 seed means (sd across seeds). Results: results_goal/{gw3,gw10,h20}_s*.json. New option: `eval_in_sim.py --goal_w W` adds W x (predicted decrease of ball-to-goal distance over the horizon, from predicted states, unclipped) to the head score.

| Variant | Return | Ball progress (m) | Closest approach (m) | Goals |
|---|---|---|---|---|
| baseline (goal_w 0, H 10 = 2 s) | 19.19 (3.03) | 0.69 (0.62) | 4.45 | 0 |
| goal_w 3 | -0.84 (1.83) | -0.14 (0.00) | 20.14 | 0 |
| goal_w 10 | -1.62 (1.26) | -0.14 (0.00) | 20.47 | 0 |
| H 20 (4 s) | 13.55 (2.37) | 0.04 (0.53) | 8.12 | 0 |
Welch p for return vs baseline: goal_w 3 and 10 < 0.001; H 20 = 0.012.

## Reading
- Neither idea helped; both hurt. Extra weight on predicted ball-to-goal progress collapses the planner to random-level behaviour: it no longer approaches the ball. Likely reason (hypothesis, not tested): predicted ball and goal positions in the agent's moving frame are noisy, so the unclipped term is dominated by model error and the planner chases that error instead of the ball. The state-computed-reward MPC (docs 11-13) fails the same way, which supports it.
- A 4 s horizon is worse than 2 s (model error grows with horizon; 4 s error is about 0.7+ in normalised units).
- Ball progress stays near zero in every setting, and even the scripted aim bot and BC do not move the ball toward goal (about -0.2 to -0.35 m). So the missing piece is probably not the planner weighting; the agents rarely hit the ball at all in a 10 s episode, and there is little kick/contact data (the aim policy in particular does not kick on purpose). Untested next steps: a data policy that dribbles/kicks toward goal; an ego-frame-free (world-frame) state for ball and goal; longer episodes.
