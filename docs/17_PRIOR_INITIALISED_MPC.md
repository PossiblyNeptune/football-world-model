# 17 - Does the world model improve on a good scripted policy? (2026-12-04, cloud workspace)

Test of the project's central claim. New controller `mpc_prior` in eval_in_sim.py: CEM starts from the corrected aim2 bot's action (held over the horizon) instead of zero, then the learned world model + learned reward head pick among sampled variations. Models: the 5 mix+holdlong world models (runs_mh), 30 held-out episodes per seed, same seeds 900000+ as every other controller. Results: results_prior/prior_s*.json.

| Controller | Return | Ball progress (m) | Closest (m) | Goals |
|---|---|---|---|---|
| aim2 bot alone (30 eps, se) | 26.6 (11.5) | +3.35 (2.84) | 0.69 | 2 for / 1 against |
| MPC from zero (doc 14, 5 seeds, sd) | 19.19 (3.03) | +0.69 (0.62) | 4.45 | 0 |
| MPC starting from the aim2 action (5 seeds, sd) | 14.19 (6.49) | -0.80 (1.52) | 1.15 (0.35) | 1 in 150 episodes |
Per-seed return with prior: 15.1, 8.5, 9.6, 12.9, 24.8. Prior vs zero-init: return -5.0 (Welch p 0.17), ball progress -1.5 m (p 0.095), neither significant with 5 seeds. Pooled over 150 episodes, ball progress is -0.80 m (se 0.66) versus +3.35 m (se 2.84, 30 episodes) for the bot alone.

## Reading (honest)
- Letting the learned model and reward head choose among variations of a good policy made it worse, not better: return 26.6 -> 14.2, ball progress +3.35 -> -0.80 m. The planner reaches the ball (1.15 m closest) but then selects actions that do not push it toward the goal.
- So in this project the learned model does NOT improve on the scripted bot, and the central hypothesis ("a world model helps choose better actions than the policy alone") is not supported. Likely reasons (not tested): the reward head and predictions are accurate enough to approach the ball but not for contact/push dynamics; the forward-effect error persists in these models; 2 s open-loop horizons with only 64 samples.
- The aim2 estimate has high variance (30 episodes, se 11.5 on return), so the size of the gap is uncertain, but the direction was consistent: 4 of 5 seeds scored below the bot's mean.
