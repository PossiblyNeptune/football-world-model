# Status log

## 2026-12-04: central test is negative (docs/17)
mpc_prior (CEM started from the corrected aim2 action, learned model and reward head choose among variations; 5 mix+holdlong models x 30 episodes): return 14.19 (sd 6.49), ball progress -0.80 m (sd 1.52), closest approach 1.15 m, 1 goal in 150 episodes. aim2 bot alone: 26.6 (se 11.5), +3.35 m (se 2.84), n=30. MPC from zero: 19.19, +0.69 m. Prior vs zero-start: return -5.0 (p 0.17), progress -1.5 m (p 0.095). The model reaches the ball but does not choose pushing actions; untested causes: forward-effect error, contact dynamics, short open-loop horizon, only 64 samples.

## 2026-12-03 (final of this session): corrected chase bot, fair scripted table (docs/16)
Scripted bots, 30 held-out episodes, mean (se); goals for/against over the 30:
| bot | return | ball progress (m) | closest (m) | goals |
|---|---|---|---|---|

| random | -2.06 (1.38) | -0.38 (0.26) | 21.25 | 0 / 0 |
| sticky | -0.32 (0.52) | -0.04 (0.04) | 20.66 | 0 / 0 |
| chase | 3.01 (9.31) | -2.37 (2.32) | 1.32 | 0 / 4 |
| aim | 18.73 (5.38) | -0.19 (1.27) | 1.25 | 0 / 0 |
| chase2 | 3.23 (11.22) | -1.96 (2.73) | 0.69 | 1 / 3 |
| aim2 | 26.63 (11.47) | 3.35 (2.84) | 0.69 | 2 / 1 |

Chase2 (corrected frame, drives at the ball) reaches it (0.69 m) but scores nothing and concedes 3 goals, i.e. reaching the ball is not enough. aim2 is the only scripted bot with positive ball progress.

## 2026-12-03 (newest): see docs/16 (frame bug in aim/chase bots, corrected aim2 bot, aim2 data gave no gain)

## 2026-12-03 (earlier): forward-effect error found and mostly fixed with long-hold data (cloud workspace)

Full write-up: docs/12_HOLDLONG_FINDING.md. Data: new `holdlong` policy (hold an action 0.6-3 s). Results: results_hold/, runs_hold/.
- Cause: aim-bot movement data almost always has the ball ahead when driving forward (84% of far-away forward steps had the ball behind it only in the aim data's own frame of reference is the confound; random/sticky data cover both cases).
- Screening (1 seed, mean abs action-response error): mix 3.21 m, sticky 1.56 m, holdlong 1.29 m. Forward sign now correct.
- 3 seeds, holdlong: MPC (learned reward head) return 14.00 (sd 1.35) vs 14.59 (sd 4.30) before; closest approach 5.5 m vs 9.4 m; ball progress -0.33 m vs +0.97 m; 0 goals. So the return did not improve; the planner is more consistent, not better at scoring.
- Untested: mix + holdlong data.

## 2026-12-03 (latest): polar representation, 3-seed run (cloud workspace, NOT your laptop)

Change (--polar): each egocentric position (ball, teammate, 2 opponents, 2 goal centres) is modelled as (range, cos bearing, sin bearing, z) instead of (x, y, z); state dims 36 -> 42. The index layout was verified against real observations for BOXHEAD (36) and ANT (55) before use. Everything else is identical to the baseline 3-seed run: same 200 episodes, d64, 2 layers, 4000 steps, repeat 8, reward v2, 30 held-out evaluation episodes, same seeds 0 1 2. Files: results_polar/, runs_polar/ (the earlier baseline stays in results/, runs/). Pipeline: POLAR=1 RUNS_DIR=runs_polar RESULTS_DIR=results_polar bash run_pipeline.sh (scripted results and BC were reused).

### Action response (diagnose_model.py, 8-start screen, seed 0): mean abs error 6.11 m -> 3.21 m. Steering rows 6.63 m -> 0.96 m (the hypothesis that rotation/bearing was the main problem held). Over 3 seeds the polar steering rows have mean abs error 0.8-1.5 m. NOT fixed: driving forward still has the wrong sign (standstill/forward real -2.67 m, model +1.71 m; moving/forward real -5.25 m, model +5.46 m).

### Controllers (30 held-out episodes; learned = mean of 3 seed means, sd across seeds)
| Controller | Return (v2) | Ball progress (m) | Closest to ball (m) | Goals for |
|---|---|---|---|---|
| random | -2.06 (se 1.38) | -0.38 | 21.2 | 0 |
| aim bot | 18.73 (se 5.38) | -0.19 | 1.3 | 0 |
| behaviour cloning | 16.82 (sd 5.94) | -0.35 | 0.7 | 0 |
| MPC baseline model, learned reward head | -1.29 (sd 4.59) | +0.04 | 13.4 | 0 |
| MPC polar model, learned reward head | 14.59 (sd 4.30) | +0.97 | 9.4 | 1 in 90 episode runs |
| MPC polar model, reward from predicted states | -1.61 (sd 0.71) | -0.14 | 20.3 | 0 |
Polar MPC (learned head) per-seed returns 15.2, 18.6, 10.0 and closest approach 8.2, 9.5, 10.4 m: all three seeds are positive. Paired over the 30 evaluation episodes (seed-averaged returns): +16.65 (se 2.20) vs random; +15.88 (se 3.22) vs the baseline-model MPC.

### What this supports
- Supported: with the polar representation, MPC using the learned reward head beats random play in all 3 seeds and replicates (the earlier single-seed result did not). The cause I proposed (bearing error in the model) was tested by changing the representation and the fix worked.
- Not distinguishable: polar MPC (14.6) vs the aim bot (18.7) and behaviour cloning (16.8); the differences are inside the noise. So planning with the world model now matches the scripted/BC baselines on this return, but does not beat them.
- Still not achieved: it never reaches the ball (closest approach 8-10 m vs about 1 m for the bots), and it scored 1 goal in 90 episode runs (not enough to claim anything). The state-derived-reward MPC still does not work.
- Likely limiter (hypothesis): the model still predicts the wrong sign for the effect of driving forward on the ball's range, which would stop the planner from closing the last distance.
- Return is dominated by the approach-ball term, so a good return mostly means "moves toward the ball".
- Caveats: one dataset (200 episodes), tiny model, one reward definition, 3 seeds; the 'sign' result is from 8-start diagnostics; world-model validation errors are not comparable between feature spaces (no-change baseline is 0.559 vs 0.641).

### Next candidates
Fix the forward-response sign (more data near the ball, a larger model on your GPU, or give the model heading-relative velocity features), then run the A1/A3/A6/A10 ablations; test ANT/two embodiments with the polar features (same layout, S=55 -> 61).

## 2026-12-03 (later): screening fixes for the model's action response (cloud workspace, 1 seed each, NOT your laptop)

Goal: find out whether data or model size fixes the poor action response before spending a 3-seed run. Rule set in advance: re-run the 3-seed pipeline only if a variant clearly improves the real-simulator diagnostic. Result: no variant did, so no 3-seed re-run was done. Raw files: results/screening/.

### Variants (all seed 0, repeat 8, reward v2; diagnose_model.py with 8 starts, H=10 model steps = 2 s)
| Variant | Training data | Model | Mean abs error (m) | steer rows | forward/back rows | Sign right (rows with real change > 0.5 m) |
|---|---|---|---|---|---|---|
| baseline | 200 episodes mix | d64, 2 layers, 4000 steps | 6.11 | 6.63 | 5.59 | 1/4 |
| V1 | 200 episodes sticky only | same | 7.32 | 6.78 | 7.86 | 3/4 |
| V2 | mix + sticky interleaved (400) | same | 6.79 | 6.99 | 6.59 | 2/4 |
| V3 | 200 episodes mix | d128, 3 layers, 8000 steps (about 33 min on 2 cores) | 6.26 | 8.42 | 4.10 | 2/4 |
Note: the 'sign right' counts rest on only 4 rows, so they are weak evidence. The baseline's 8-start diagnose.json overwrote the 6-start file in the cloud copy only; the earlier 6-start numbers in this log are unchanged.

### Findings
1. The model does use its action input: on validation data, zeroing the actions raises error about 2-3x (h5 0.32 -> 1.03; h10 0.49 -> 1.16) and shuffling them within an episode raises it similarly (h10 1.36). So the poor diagnostic is not 'ignores actions'.
2. Hypothesis (NOT confirmed): part of that dependence is a shortcut, because the aim bot's actions are a function of the state. Adding state-independent sticky data (V1, V2) did not clearly help (V1 got more signs right but with larger error), so this is unproven.
3. Where the error is: at 10 model steps (2 s), the baseline's median bearing error of the ball is 31 deg (0.53 rad) against 0.70 rad for predicting no change, and its median range error is 3.95 m. Bearing error alone gives a median chord error of 5.7 m of the 8.7 m total position error. So most of the error is in rotation (the ball's direction), not its distance. For a ball 10-30 m away, a 30 deg error is metres. Here the planner's reward uses distance computed from predicted x, y, so rotation errors corrupt it.
4. The larger, longer-trained model V3 halved the range error (3.95 -> 2.10 m) and reduced bearing error to 24 deg (0.42 rad), and its forward/back error improved (5.59 -> 4.10 m), but its steering rows got worse (6.63 -> 8.42 m), so the overall diagnostic did not improve.
5. Validation errors are not comparable across datasets (each variant has its own validation set).

### Not tested (candidates, in order of my judgement)
- Predict the ball in polar form (range, bearing as sin/cos) or predict the agent's rotation explicitly, since errors are dominated by bearing. Unproven.
- Larger/longer models and more seeds; V3 suggests model capacity matters but costs 33 min per run on 2 cores, so use your GPU.
- Training on the diagnostic regime (constant actions from standstill), or a loss that weights bearing.
- Replace the state-derived reward with the learned head only after the model improves; planning needs bearing right to reach the ball.

## 2026-12-03: full multi-seed run (cloud workspace, NOT your laptop)

Setup: run_pipeline.sh with EPISODES=200 (collect seed 2), SEEDS 0 1 2, STEPS=4000, D=64, LAYERS=2, repeat 8, 30 held-out evaluation episodes per controller. Ran on a 2-core cloud machine, about 42 minutes in total (data collection about 9 minutes). Files: results/SUMMARY.md, controllers.csv, two PNGs, per-seed JSON in results/ and runs/ (checkpoints and data not copied). The numbers in the tables below were recomputed from the raw per-seed JSON and match SUMMARY.md.

### World model (validation, normalised state MSE; mean (std across 3 seeds))
| Horizon (model steps; 8 sim steps each) | 1 | 5 | 10 | 20 |
|---|---|---|---|---|
| model | 0.140 (0.005) | 0.339 (0.021) | 0.518 (0.026) | 0.771 (0.063) |
| predict no change | 0.641 | 1.303 | 1.523 | 1.533 |
Consistent across seeds: about 2-4x lower error than no-change at every horizon.

### Controllers (mean; scripted = SE over 30 episodes, learned = std across 3 seeds)
| Controller | Return (v2) | Ball progress (m) | Closest to ball (m) | Goals against |
|---|---|---|---|---|
| random | -2.06 (1.38) | -0.38 (0.26) | 21.3 | 0 |
| sticky | -0.32 (0.52) | -0.04 (0.04) | 20.7 | 0 |
| chase bot | 3.01 (9.31) | -2.37 (2.32) | 1.3 | 0.13 per episode |
| aim bot | 18.73 (5.38) | -0.19 (1.27) | 1.3 | 0 |
| behaviour cloning | 16.82 (5.94) | -0.35 (1.50) | 0.7 | 0 |
| MPC, reward from predicted states | -2.69 (2.27) | -0.14 (0.00) | 19.9 | 0 |
| MPC, learned reward head | -1.29 (4.59) | +0.04 (0.16) | 13.4 | 0 |
No controller scored a goal.

### What this shows (and corrects)
- CORRECTION: the earlier single-seed result that MPC with the learned reward head beat random play (return 14.6, closest approach 9 m) did NOT replicate. Across 3 seeds its return is -1.29 (std 4.59; per-seed +2.43, +0.11, -6.42), indistinguishable from random/sticky. The earlier result was one model on one dataset; treat it as luck or noise.
- What does hold: the learned-head MPC gets closer to the ball than random on all 3 seeds (closest approach 11.4, 13.0, 15.9 m vs 21 m), but it never reaches it, and the state-reward MPC does not approach at all (19.9 m).
- Behaviour cloning on 'aim' episodes reproduces the aim bot (return 16.8 vs 18.7; closest 0.7 m) and is stable across seeds. The scripted/BC controllers are the strong baselines; planning with this world model does not yet beat them or random.
- Likely reason (action response diagnostic, mean over 3 seeds, change in agent-ball distance in m, real vs model): the model's response to actions is poor, e.g. standstill/back real +1.66 vs model -1.98; standstill/steer- real 0.00 vs model -5.18; mean absolute errors 4-10 m. Good rollout error on average (table above) does not imply good action response, because the validation windows are mostly passive drift or scripted-bot motion.
- Not tested: whether more data, a larger model, longer training, or action-focused data fixes the action response; any ablation (A1-A10); ANT / two embodiments; pixels.

## 2026-12-02 (cloud-sandbox tests, NOT your laptop, NOT final results)

### Verified
- dm_control soccer: BOXHEAD action dim 3, ANT 8; HUMANOID fails to load (skip).
- 10 s episode = 400 steps at about 40 steps per game-second. Goals end an episode early.
- stats_* observations vary and are usable for a shaped reward. Under chase play stats_vel_to_ball averaged +1.5 (agent approaches the ball); under random play about -0.1. stats_vel_ball_to_goal was mostly negative under chase (the heuristic does not aim at the opponent goal; it produced an own-goal in 1 of 30 episodes).
- Unexplained: stats_veloc_forward was negative (mean about -2) under chase while vel_to_ball was positive. Check what this stat measures before using it.

### Smoke test of src/train_world_model.py
Setup: 30 episodes per walker (24 train / 3 val / 3 test), tiny model (d=64, 2 layers), 300-600 steps, CPU. Validation has only 45 windows, so treat numbers as a sanity check, not evidence.
- BOXHEAD (600 steps): normalised state MSE model vs no-change: h1 0.039 vs 0.140; h5 0.114 vs 0.354; h10 0.271 vs 0.781; h20 0.472 vs 0.984.
- Both embodiments in one model (400 steps total): BOXHEAD h5 0.170 vs 0.354; ANT h5 0.612 vs 0.792 and ANT h20 1.650 vs 1.650 (no better than no-change). ANT is harder; with so little training this is not a conclusion.
- Checkpoint resume works (resumed from step 300 to 400).

## 2026-12-02 (second session, cloud sandbox, still smoke tests)

### Added
- eval_in_sim.py: runs random / sticky / chase / aim / mpc controllers in the real simulator on held-out seeds (player 0 = agent, players 1-3 sticky).
- MPC: CEM over action sequences scored by the model's predicted reward (H=10, 64 samples, 3 iterations, replan every 2 steps).
- 'aim' scripted policy for BOXHEAD (BOXHEAD action names: roll, steer, kick). Not clearly better than chase in a 12-episode comparison (1 goal each; ball-to-goal speed -0.50 vs -0.30). Do not claim it is better.
- Reward clipping (--rew_clip, default 1.0): unclipped reward made the reward head useless (normalised error 1.09 vs 0.30 clipped).

### Smoke-test numbers (8 episodes per controller, tiny model trained 1500 steps on 24 episodes; high variance, NOT evidence)
| Controller | Shaped return (clipped), mean +/- std | Goals for/against | Ball-to-goal speed |
|---|---|---|---|
| random | 0.13 +/- 3.50 | 0/0 | -0.003 |
| sticky | -4.10 +/- 7.39 | 0/0 | -0.003 |
| chase | 57.96 +/- 150.76 | 0/0 | -0.416 |
| aim | 99.75 +/- 125.64 | 0/0 | +0.022 |
| mpc (tiny model) | 12.43 +/- 28.83 | 0/0 | +0.006 |
Reading: MPC beat random and sticky but not the scripted chasers; standard deviations are far larger than the gaps between scripted controllers, and no controller scored. Returns are dominated by the approach-ball reward term, so they mostly measure "go to the ball".

## 2026-12-02 (third session, cloud sandbox, smoke tests)

### Added
- Reward v2 (distance-based) and 2 new stats columns; src/train_bc.py (behaviour cloning, --kinds); eval_in_sim.py controllers bc / mpc / mpc_head and metrics ball_progress_m, min_agent_ball_dist.
- Planner can score with the learned reward head (mpc_head) or with reward v2 computed from predicted states (mpc).

### Results (10 episodes per controller, held-out seeds, tiny world model: d=64, 2 layers, 2000 steps on 32 train episodes). Smoke test, NOT evidence.
| Controller | Return (v2, clipped) | Goals for/against | Ball progress toward goal, m | Closest agent-ball distance, m |
|---|---|---|---|---|
| random | -2.27 +/- 7.42 | 0 / 0 | -0.63 +/- 1.88 | 22.3 |
| sticky | -1.69 +/- 2.97 | 0 / 0 | -0.13 +/- 0.39 | 22.3 |
| chase | 8.15 +/- 50.20 | 0 / 0.1 | -1.24 +/- 12.09 | 0.7 |
| aim | 19.01 +/- 25.54 | 0 / 0 | -0.58 +/- 6.10 | 0.5 |
| bc (clone of aim) | 22.77 +/- 34.28 | 0 / 0 | +1.21 +/- 6.20 | 0.9 |
| mpc_head | -0.48 +/- 12.47 | 0 / 0 | -0.45 +/- 1.34 | 17.8 |
| mpc (state reward) | -3.05 +/- 4.28 | 0 / 0 | -0.45 +/- 1.34 | 21.9 |
- Behaviour cloning on 'aim' episodes reproduces the bot (validation action MSE 0.039 vs 0.345 for predicting the mean). BC on ALL episodes is useless (0.391 vs 0.402), as expected from imitating a mixture that includes random play.
- Differences between chase / aim / bc are well inside the noise (ball progress std 6-12 m). No controller scored.

### Finding: MPC does not work yet, and why
- Both MPC variants never reach the ball (closest approach about 18-22 m, same as random play), while the scripted bots and BC get within about 1 m.
- Diagnostic (real simulator vs model, constant action for 10 steps from near standstill, 5 starts): the REAL change in agent-ball distance is about 0.01 m for every action (10 steps = 0.25 s, the agent barely accelerates), while the MODEL predicts a drift of 0.3-1.1 m regardless of action, and its response to actions is only weakly related to the real one. So the planner chooses between options that differ by about 1 cm using a model whose error is about 1 m.
- Likely fixes, in order: (1) much longer planning horizon in game time, e.g. action repeat of about 8 steps and 10-20 decisions (2-4 s); (2) train on far more data for longer, and check error in metres at standstill/start-of-episode windows, not only the average over validation windows; (3) check that the model uses its action input (e.g. compare predictions under different actions); (4) only then compare planning against BC.
- The val error vs no-change baseline looks good on average because validation windows are dominated by moving 'aim' episodes; it hides poor behaviour near standstill. Report error by regime.

## 2026-12-02 (fourth session, cloud sandbox, pilot scale)

### Added
- Action repeat (--repeat), diagnose_model.py, controllers evaluated at macro rate.
- Data: 160 BOXHEAD episodes (seed 2, mix of random/sticky/aim); model: d=64, 2 layers, 4000 steps, repeat 8, reward v2 clipped.

### World model (validation, 640 windows, normalised state MSE; model vs no-change)
h1 0.18 vs 0.64; h5 0.39 vs 1.45; h10 0.53 vs 1.62; h20 0.68 vs 1.63 (macro steps; h10 = 80 sim steps = 2 s). Reward-head normalised error 0.32 (it did not learn v2 at repeat 1: 1.24).

### Action-sensitivity diagnostic (6 starts, constant action for 10 macro steps = 2 s; change in agent-ball distance, m, positive = closer)
| regime | action | real | model |
|---|---|---|---|
| standstill | forward | -2.67 | -5.14 |
| standstill | back | +1.66 | +3.25 |
| standstill | steer+ | 0.00 | +2.64 |
| standstill | steer- | 0.00 | -7.07 |
| moving | forward | -5.25 | -9.68 |
| moving | back | +0.03 | +2.39 |
| moving | steer+ | -1.28 | +2.06 |
| moving | steer- | -0.29 | -9.39 |
Reading: real actions now move the agent by metres (was 1 cm at 0.25 s). The model gets the sign right for forward/back but exaggerates about 2x and invents large changes for steering. Mean absolute error 2.6-13 m, so the model is still poor at action effects.

### Controller comparison (30 held-out episodes each, same seeds; mean, standard error). Pilot scale, tiny model.
| Controller | Return (v2) | Ball progress toward goal, m | Closest to ball, m | Goals for/against |
|---|---|---|---|---|
| random | -2.06 (1.38) | -0.38 (0.26) | 21.2 | 0/0 |
| sticky | -0.32 (0.52) | -0.04 (0.04) | 20.7 | 0/0 |
| chase | 3.01 (9.31) | -2.37 (2.32) | 1.3 | 0/4 |
| aim | 18.73 (5.38) | -0.19 (1.27) | 1.3 | 0/0 |
| bc (clone of aim, 53 episodes) | 10.35 (6.64) | -1.60 (1.54) | 0.7 | 0/0 |
| mpc (reward from predicted states) | 0.27 (0.77) | -0.14 (0.15) | 19.9 | 0/0 |
| mpc_head (learned reward head) | 14.63 (3.18) | +1.23 (0.69) | 9.3 | 0/0 |
Paired differences (mpc_head minus other, same seeds): vs random return +16.7 (se 3.0), ball progress +1.6 (se 0.7); vs sticky +15.0 (3.1); vs aim -4.1 (5.8) i.e. not distinguishable; vs bc +4.3 (7.3), not distinguishable; vs mpc +14.4 (3.1).

### Interpretation (what is and is not supported)
- Supported: with action repeat 8 and a 2 s horizon, MPC with the learned reward head moves toward the ball (closest approach 9 m vs 21 m for random) and clearly beats random/sticky on return. This is a large improvement over the repeat-1 result (no approach at all).
- Not supported: that MPC beats the scripted bots or BC (differences within noise), or that it scores (no goals by any learned controller). It does not reach the ball (bots get within about 1 m).
- The state-derived reward failed, plausibly because the model's predicted distance changes are exaggerated/hallucinated (diagnostic above), whereas the reward head is trained on real outcomes. This is a hypothesis, not tested directly.
- Only one seed of the world model was trained; no ablations yet; chase conceded 4 goals in 30 episodes (own goals), a reminder that returns here reward approach more than scoring.

## 2026-12-02 (fifth session, cloud sandbox)

### Added
- run_pipeline.sh (collect -> train world model + BC per seed -> diagnose -> evaluate -> aggregate) and aggregate_results.py (SUMMARY.md, CSV, 2 figures).
- Tested end to end with QUICK=1 (18 episodes, 2 seeds, 200 training steps, 3 evaluation episodes). The numbers from that test are meaningless (models barely trained); it only shows the plumbing works.
- Bug found by that test and fixed: with set -e + pipefail, counting episode files with `ls | wc -l` aborted the script silently when the data folder was empty. It now uses find.
- Chart check: direct labels overprinted when the two error curves converge; fixed (labels separated, legend added).

### Not yet done (updated)
Full-size dataset, 3 seeds of the world model, ablations A1-A10, a model that reaches the ball and scores, ANT/two-embodiment test, imagination-trained policy, pixel model.

### Known limitations of the current code
- World model conditions on player 0's action only (other players' actions are unseen unless --all_players); this makes the other players' motion partly unpredictable.
- Shaped reward weights (1.0 goal-direction ball velocity, 0.1 approach-ball velocity, 10 per goal) are untuned.
- The chase policy ignores the opponent goal.

### Next steps
1. Run on your laptop: collect 200+ episodes per walker (state-only), time it, then train 3 seeds at the default size.
2. Evaluate scripted controllers and MPC with >= 20-50 episodes each; report goals and ball-to-goal speed alongside return.
3. Improve the model's action response (more sticky/aim-style data with varied actions, larger model, longer training; check diagnose_model.py errors shrink) until MPC reaches the ball (target: closest approach near the bots').
4. Then run A1/A3/A6/A10 ablations with 3 seeds and 30+ evaluation episodes per controller; then ANT and the unified model (A8).
