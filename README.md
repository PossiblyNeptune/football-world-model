# Football World Model (learned simulator)

## Problem statement
Can a world model trained on video/frames and actions help a football agent choose
better actions than a policy alone, and can one model work across two bodies
(embodiments) with different action sizes?

## Plain-English idea
Let bots play simulated football, record screens + actions, and train a neural
network to predict the next screen from (current screen + action). That network is a
"learned simulator" (world model). Then train a small player INSIDE the imagined
game and test it in the real simulator. The gap between dream score and real score
is the main finding.

## Environment
- Main: dm_control soccer (pip install dm_control; maintained, Apache-2.0)
  -> VERIFIED in test: BOXHEAD action dim 3, ANT action dim 8 (4 players at team_size=2); HUMANOID failed -> skip. See SETUP_WSL2.md
- Optional: Google Research Football (archived Aug 2026, last release 2022, fragile install; use Docker/Python 3.10)

## Pipeline
collect episodes -> encode frames to latents -> train dynamics model (predictive loss)
-> evaluate error vs horizon (1/5/10/20) -> train policy in imagination (optional MPC/CEM)
-> test in real sim -> ablations (>=3 seeds) -> README + short demo video

## Ablations
- world-model loss on/off, latent vs pixel model, prediction horizon
- data mix: scripted vs bot vs random play
- imagined steps used for policy training, with/without reward head
- (extension) LoRA vs full fine-tune, single vs two embodiments

## Hardware plan (RTX 3050 4GB, 16GB RAM, Windows)
- WSL2 (Ubuntu) for the simulator; keep files in WSL filesystem; cap WSL RAM ~10-12GB
- Small images (64x64/96x96), cache frozen-encoder embeddings, mixed precision
- Heavy training on Kaggle/Colab; save checkpoints often (sessions time out)

## First steps
1. Install WSL2, pip install dm_control, run soccer env with random policy
2. Confirm walkers/action sizes and 64x64 rendering speed
3. Write data-collection script, record ~1000 short episodes
Fallback if rendering is slow: train first on state vectors, add pixels later.

## Reference papers to reproduce ideas from
DIAMOND (diffusion world model), Dreamer 4 / DreamerV3, TWISTER

## Documentation
Full set in docs/ - start with docs/00_INDEX.md. Environment: SETUP_WSL2.md. Data: collect_data.py.

## Code status
- collect_data.py: works (state + optional 64x64 frames; saves stats for shaped reward)
- src/train_world_model.py: works (smoke-tested; see docs/11_STATUS_LOG.md)
- eval_in_sim.py: works (scripted controllers + MPC/CEM in the real simulator)
- src/train_bc.py: works (behaviour-cloning baseline)
- diagnose_model.py: real-vs-model action response check
- Action repeat (--repeat 8) implemented. Status after the 3-seed run (docs/11_STATUS_LOG.md): the world model predicts well (2-4x below the no-change baseline) but planning with it does NOT yet beat random or the scripted bots; an earlier single-seed positive result did not replicate. Later work (docs/12-16): long-hold data, corrected scripted bots (forward is -x), planner variants
- run_pipeline.sh + aggregate_results.py: one command for the multi-seed experiment and results tables (tested at tiny scale only)
- Not written yet: imagination-trained policy, pixel encoder

## Results
Newest first (all cloud-workspace runs, BOXHEAD, polar features, d64, 4000 steps, 30 held-out episodes per seed, MPC with the learned reward head):
| Training data | Seeds | Return | Ball progress (m) | Closest approach (m) |
|---|---|---|---|---|
| mix (docs/11) | 3-5 | 14.6 (sd 3.1) | +0.78 | 8.5 |
| mix + long-hold (docs/12-14) | 5 | 19.2 (sd 3.0) | +0.69 | 4.5 |
| mix + long-hold + corrected-bot data (docs/16) | 5 | 18.1 (sd 2.4) | +0.59 | 5.0 |
Scripted references (30 episodes, mean (se); docs/16): random -2.1 (1.4), old aim bot 18.7 (5.4), corrected aim2 bot 26.6 (11.5) with ball progress +3.35 m (2.8). Behaviour cloning on old-aim data 20.9 (sd 7.5, 5 seeds). Details: results*/ folders and docs/11-16.

## Latest finding
- Adding long-hold data (hold one action 0.6-3 s) fixed the model's wrong sign for the effect of driving forward in a one-seed test (mean error 3.21 -> 1.29 m), and the planner approaches the ball much closer (8.5 -> 4.5 m, p about 0.001) with return +4.6 (borderline, p 0.048). But ball progress stays about 0 and there are no goals (docs/12-14).
- That wrong-sign error traced back to a bug in my scripted `aim`/`chase` bots: they assumed forward is +x, while in this simulator forward is -x (docs/16). A corrected bot (`aim2`, no kicks) dribbles the ball toward goal (+3.35 m) but adding its data did not improve the learned planner, and the forward-effect error returned.
- Planner variants (extra ball-to-goal weight, 4 s horizon) made things worse (docs/15).

- Central test (docs/17): starting the planner from the corrected scripted bot's action and letting the learned model choose among variations made it WORSE than the bot alone (return 14.2 vs 26.6, ball progress -0.8 vs +3.35 m; 5 seeds, differences vs zero-start not significant). The hypothesis "a world model improves on the policy alone" is not supported in this project.

- Offline metrics vs control (docs/18): across 21 models the validation error does not predict planner performance; a ball-range sign/position check on a common test set tracks it across training setups (e.g. rho +0.61 with return, 4 setups only). A candidate evaluation metric, not a confirmed one.

- Confirmation run (docs/19, 14 setups): the pre-declared metric was only weakly supported; ball-position error on a common test set did predict closest approach out of sample (rho +0.72); ball-range change correlation and position error track planner return (|rho| 0.77-0.86) but were exploratory.

- Cross-embodiment test (docs/20): joint BOXHEAD+ANT training gave small, inconsistent gains in ANT ball-position error (1.0 m better at 20 ANT episodes, 0.4 m worse at 150), but every ANT model was worse than the no-change baseline, so the test is inconclusive. Needs ANT data with real ball contact.

## Best result so far
The learned planner (world model + MPC with learned reward head) reaches the shaping return of the old aim bot (about 18-19 vs 18.7) and far beats random, with a stable 5-seed spread, but it does not move the ball toward the goal and scores no goals. The corrected scripted bot is the strongest agent in the project (26.6, 2 goals in 30 episodes) but with high variance.
Open issues (and untested ideas: larger model on GPU, more CEM samples, ANT/two-body model): forward-effect error in the model reappears with some data mixes; behaviour cloning on the corrected bot is worse than on the old bot (14.4 vs 20.9, unexplained); the README's older "Pipeline" and "First steps" sections describe the original plan, not what was built.
