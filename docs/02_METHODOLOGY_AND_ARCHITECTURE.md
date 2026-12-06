# Methodology and architecture

All shapes below are PLAN unless marked VERIFIED. Observed state dims (VERIFIED with collect_data.py's
STATE_KEYS): BOXHEAD 36, ANT 55. Action dims (VERIFIED): BOXHEAD 3, ANT 8, one per player (4 players at team_size=2).

## 1. Pipeline
collect episodes -> (encode) -> train dynamics -> evaluate vs horizon -> train/plan in imagination -> test in real sim -> ablate

## 2. Stage A: state-based world model (build this first)
Input: state s_t (36 or 55 floats) and action a_t (3 or 8 floats for the controlled player).
- Per-embodiment input projection: Linear(S_e -> d), per-embodiment action projection: Linear(A_e -> d), d=128..256.
- Embodiment token: learned vector added to every token.
- Dynamics: small transformer (4 layers, 4 heads) over a context of K=8..16 steps of [state token, action token].
- Output heads: next-state delta (predict s_{t+1}-s_t, normalised), reward, optional done.
- Loss: MSE on normalised delta + MSE on reward. Add multi-step rollout loss (unroll H=5..10 steps, feed back own predictions) to fight compounding error.
- Normalisation: per-dimension mean/std computed on the training split only.

## 3. Stage B: pixel world model
- Frames: 64x64 top-down (camera "top_down", VERIFIED to render), uint8.
- Encoder: small conv autoencoder/VAE (latent 32..64 dims) trained first on frames, then frozen. Optional later: frozen DINOv2 features at larger resolution (check 4 GB VRAM).
- Dynamics: same transformer as Stage A but over [latent z_t, action a_t].
- Optional decoder to visualise imagined frames. Loss: latent MSE (+ reconstruction when the decoder is used).
- Optional comparison: a DIAMOND-style diffusion model (pixel space) if time allows; heavier, likely needs cloud GPU.

## 4. Reward
Sparse goal reward was 0 in every test episode (VERIFIED), so use a dense reward. The environment exposes
stats observations (VERIFIED keys exist): stats_vel_ball_to_goal, stats_vel_to_ball, stats_home_score. Candidate shaped reward:
r_t = w1 * stats_vel_ball_to_goal + w2 * stats_vel_to_ball + 10 * goal. Fix weights in config and report them; test sensitivity.
The unclipped reward has heavy spikes (1st/99th percentile about -7.8/+6.5 on pilot data) and the reward head could not learn it (normalised error 1.09). Clipping the per-step reward to [-1, 1] (--rew_clip, default 1.0) lowered that to 0.30 in a small test (different targets, so read as a direction, not a precise gain). The reward weights are untuned; the approach-ball term dominates scripted-bot returns, so also report ball-to-goal speed and goals.

### Reward v2 (default, VERIFIED to run)
Distance-based: r = 4 * (decrease in ball-to-goal distance) + 1 * (decrease in agent-to-ball distance), per step in metres, shaping part clipped to [-1, 1], plus +/-10 for a goal scored/conceded (unclipped). On pilot data the 'aim' bot averaged +0.044 per step and random play about 0. The learned reward head did NOT learn v2 (normalised error 1.24), so the planner computes v2 directly from the predicted states (ball_ego_position = state[0:3]; opponent_goal_mid = state[S-6:S-3]; both in the agent's egocentric frame so distances are frame-invariant). The learned head is kept as 'mpc_head' for comparison.

### Action repeat (--repeat k, VERIFIED to run; needed for planning)
One model step = k simulator steps (k=8 -> 5 decisions per game-second). Training data is decimated per episode offset; the macro action is the MEAN of the k raw actions (exact only when the policy holds an action; an approximation for random play, whose averaged actions carry little signal), and the macro reward is the sum of k raw rewards. Evaluation executes each planned action k times. Reason: at 40 steps per second, the real effect of an action over 10 raw steps (0.25 s) was about 1 cm, far below model error; over 80 raw steps (2 s) it is metres. Split by episode before decimating to avoid leakage.

## 5. Using the model
Option 1, planning (MPC with CEM): sample N=64..256 action sequences of length H, roll out in the model, score by summed predicted reward, execute the first 1..k actions, re-plan.
Option 2, imagination training: actor-critic trained on imagined rollouts started from real states (Dreamer-style, simplified).
Both are compared against behaviour cloning and a no-model baseline (doc 04).

## 6. Two embodiments, one model
- Shared transformer; per-embodiment state and action projections; per-embodiment output heads; embodiment token.
- Tests: (i) separate models, (ii) unified with token, (iii) unified without token, (iv) train on one, fine-tune on the other.
- Report per-embodiment error and return for each, to show positive or negative transfer.

## 7. Failure to analyse on purpose: compounding error
Report one-step, 5-step, 10-step and 20-step error, plus the point where planning with the model stops beating the policy alone.

## 8. Optional extension (not core): language-conditioned VLA
Add templated instructions ("go to ball", "shoot") from event labels, a small pretrained vision-language backbone with LoRA, and an action head written from scratch. Only after the core results exist.
