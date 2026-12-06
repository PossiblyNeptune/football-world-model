# Experiment plan

## 1. Rules for every experiment
- >= 3 seeds (use 0, 1, 2; add more if variance is high). Report mean +/- std.
- One config file per run; the seed is inside it. Log to Weights & Biases (or CSV) and tag the git commit.
- Evaluate on held-out episode seeds; never tune on the test split.
- Fill templates/EXPERIMENT_LOG_TEMPLATE.md for each experiment, including failures.

## 2. Baselines
| ID | Baseline | Purpose |
|---|---|---|
| B0 | Random policy | Floor |
| B1 | Behaviour cloning (src/train_bc.py). B1a: clone 'aim' episodes only (strong baseline); B1b: clone all episodes (same data as the world model; expected weak) | Policy-only reference |
| B2 | "Predict no change" (s_{t+1}=s_t) | World-model floor |
| B3 | Linear / MLP one-step model | Is a transformer needed? |

## 3. Metrics
World model: normalised MSE at horizons 1, 5, 10, 20; reward prediction error; (pixels) PSNR or latent error and a visual check.
Control: mean shaped return per episode, goals per episode, mean ball-to-goal progress, evaluated in the REAL simulator on held-out seeds.
Gap: imagined return minus real return for the same policy.
Cost: training time and inference time per planning step.

## 4. Ablations (each row = one table in the write-up)
| ID | Question | Variants |
|---|---|---|
| A1 | Does the rollout (multi-step) loss help? | one-step only vs +rollout loss |
| A2 | State vs pixels | state model vs pixel-latent model |
| A3 | Data mix | random-only / sticky-only / chase-only / mixed / re-weighted |
| A4 | Context length | K = 1, 4, 8, 16 |
| A5 | Planning horizon | H = 5, 10, 20 steps; N candidates 64 vs 256 |
| A6 | Does planning/imagination help? | BC alone vs BC + MPC vs imagination-trained policy |
| A7 | Reward head | learned reward vs hand-computed shaped reward in planning |
| A8 | Embodiments | separate vs unified+token vs unified, no token vs transfer fine-tune |
| A10 | Action repeat / planning horizon in game time | repeat 1 vs 4 vs 8 vs 16 at fixed 2 s horizon (earlier test: repeat 1 + 0.25 s horizon failed; repeat 8 + 2 s partly works) |
| A9 (optional) | Latent vs diffusion pixel model | needs cloud GPU |

Prioritise by expected information: do A1, A3, A6 first, then A8, then the rest. Drop low-value ones rather than running everything shallowly.

## 5. Statistical care
- Report standard deviation across seeds and the number of evaluation episodes per seed (>= 50 if affordable).
- State when differences are within noise instead of claiming wins.
- Never report the best seed alone.

## 6. Output tables to produce
T1 world-model error vs horizon (with baselines). T2 control performance (B0, B1, MPC, imagination). T3 data-mix ablation. T4 embodiment ablation. Figure F1: error-vs-horizon curves. F2: imagined vs real return. F3: side-by-side imagined and real rollout.
