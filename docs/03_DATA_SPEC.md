# Data specification

## 1. Source
Self-generated rollouts from dm_control soccer (Apache-2.0 library, VERIFIED on PyPI). No external dataset is downloaded, so there is no dataset licence or availability risk.

## 2. Collection protocol (collect_data.py, VERIFIED to run)
- Environment: soccer.load(team_size=2, walker_type=BOXHEAD or ANT, time_limit=T seconds, random_state=seed)
- Control rate: about 40 steps per game-second (121 steps for a 3 s episode, VERIFIED). 10 s ~ 400 steps.
- Policies: random, sticky (hold a random action for 5..20 steps), chase (drive at the ball), aim (get behind the ball on the line to the opponent goal, push and kick; BOXHEAD only), mix (cycles random / sticky / aim). BOXHEAD action names are roll, steer, kick (VERIFIED).
- All 4 players are controlled by the same policy kind; player 0 is the recorded agent.

## 3. Episode file schema (.npz)
| Key | Shape | Type | Notes |
|---|---|---|---|
| states | (T+1, S) | float32 | S=36 (BOXHEAD), 55 (ANT) |
| actions | (T, 4, A) | float32 | A=3 or 8; all four players |
| rewards | (T,) | float32 | player 0 environment reward (mostly 0); compute shaped reward from stats at training time |
| frames | (T+1, H, W, 3) | uint8 | only with --render; default top_down camera |
| meta | (3,) | str | walker, policy kind, seed |

| stats | (T+1, 8) | float32 | VERIFIED saved: vel_to_ball, closest_vel_to_ball, veloc_forward, vel_ball_to_goal, home_score, away_score, ball_goal_dist (m, ball to opponent goal), ball_agent_dist (m) (keys in stats_keys). Older data with 6 columns works only with --reward v1. The shaped reward in doc 02 is computed from these at training time. |
| stats_keys | (6,) | str | names for the stats columns |

Episodes can end early: a goal ends the episode (VERIFIED: one chase episode ended at 235 of 400 steps when the away team scored). Training code handles variable lengths.

## 4. Target sizes (PLAN)
- Pilot: 20 episodes per walker, state-only, to check the pipeline.
- Main: about 1,000 episodes per walker, 10 s each, about 400k steps per walker.
- Rough storage: states 400k x 36 x 4 B ~ 58 MB; frames 400k x 64x64x3 ~ 4.9 GB uncompressed (less with npz compression). Fits your 340/477 GB-used disk (about 137 GB free).

## 5. Data mix (an experimental variable)
Default mix: 1/3 random, 1/3 sticky, 1/3 chase. Ablate: random-only, sticky-only, chase-only, and different weights. Report which mix gives lowest long-horizon error and best planning return.

## 6. Splits
- Split by episode seed, never by timestep: train 80%, validation 10%, test 10%.
- Keep a separate set of held-out seeds for final real-simulator evaluation of policies.
- Fit normalisation statistics on train only.

## 7. Quality checks before training
- No NaNs; action ranges inside spec bounds; episode lengths consistent.
- Plot a few episodes (ball distance, player speed) and a few frames.
- Check the chase policy actually reduces ball distance on average.
- Check the shaped reward varies (is not constant).
