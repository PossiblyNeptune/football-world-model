# 16 - Frame bug in the scripted bots, corrected bot, and aim2 data (2026-12-03, cloud workspace)

## Bug
collect_data.py's `chase` and `aim` bots assumed forward = +x in the egocentric frame and used steer = 2*atan2(y, x). Measured in this simulator (200 sticky/aim episodes): while driving forward with the ball at x > 0.7 r the range changes +0.008 m/step; with x < -0.7 r it changes -0.072 m/step. So forward is **-x**, and steer+ lowers atan2(y, -x) (slope -0.073 rad/step per unit steer, corr -0.56). The old bots therefore steered by the wrong convention and only reached the ball by partly accidental driving. Old aim data: ball reached (<1 m) in 70% of episodes, net ball progress -0.21 m (39% of episodes > +1 m, 41% < -1 m).
This also affects the earlier reference numbers: "aim bot" and "chase bot" in docs 11-15 and every BC model trained on "aim" data (BC 16.8 / 20.9, aim 18.7) used the mis-framed bot. Those numbers are real measurements of that bot, but it is a weaker baseline than a correct scripted bot.
Note: the model-vs-data findings in docs 12-14 about forward-drive/ball-ahead (derived from the same data) used raw cosines; the sign statement in doc 12 is the corrected one.

## Corrected bot `aim2`
Flip x to the forward frame, aim 3 m behind the ball on the ball-to-goal line, drive only if heading error < 1.2 rad, steer 2*angle, no kicks. 30 held-out episodes (seeds 900000+): kicking when aligned (ball ahead and goal within 0.35 rad) was -1.7 return / -3.6 m; kicking whenever the ball is close and ahead was 11.7 return / -2.2 m; **no kick: return 26.6 (se 11.5), ball progress +3.35 m (se 2.84), 2 goals for, 1 against**; reached the ball every episode. High variance: ball progress ranges -24 m to +46 m. (Single policy variants tested on the same 30 episodes: some selection among 3 variants.)

## Does aim2 data help the learned system? (5 seeds, polar d64, 4000 steps, 500 episodes = mix 200 + holdlong 200 + aim2 100)
| Controller | Return | Ball progress (m) | Closest (m) |
|---|---|---|---|
| MPC learned head, mix+holdlong (doc 14) | 19.19 (3.03) | 0.69 (0.62) | 4.45 |
| MPC learned head, + aim2 data | 18.12 (2.44) | 0.59 (0.55) | 5.03 |
| BC trained on aim2 episodes | 14.39 (2.58) | -0.22 (0.46) | 4.42 |
| BC trained on old aim episodes (docs 11-14) | 20.89 (7.54) | 0.76 (1.94) | 0.70 |
| aim2 bot itself (30 eps) | 26.6 (se 11.5) | +3.35 (se 2.84) | |
MPC with vs without aim2 data: return -1.08 (Welch p 0.56), ball progress -0.10 (p 0.80); no difference. Zero goals in 150 MPC episodes. The forward-effect diagnostic for these models is wrong again (standstill/forward model -0.19 vs real -2.67; moving/forward +0.09 vs -5.25).

## Reading
- The corrected bot is a much better teacher/baseline than the old one, but a world model + planner trained with it does not benefit; ball progress stays about +0.6 m.
- BC on aim2 (14.4) is worse than BC on the old bot (20.9) even though the aim2 bot is better; BC copies the average and the aim2 bot is very high-variance, and the BC trained on aim2 episodes seems to drive close but not push consistently. Not investigated further.
- Honest status: the learned planner reaches the ball and earns the shaping return (18-19, level with the old aim bot) but does not move the ball toward goal; the new corrected bot does (+3.35 m).
Suggested next: a comparison of the planner with a hand-written dribble heuristic as the CEM prior; larger models / more steps; rerun the 'aim' reference baselines with aim2 for a fair comparison.
