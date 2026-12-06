# 19 - Confirmation run: 10 new training setups (2026-12-04, cloud workspace)

Purpose: test the candidate metrics from docs/18 on new, deliberately varied models. Declared BEFORE seeing results: main check = Spearman correlation across setups of range-change sign agreement (common fresh test set) with planner return; secondary = ball-position error vs closest approach. Everything else below is exploratory.
New setups (all polar, repeat 8, seed 10, one model each, 400 interleaved mix+holdlong episodes unless noted): 300 / 1000 / 2000 training steps, width 32, width 128, 1 layer, 3 layers, 100 episodes, 200 episodes, sticky-only data (200 episodes). Each: MPC with learned reward head, 30 held-out episodes. Together with the 4 earlier polar setups (seed-averaged) this gives 14 setups. Script: offline_vs_control.py; data: offline_new.json, setups_14.json.

## Results
| Check | All 14 setups | New 10 only | 13 setups (no 300-step model) |
|---|---|---|---|
| MAIN: range-sign agreement vs return | rho +0.56, p 0.035 | +0.48, p 0.16 | +0.47, p 0.10 |
| SECONDARY: ball-position error vs closest approach | +0.64, p 0.014 | +0.72, p 0.019 | +0.55, p 0.052 |
| exploratory: range-change correlation vs return | +0.82, p <0.001 | | +0.77, p 0.002 |
| exploratory: ball-position error vs return | -0.76, p 0.002 | | -0.70, p 0.008 |
| exploratory: position error near ball vs return | -0.80, p 0.001 | | -0.86, p <0.001 |
| exploratory: diagnostic error (docs/11) vs return | -0.43, p 0.12 | | |
Setups sorted by return: 3 layers 22.4, 2000 steps 21.5, 200 episodes 19.7, mix+holdlong 19.2, width 128 19.0, +aim2 18.1, 1 layer 16.2, sticky-only 16.1, 100 episodes 14.9, mix 14.6, holdlong-only 14.0, 1000 steps 12.1, width 32 9.8, 300 steps -0.9.

## Reading (honest)
- The declared main metric (range-sign agreement) is only weakly supported: significant across all 14 setups (p 0.035) but not on the 10 new ones alone (p 0.16) or without the weakest model. I would not claim it.
- The secondary check holds out of sample: ball-position error on the common test set rises with the planner's closest distance to the ball (rho +0.72 on the new 10, p 0.019).
- The strongest relationships were exploratory: the correlation between predicted and true change in ball range, and the ball-position error (especially near the ball), track planner return (rho +0.77 to -0.86, still strong without the 300-step model). They were chosen after looking at data from the earlier 21 models and many metrics were tried, so they are hypotheses for a further fresh batch, not confirmed results.
- Standard own-validation error and the earlier diagnostic remain poor predictors (docs/18).
- Limits: 14 setups, one seed per new setup, seed noise in return is about sd 3, and training length/width/depth confound with each other. Return depends on seed as well, so the correlations partly reflect noise-limited rankings (e.g. 3 layers 22.4 vs 200 episodes 19.7 may be tied).
