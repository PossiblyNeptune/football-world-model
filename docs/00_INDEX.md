# Documentation index

| File | What it is |
|---|---|
| 02_METHODOLOGY_AND_ARCHITECTURE.md | Models, losses, planning, embodiment conditioning, tensor shapes |
| 03_DATA_SPEC.md | How the dataset is generated, schema, sizes, splits |
| 04_EXPERIMENT_PLAN.md | Baselines, ablations, metrics, seeds, evaluation protocol |
| 05_TIMELINE_AND_MILESTONES.md | 6-week plan with checkboxes |
| 06_RISKS_AND_FALLBACKS.md | What can go wrong and what to do |
| 07_REPRODUCIBILITY_GUIDE.md | Repo layout, configs, seeds, logging, checkpointing |
| 08_GLOSSARY.md | Every term used, in plain language |
| 10_REFERENCES.md | Papers and tools |
| 11_STATUS_LOG.md | What has been built and verified so far, limitations, next steps |
| 12_HOLDLONG_FINDING.md | Why the model got the forward effect wrong and the long-hold-data fix |
| 13_MIX_PLUS_HOLDLONG.md | Mixed + long-hold training data, 3 seeds, and why the diagnostic and planner disagree |
| 14_FIVE_SEED_COMPARISON.md | 5-seed comparison with significance tests |
| 15_PLANNER_VARIANTS.md | Extra goal weight and 4 s horizon (both worse) |
| 16_FIXED_AIM_BOT_AND_AIM2_DATA.md | Frame bug in the old scripted bots, corrected aim2 bot, aim2 data result |
| 17_PRIOR_INITIALISED_MPC.md | Central test: learned model on top of a good scripted policy (negative) |
| 18_OFFLINE_METRICS_VS_CONTROL.md | Does offline accuracy predict control? 21 models, common test set, correlations |
| 19_CONFIRMATION_RUN.md | 10 new varied setups; declared metric weakly supported, position/range-change metrics promising |
| 20_CROSS_EMBODIMENT_TEST.md | BOXHEAD+ANT joint model vs ANT-only; inconclusive (all ANT models worse than no-change) |
| templates/EXPERIMENT_LOG_TEMPLATE.md | One-page log to copy per experiment |

Also see ../SETUP_WSL2.md (environment) and ../collect_data.py (data collection).

Status legend used in these docs: VERIFIED = checked by running or reading a source;
PLAN = intended design, not yet built; ASSUMED = believed true, check before relying on it.
