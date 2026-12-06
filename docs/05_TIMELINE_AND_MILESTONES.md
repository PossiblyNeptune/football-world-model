# Timeline (about 6 weeks, adjust to your weekly hours)

Tick boxes as you go.

## Week 1: environment and data
- [ ] WSL2 installed; dm_control soccer runs; sanity check passes (SETUP_WSL2.md)
- [ ] Timed state-only and rendered collection on your laptop; recorded steps/s
- [ ] Inspect stats_* observation values; decide the shaped reward; add to the saved data
- [ ] Verify the chase policy; fix action meaning if wrong
- [ ] Pilot dataset (20 episodes per walker) passes quality checks (doc 03, section 7)
Milestone: pilot dataset + notebook plotting a few episodes.

## Week 2: state-based world model
- [ ] Main state dataset (about 1,000 episodes per walker, or fewer if slow)
- [ ] Baselines B0, B2, B3 implemented
- [ ] Transformer dynamics model trained; error vs horizon plotted
Milestone: T1 draft with baselines.

## Week 3: rollout loss and data-mix ablations
- [ ] A1 rollout-loss ablation (3 seeds)
- [ ] A3 data-mix ablation (3 seeds)
- [ ] Behaviour-cloning baseline B1
Milestone: T1 + T3 drafts.

## Week 4: control
- [ ] MPC/CEM planner using the model
- [ ] Optional imagination-trained policy
- [ ] A5, A6 evaluated in the real simulator on held-out seeds
Milestone: T2 draft and the imagined-vs-real gap plot.

## Week 5: second embodiment and pixels
- [ ] ANT data; unified model with embodiment token
- [ ] A8 embodiment ablation
- [ ] 64x64 pixel autoencoder + latent dynamics (A2) if time allows
Milestone: T4 draft; first imagined-vs-real video.

## Week 6: write-up
- [ ] Re-run any figure that is not reproducible by one command
- [ ] README results table; 2-page write-up with failures; demo video
- [ ] Tag the final commit

If you fall behind: cut A9, imagination training, and pixels before cutting seeds or the write-up.
