# Risks and fallbacks

| Risk | Likelihood | Evidence / note | Mitigation |
|---|---|---|---|
| dm_control install fails (labmaze build) | Medium | Hit on Python 3.13 in testing (VERIFIED) | Use Python 3.10/3.11, or install with --no-deps and the listed packages (SETUP_WSL2.md) |
| Pixel rendering too slow | High on some setups | About 1 step/s in the cloud sandbox with software GL (VERIFIED there, not on your laptop) | Time on your laptop with MUJOCO_GL=egl; else do state-based Stage A first; render fewer or shorter episodes; render on Kaggle/Colab |
| Rewards almost always 0 | Certain for random play | VERIFIED in test episodes | Use shaped reward from stats_* keys; check they vary |
| Chase policy assumes wrong action meaning | Medium | ASSUMED forward/turn indices | Check ball distance falls; inspect the action spec and observation of one walker; otherwise use sticky only |
| HUMANOID unavailable | Certain | Failed to load in testing | Out of scope |
| 4 GB VRAM too small | Medium for pixels | Hardware screenshot | Small latents, mixed precision, gradient accumulation, cache embeddings, train big runs on Kaggle/Colab |
| Kaggle/Colab session timeouts | High | Typical free-tier behaviour | Checkpoint every N steps; resumable training script |
| Compounding error ruins planning | High | Well known in world-model work | Rollout loss, short planning horizon, report it as a finding |
| World model does not beat BC | Medium | Real possibility | Still report it with diagnosis (error growth, reward quality). Negative results are acceptable if explained |
| Scope creep | High | Common | Finish state-based + one embodiment end to end before adding pixels, ANT, or VLA extension |
| Results not reproducible | Medium | Seeds, library versions | Doc 07 |
| Overclaiming realism | Medium | Not real football | Use the honest framing in doc 01, section 6 |

## Decision points
- End of week 1: if rendering is too slow, commit to state-based first.
- End of week 3: if the model does not beat the no-change baseline at horizon >= 5, fix the model before any control work.
- End of week 4: if planning shows no gain, write up why; do not keep tuning indefinitely.
