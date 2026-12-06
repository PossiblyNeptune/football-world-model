# References

Checked during planning (found via web search/fetch in this session):
- dm_control (DeepMind control suite and locomotion/soccer) - PyPI: https://pypi.org/project/dm-control/ (latest seen 1.0.50, Apache-2.0). Soccer walkers BOXHEAD/ANT/HUMANOID and action dims 3/8 checked by running it.
- DIAMOND: Diffusion for World Modeling (Alonso et al., 2024) - https://arxiv.org/abs/2405.12399 ; code: https://github.com/eloialonso/diamond
- Dreamer 4: Training Agents Inside of Scalable World Models (Hafner, Yan, Lillicrap, 2025) - https://arxiv.org/abs/2509.24527
- TWISTER: Learning Transformer-based World Models with Contrastive Predictive Coding (2025) - https://arxiv.org/abs/2503.04416
- WorldPlanner: MCTS and MPC with action-conditioned visual world models (2025) - https://arxiv.org/abs/2511.03077
- DreamerV2: Mastering Atari with Discrete World Models (Hafner et al., 2020) - https://arxiv.org/abs/2010.02193
- Google Research Football (optional second environment; repository archived Aug 19, 2026, last PyPI release 2.10.2 from Jan 2022) - https://github.com/google-research/football

Not re-checked in this session (verify before citing):
- Liu et al., "Emergent Coordination Through Competition" (ICLR 2019), the paper behind the dm_control soccer environment.
- MuJoCo physics engine documentation.

Reading order suggestion: DIAMOND (design choices for action-conditioned world models) -> Dreamer 4 (training in imagination at scale) -> WorldPlanner (planning with a learned model) -> TWISTER (long-horizon prediction).
