# Glossary (plain language)

Format: term - meaning. "Here:" says how it appears in this project.

## Setting
- Embodied AI - AI that controls a body in a world. Here: simulated football players.
- Simulator / environment - software that returns what happens after each action. Here: dm_control soccer (MuJoCo physics).
- MuJoCo - the physics engine under dm_control.
- Observation, action, reward - what the agent sees / does / the score signal. Here: state vector or frame / movement numbers / shaped reward.
- Episode - one game from reset to the end. Step - one control tick (about 40 per game-second).
- Embodiment - the specific body and its action space. Here: BOXHEAD (3 numbers) and ANT (8 numbers).

## Models
- World model - a network that predicts the next state of the world given an action (a learned simulator).
- World Action Model - a world model trained jointly on video/state and action sequences, used to pick actions.
- VLA (Vision-Language-Action) model - image + text instruction in, action out. Here: optional extension only.
- Policy - rule/network that picks an action from an observation.
- Latent - compressed numeric summary of an image or state. Encoder: image to latent. Decoder: latent to image.
- Dynamics model - the part of the world model predicting how the latent/state changes.
- Transformer - network architecture that attends over a sequence of tokens. Here: used for the dynamics model.
- Autoencoder / VAE - network that compresses and reconstructs images; VAE adds a probabilistic latent.
- Diffusion model - generates outputs by gradually denoising random noise. Here: optional DIAMOND-style comparison.
- Backbone - large pretrained part you build on.
- Action head - small network on top that outputs the action.

## Training
- Imitation learning / behaviour cloning (BC) - copy recorded actions. Here: baseline B1.
- Predictive objective / loss - train by predicting what comes next and penalising the error (MSE here).
- Teacher forcing - feed the true previous state at each step during training. Rollout loss - feed the model's own predictions back for several steps, which reduces compounding error.
- Normalisation - rescale each input dimension (mean 0, std 1) using training-set statistics.
- Fine-tuning, LoRA, PEFT - adapt a pretrained model; LoRA trains small adapters only. Here: optional extension.
- Mixed precision - 16-bit arithmetic to save memory/time.
- Gradient accumulation - sum gradients over several small batches to mimic a large batch.
- Checkpoint - saved model/optimiser/RNG state so a run can resume.

## Using the model
- Imagination - rollouts produced by the world model instead of the real simulator.
- Planning, MPC, CEM - try many candidate action sequences in the model, execute the first part of the best, re-plan. CEM (Cross-Entropy Method) iteratively refits a sampling distribution to the best sequences.
- Actor-critic - training scheme with a policy (actor) and a value estimator (critic).
- Rollout, horizon - one simulated trajectory; number of steps ahead.
- Compounding error - small prediction errors accumulate along a rollout so the imagined game drifts from reality.
- Imagination-to-real gap - difference between performance in the model and in the real simulator.
- Shaped reward - a dense reward built from progress signals (for example ball velocity toward the goal) because goals are rare.

## Data and evaluation
- Data composition / mix - proportions of random, sticky, and chase episodes.
- Split - train/validation/test partition, done by episode seed.
- Held-out seeds - seeds never used in training, used for the final real-simulator evaluation.
- Baseline - a simpler method to compare against. Ablation - change one component to measure its effect.
- Seed - number fixing randomness; several seeds show whether a result is real.
- Mean +/- std - average and spread across seeds.
- PSNR - image quality metric (used only for pixel models).
- Reproducibility - someone else can rerun and get the same numbers.
