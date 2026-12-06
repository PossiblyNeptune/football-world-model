# Reproducibility guide

## 1. Suggested repository layout
football_world_model/
  README.md
  SETUP_WSL2.md
  collect_data.py            (exists)
  requirements.txt           (pin versions after your environment works: pip freeze)
  configs/                   (one YAML per experiment; seed inside)
  src/
    data.py                  (loading, normalisation, splits)
    models.py                (encoders, dynamics transformer, heads)
    train_world_model.py     (EXISTS, tested; includes seeds, resume, per-embodiment heads)
    evaluate_world_model.py  (error vs horizon)
    planner.py               (CEM/MPC)
    train_policy.py          (BC, imagination)
    eval_in_sim.py           (real simulator evaluation on held-out seeds)
  run_pipeline.sh            (EXISTS: whole multi-seed experiment; resumable)
  aggregate_results.py       (EXISTS: tables + figures with seed-level statistics)
  scripts/                   (optional: one shell script per ablation, modelled on run_pipeline.sh)
  docs/
  results/                   (CSV/JSON outputs, plots)
  checkpoints/               (ignored by git)
  data/                      (ignored by git)

## 2. Seeds
Set Python, NumPy and PyTorch seeds from the config. For environments, pass the seed to soccer.load(random_state=...). Record the seed in every output file. Note that GPU nondeterminism can still give small differences; state this in the write-up.

## 3. Configs
Everything that changes a result is in a config: data path and mix, model sizes, context length, learning rate, loss weights, horizons, reward weights, seed. Never edit code to change an experiment.

## 4. Version control
Commit before each experiment batch. Log the git commit hash with each run. Tag the commit used for each reported table (for example t1-v1). Keep large files out of git.

## 5. Logging
Log training/validation loss, per-horizon error, learning rate, wall-clock time, GPU memory, and config. Use Weights & Biases or a CSV fallback. Save the final metrics as results/<experiment>/metrics.json.

## 6. Checkpointing (needed for Kaggle/Colab)
Save model, optimiser, scheduler, RNG state and step every N steps. The training script must resume from the latest checkpoint with one flag. Test resuming before the first long run.

## 7. Environment
Record Python version, package versions (pip freeze), MuJoCo and dm_control versions, OS (WSL2 Ubuntu) and GPU. Put them in requirements.txt and the README.

## 8. One command per result
Each table row has a script such as scripts/run_A1.sh that trains all variants over all seeds and writes the table. If a number cannot be regenerated, do not report it.

## 9. Experiment log
Copy templates/EXPERIMENT_LOG_TEMPLATE.md for each experiment and fill it in, including failures and surprises.
