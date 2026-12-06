# Setup: dm_control soccer on Windows (WSL2)

## 1. Install WSL2 (once)
In PowerShell as Administrator:
    wsl --install -d Ubuntu
Restart, create a Linux username/password, then open "Ubuntu" from the Start menu.

Optional: cap WSL memory so Windows stays usable. Create C:\Users\<you>\.wslconfig:
    [wsl2]
    memory=10GB
    processors=6
Then run `wsl --shutdown` in PowerShell and reopen Ubuntu.

## 2. Python environment (inside Ubuntu)
    sudo apt update && sudo apt install -y python3-venv python3-pip libegl1 libgl1 libosmesa6 git
    mkdir -p ~/football_world_model && cd ~/football_world_model
    python3 -m venv .venv && source .venv/bin/activate
    pip install --upgrade pip

Keep the project in the Linux filesystem (~/...), not /mnt/c/..., it is much faster.
Copy collect_data.py there, e.g. from Windows:
    cp "/mnt/c/Users/Anirudh Chaitanya/Documents/acad/football_world_model/collect_data.py" .

## 3. Install dm_control
    pip install dm_control

KNOWN ISSUE (hit while testing): on newer Python (3.13) `pip install dm_control` failed because the
dependency `labmaze` has no prebuilt wheel and fails to build. Fixes, in order:
  a) Use Python 3.10 or 3.11 (e.g. `sudo apt install python3.11-venv` or use conda), then retry.
  b) Workaround that worked in testing - skip labmaze (soccer does not need it):
         pip install --no-deps dm_control
         pip install mujoco dm-env dm-tree absl-py lxml pyopengl pyparsing scipy tqdm requests h5py etils glfw numpy protobuf

## 4. Sanity check (choose a renderer first)
    export MUJOCO_GL=egl        # GPU/EGL; if it errors, use: export MUJOCO_GL=osmesa
    python - <<'EOF'
    from dm_control.locomotion import soccer
    env = soccer.load(team_size=2, time_limit=5.0, walker_type=soccer.WalkerType.BOXHEAD)
    print([s.shape for s in env.action_spec()])      # expect four (3,) actions
    ts = env.reset()
    print(env.physics.render(64, 64, camera_id="top_down").shape)   # expect (64, 64, 3)
    EOF

## 5. Collect a first small dataset
    # state-only (fast; use this first)
    python collect_data.py --walker boxhead --episodes 20 --policy mix --out data/boxhead_state
    # with 64x64 top-down frames (slower)
    python collect_data.py --walker boxhead --episodes 5 --policy mix --render --size 64 --out data/boxhead_pix
    # second embodiment
    python collect_data.py --walker ant --episodes 20 --policy sticky --out data/ant_state

## What was verified (cloud test, not your laptop)
- Walkers: BOXHEAD (action dim 3), ANT (action dim 8). With team_size=2 there are 4 players, one action each.
- HUMANOID failed to load in testing (and first needs a ~466 MB mocap download). Skip it.
- 64x64 rendering works via camera "top_down". Other cameras exist (per-player "egocentric", "tracking", ball cameras).
- Game runs at about 40 control steps per game-second; a 10 s episode is about 400 steps.
- Rendering was very slow in the test sandbox (about 1 step/s, software rendering). Your laptop with EGL may be much
  faster, but time it. If pixels are too slow, train the first world model on the state vectors the script saves.
- The "chase" policy assumes action[0]=forward and action[1]=turn for BOXHEAD. This is a guess; check that ball
  distance falls over an episode before relying on it. Rewards were 0 in all test episodes (goals are rare under
  random play), so plan a reward signal such as ball-to-goal progress.

## 6. Train the state-based world model (src/train_world_model.py)
    pip install torch            # CPU or CUDA build; on WSL2 with an NVIDIA GPU use the CUDA build from pytorch.org
    python src/train_world_model.py --data boxhead:data/boxhead_state --out runs/bh_s0 --seed 0 --steps 5000
    python src/train_world_model.py --data boxhead:data/boxhead_state,ant:data/ant_state --out runs/both_s0 --seed 0
    python src/train_world_model.py --data boxhead:data/boxhead_state --out runs/bh_s0 --resume   # continue after a timeout
Outputs per run: config.json, log.jsonl, ckpt.pt, metrics.json (error vs horizon for the model and a no-change baseline).

## Measured in testing (cloud CPU, not your laptop)
- State-only collection: 30 episodes (10 s each) in about 53 s (BOXHEAD) and 72 s (ANT), so 1,000 episodes is roughly 30-40 min.
- Episodes can end early when a goal is scored; the chase policy produced an own-goal in 1 of 30 episodes.

## 7. Evaluate in the real simulator (eval_in_sim.py)
    # scripted controllers (player 0 = agent; players 1-3 play sticky)
    python eval_in_sim.py --walker boxhead --controllers random,sticky,chase,aim --episodes 20 --out results/scripted.json
    # MPC (CEM planning) with a trained world model
    python eval_in_sim.py --walker boxhead --controllers mpc --run runs/bh_s0 --episodes 20 --out results/mpc_bh_s0.json
Evaluation seeds start at 900000, disjoint from collection seeds. Use the same --episodes for every controller.
Measured in testing (cloud CPU): scripted controllers about 1.7 s per episode; MPC (H=10, 64 samples, 3 CEM iterations,
replan every 2 steps, tiny model) about 17 s per episode.

## 8. Behaviour-cloning baseline and full comparison
    python src/train_bc.py --data data/boxhead_state --kinds aim --out runs/bc_aim_s0 --seed 0     # B1a
    python src/train_bc.py --data data/boxhead_state --kinds all --out runs/bc_all_s0 --seed 0     # B1b
    python eval_in_sim.py --walker boxhead --controllers random,sticky,chase,aim,bc,mpc,mpc_head \
        --bc runs/bc_aim_s0/bc.pt --run runs/bh_s0 --episodes 30 --out results/compare_s0.json
Note: re-collect data with the current collect_data.py (stats now has 8 columns). Old 6-column data needs --reward v1.

## 9. Action repeat (needed for planning to work) and diagnostics
    python src/train_world_model.py --data boxhead:data/boxhead_state --out runs/bh_r8_s0 --seed 0 --steps 4000 --repeat 8
    python diagnose_model.py --run runs/bh_r8_s0 --starts 8 --H 10      # real vs model response to actions
    python eval_in_sim.py --walker boxhead --controllers mpc,mpc_head --run runs/bh_r8_s0 --episodes 30 --out results/mpc_r8_s0.json
mpc scores with reward v2 computed from predicted states; mpc_head scores with the learned reward head. In testing mpc_head worked and mpc did not.
Measured in testing (cloud CPU, tiny model d=64, 2 layers): 4000 training steps took about 2.5 min; data collection of 160 episodes about 5 min.

## 10. One-command pipeline (run_pipeline.sh) and results tables
    pip install torch matplotlib             # if not installed yet
    QUICK=1 bash run_pipeline.sh             # tiny settings; checks that every step runs on your machine (minutes)
    bash run_pipeline.sh                     # defaults: 200 episodes, seeds 0 1 2, 6000 steps, 30 evaluation episodes
    EPISODES=300 SEEDS="0 1 2 3 4" STEPS=10000 bash run_pipeline.sh    # larger
Every step is resumable (finished outputs are skipped; delete a run folder to redo it). If rendering errors appear: MUJOCO_GL=osmesa bash run_pipeline.sh.
Outputs in results/: SUMMARY.md (tables), controllers.csv, wm_error_vs_horizon.png, controllers.png, plus per-seed JSON.
Statistics: scripted controllers = mean (standard error over episodes); learned controllers = mean of per-seed means (std across seeds).
Delete the QUICK outputs (data/, runs/, results/) before the real run, because QUICK leaves 18 episodes and the real run would then re-collect.
Tested end to end at QUICK scale in the cloud sandbox (about 7 minutes); not yet run at full scale or on your laptop.

## 11. Polar features (best model so far)
    POLAR=1 RUNS_DIR=runs_polar RESULTS_DIR=results_polar bash run_pipeline.sh
Models ego positions as (range, cos, sin bearing, z). Use separate RUNS_DIR/RESULTS_DIR so the raw-coordinate runs are not mixed in. In cloud testing (2 cores, d64, 2 layers, 4000 steps) the 3-seed run reusing existing data took about 32 minutes.
