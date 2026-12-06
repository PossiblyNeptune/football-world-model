"""Does the world model respond to actions the way the real simulator does?

For several start seeds and two regimes (agent at standstill / already moving forward) it applies a constant
action (forward, back, steer left, steer right) for H model steps in the REAL simulator and in the MODEL, and
compares the change in agent-to-ball distance (metres; positive = got closer). Other players stay still.
Uses the run's own action repeat (one model step = repeat simulator steps).

  python diagnose_model.py --run runs/bh_s0 --walker boxhead --starts 8 --H 10

Read: 'real' vs 'model' columns should agree in sign and size. Large model drift under every action, or no
difference between actions, means the planner cannot work with this model.
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, "src"))

from dm_control.locomotion import soccer  # noqa: E402

import collect_data as cd  # noqa: E402
import eval_in_sim as ev  # noqa: E402
import train_world_model as twm  # noqa: E402

ACTIONS = {"forward": [1, 0, 0], "back": [-1, 0, 0], "steer+": [0, 1, 0], "steer-": [0, -1, 0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--walker", default="boxhead", choices=["boxhead"])
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--H", type=int, default=10)
    ap.add_argument("--warm", type=int, default=7, help="model steps of warm-up before the test action")
    ap.add_argument("--seed_base", type=int, default=950000)
    args = ap.parse_args()

    model, nrm, cfg, (S, A) = ev.load_run(args.run, args.walker, "cpu")
    k = int(cfg.get("repeat", 1))
    polar = bool(cfg.get("polar", False))
    print(f"run {args.run}: action repeat {k}; H={args.H} model steps = {args.H * k} sim steps = {args.H * k / 40:.1f} s")

    class M:
        K = model.K
        def __call__(self, n, x, a): return model(args.walker, x, a)

    def dist(x):  # agent-ball distance from a raw state vector
        return float(np.linalg.norm(x[0:2]))

    res = {}
    for regime, warm_act in [("standstill", [0, 0, 0]), ("moving", [1, 0, 0])]:
        for name, act in ACTIONS.items():
            real, mod = [], []
            for i in range(args.starts):
                env = soccer.load(team_size=2, time_limit=20.0, walker_type=soccer.WalkerType.BOXHEAD,
                                  random_state=args.seed_base + i)
                ts = env.reset()
                states, acts = [cd.flat_state(ts.observation[0])], []

                def macro(a):
                    nonlocal ts
                    for _ in range(k):
                        ts = env.step([np.array(a, np.float32)] * 1 + [np.zeros(3, np.float32)] * 3)
                    states.append(cd.flat_state(ts.observation[0]))
                    acts.append(np.array(a, np.float32))

                for _ in range(args.warm):
                    macro(warm_act)
                n_ctx = len(states)
                ctx = np.stack(states[-min(8, n_ctx):])
                if polar:
                    ctx = twm.to_polar(ctx)
                past = np.stack(acts[-(len(ctx) - 1):]) if len(ctx) > 1 else np.zeros((0, A), np.float32)
                d0 = dist(states[-1])
                for _ in range(args.H):
                    macro(act)
                real.append(d0 - dist(states[-1]))
                s_t = ((torch.tensor(ctx, dtype=torch.float32) - nrm.t["s_mean"]) / nrm.t["s_std"])[None]
                a_all = torch.tensor(np.concatenate([past, np.tile(np.array(act, np.float32), (args.H, 1))]), dtype=torch.float32)[None]
                with torch.no_grad():
                    p = twm.rollout(M(), "_", nrm, s_t, a_all, args.H)[0, -1]
                pr = (p * nrm.t["s_std"] + nrm.t["s_mean"]).numpy()
                mod.append(d0 - (float(pr[0]) if polar else dist(pr)))   # polar feature 0 is the ball range
                env.close()
            res[(regime, name)] = (float(np.mean(real)), float(np.mean(mod)), float(np.mean(np.abs(np.array(mod) - np.array(real)))))
    print(f"\nchange in agent-ball distance (m) over {args.H} model steps; mean over {args.starts} starts")
    print(f"{'regime':11s}{'action':9s}{'real':>9s}{'model':>9s}{'|err|':>8s}")
    for (regime, name), (r, m, e) in res.items():
        print(f"{regime:11s}{name:9s}{r:+9.3f}{m:+9.3f}{e:8.3f}")
    json.dump({f"{a}/{b}": dict(real=v[0], model=v[1], abs_err=v[2]) for (a, b), v in res.items()},
              open(os.path.join(args.run, "diagnose.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
