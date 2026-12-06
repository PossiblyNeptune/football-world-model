"""Behaviour-cloning baseline: MLP policy state -> player-0 action (no world model).

--kinds selects which episodes to imitate, by the policy kind stored in each episode's meta:
  aim            clone the 'aim' scripted bot only (the strong "expert" baseline, BOXHEAD)
  all            clone every episode (same data the world model sees; imitates a mixture, so it is a weak baseline)
  aim,sticky     any comma list of kinds

Example:
  python src/train_bc.py --data data/boxhead_state --kinds aim --out runs/bc_aim_s0 --seed 0
Outputs: bc.pt (weights + normalisation + dims), metrics.json (validation action MSE), config.json
"""
import argparse
import glob
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path, kinds):
    files = sorted(glob.glob(os.path.join(path, "ep_*.npz")))
    eps = []
    for f in files:
        d = np.load(f)
        kind = str(d["meta"][1])
        if kinds == "all" or kind in kinds.split(","):
            eps.append((d["states"][:-1].astype(np.float32), d["actions"][:, 0].astype(np.float32)))
    return files, eps


class MLP(nn.Module):
    def __init__(self, s_dim, a_dim, hidden=256, layers=3):
        super().__init__()
        dims = [s_dim] + [hidden] * layers
        self.body = nn.Sequential(*[m for i in range(layers) for m in (nn.Linear(dims[i], dims[i + 1]), nn.ReLU())])
        self.out = nn.Linear(hidden, a_dim)

    def forward(self, x):
        return torch.tanh(self.out(self.body(x)))  # actions are bounded to [-1, 1] in both walkers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--kinds", default="aim")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=1)

    files, eps = load(args.data, args.kinds)
    if len(eps) < 5:
        raise SystemExit(f"only {len(eps)} episodes match kinds='{args.kinds}' in {args.data}")
    nv = max(1, int(0.1 * len(eps)))
    train, val = eps[: len(eps) - nv], eps[len(eps) - nv:]   # split by episode (same convention as the world model)
    S = np.concatenate([e[0] for e in train]); A = np.concatenate([e[1] for e in train])
    mean, std = S.mean(0), np.maximum(S.std(0), 1e-3)
    tt = lambda x: torch.tensor(x, dtype=torch.float32)
    Xtr, Ytr = tt((S - mean) / std), tt(A)
    Xva = tt((np.concatenate([e[0] for e in val]) - mean) / std); Yva = tt(np.concatenate([e[1] for e in val]))
    model = MLP(S.shape[1], A.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    print(f"episodes train/val: {len(train)}/{len(val)}  samples train: {len(Xtr)}  state/action dim: {S.shape[1]}/{A.shape[1]}")
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            loss = F.mse_loss(model(Xtr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 10 == 0:
            with torch.no_grad():
                v = F.mse_loss(model(Xva), Yva).item()
            print(f"epoch {ep + 1} train_loss {loss.item():.4f} val_mse {v:.4f}")
    with torch.no_grad():
        v = F.mse_loss(model(Xva), Yva).item()
        base = F.mse_loss(Ytr.mean(0, keepdim=True).expand_as(Yva), Yva).item()  # predict-the-mean baseline
    torch.save(dict(model=model.state_dict(), mean=mean, std=std, s_dim=S.shape[1], a_dim=A.shape[1]),
               os.path.join(args.out, "bc.pt"))
    json.dump(dict(val_action_mse=v, mean_predictor_mse=base, n_train_episodes=len(train), n_val_episodes=len(val)),
              open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    print("val action MSE", round(v, 4), "vs predict-the-mean", round(base, 4))


if __name__ == "__main__":
    main()
