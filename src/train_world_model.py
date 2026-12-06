"""State-based world model for dm_control soccer (Stage A in docs/02).

Causal transformer over per-step tokens [state_t, action_t]; predicts the normalised state delta and a
shaped reward. Supports several embodiments in one model (per-embodiment input/output projections plus an
embodiment token). Trains with a one-step loss and an optional multi-step rollout loss; reports error
vs horizon against a "predict no change" baseline. Resumable (checkpoints).

Example:
  python train_world_model.py --data boxhead:data/boxhead_state --out runs/bh_s0 --seed 0 --steps 5000
  python train_world_model.py --data boxhead:data/boxhead_state,ant:data/ant_state --out runs/both_s0 --seed 0
  python train_world_model.py --data boxhead:data/boxhead_state --out runs/bh_s0 --resume   # continue
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Shaped reward (documented in docs/02, section 4). Indices follow collect_data.STATS_KEYS.
W_GOAL, W_BALL, W_SCORE = 1.0, 0.1, 10.0           # v1: speed-based
W_PROG, W_APPROACH = 4.0, 1.0                      # v2: distance-based (metres per step)
REW_CLIP = 1.0   # >0 clips the SHAPING part of the reward to [-REW_CLIP, REW_CLIP]; goals are added unclipped
REWARD = "v2"    # "v1" speed-based, "v2" distance-based (needs stats columns 6-7); set from --reward
I_VEL_TO_BALL, I_VEL_BALL_TO_GOAL, I_HOME, I_AWAY, I_BALL_GOAL, I_BALL_AGENT = 0, 3, 4, 5, 6, 7


def shaped_reward(stats):
    """stats (T+1, 6 or 8) -> reward (T,) for each transition.
    v1: ball speed toward goal + 0.1 * agent speed toward ball.
    v2: ball-to-goal distance decrease*4 + agent-to-ball distance decrease*1 (per step, metres).
    Both add +/-10 for a goal scored / conceded (not clipped)."""
    score = W_SCORE * ((stats[1:, I_HOME] - stats[:-1, I_HOME]) - (stats[1:, I_AWAY] - stats[:-1, I_AWAY]))
    if REWARD == "v2":
        if stats.shape[1] < 8:
            raise SystemExit("reward v2 needs stats columns 6-7 (re-collect data with the current collect_data.py) or use --reward v1")
        shape = (W_PROG * (stats[:-1, I_BALL_GOAL] - stats[1:, I_BALL_GOAL])
                 + W_APPROACH * (stats[:-1, I_BALL_AGENT] - stats[1:, I_BALL_AGENT]))
    else:
        shape = W_GOAL * stats[1:, I_VEL_BALL_TO_GOAL] + W_BALL * stats[1:, I_VEL_TO_BALL]
    if REW_CLIP > 0:
        shape = np.clip(shape, -REW_CLIP, REW_CLIP)
    return (shape + score).astype(np.float32)


# ----------------------------------------------------------------------------- data
def polar_starts(S):
    """Start indices of the six egocentric 3-vectors in the raw state (layout verified against observations for
    BOXHEAD S=36 and ANT S=55): ball, teammate_0, opponent_0, opponent_1, opponent_goal_mid, team_goal_mid."""
    return [0, S - 15, S - 12, S - 9, S - 6, S - 3]


def to_polar(x):
    """Replace each egocentric (x, y, z) by (range, cos bearing, sin bearing, z). Raw S dims -> S + 6 dims.
    Rotation of the agent then changes only the bearing channels; range is unchanged by pure rotation."""
    x = np.asarray(x, dtype=np.float32)
    S, parts, prev = x.shape[-1], [], 0
    for st in polar_starts(S):
        parts.append(x[..., prev:st])
        px, py, pz = x[..., st], x[..., st + 1], x[..., st + 2]
        r = np.sqrt(px ** 2 + py ** 2)
        safe = np.maximum(r, 1e-6)
        parts.append(np.stack([r, px / safe, py / safe, pz], -1))
        prev = st + 3
    parts.append(x[..., prev:])
    return np.concatenate(parts, -1)


def decimate(s, a, r, k):
    """Action repeat k: for each offset o, take states s[o::k]; the macro action is the mean of the k raw actions
    between consecutive kept states (an approximation: exact when the policy holds an action); the macro reward is
    the sum of the k raw per-step rewards. Returns a list of (s, a, r), one per offset (more training windows)."""
    out = []
    for o in range(k):
        n = (len(s) - 1 - o) // k                      # number of macro transitions
        if n < 2:
            continue
        idx = o + k * np.arange(n + 1)
        am = np.stack([a[o + k * j: o + k * (j + 1)].mean(0) for j in range(n)])
        rm = np.array([r[o + k * j: o + k * (j + 1)].sum() for j in range(n)], np.float32)
        out.append((s[idx], am.astype(np.float32), rm))
    return out


def load_embodiment(path, all_players, repeat=1, polar=False):
    files = sorted(glob.glob(os.path.join(path, "ep_*.npz")))
    if len(files) < 5:
        raise SystemExit(f"{path}: need >= 5 episodes, found {len(files)}")
    S, A, R = [], [], []
    for f in files:
        d = np.load(f)
        a = d["actions"]
        S.append(to_polar(d["states"]) if polar else d["states"])
        A.append(a.reshape(a.shape[0], -1) if all_players else a[:, 0])
        R.append(shaped_reward(d["stats"]))
    n = len(files)  # episodes may differ in length (an episode ends early when a goal is scored)
    nv = max(1, int(0.1 * n))
    idx = dict(train=slice(0, n - 2 * nv), val=slice(n - 2 * nv, n - nv), test=slice(n - nv, n))
    out = {}
    for k, sl in idx.items():
        if repeat > 1:  # split by episode FIRST, then decimate (no leakage between offsets of one episode)
            parts = [p for e in range(n)[sl] for p in decimate(S[e], A[e], R[e], repeat)]
            out[k] = dict(s=[p[0] for p in parts], a=[p[1] for p in parts], r=[p[2] for p in parts])
        else:
            out[k] = dict(s=S[sl], a=A[sl], r=R[sl])
    return out


class Norm:
    def __init__(self, train):
        flat = np.concatenate(train["s"])
        self.s_mean, self.s_std = flat.mean(0), np.maximum(flat.std(0), 1e-3)
        d = np.concatenate([x[1:] - x[:-1] for x in train["s"]])
        self.d_mean, self.d_std = d.mean(0), np.maximum(d.std(0), 1e-4)
        rr = np.concatenate(train["r"])
        self.r_mean, self.r_std = float(rr.mean()), float(max(rr.std(), 1e-3))

    def tensors(self, dev):
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)
        self.t = dict(s_mean=t(self.s_mean), s_std=t(self.s_std), d_mean=t(self.d_mean), d_std=t(self.d_std))
        self.t["d_scale"] = self.t["d_std"] / self.t["s_std"]      # normalised-delta -> normalised-state step
        self.t["d_shift"] = self.t["d_mean"] / self.t["s_std"]
        return self


# ----------------------------------------------------------------------------- model
class WorldModel(nn.Module):
    def __init__(self, dims, d=128, layers=4, heads=4, K=16):
        super().__init__()
        self.names, self.K = list(dims), K
        self.s_in = nn.ModuleDict({n: nn.Linear(dims[n][0], d) for n in dims})
        self.a_in = nn.ModuleDict({n: nn.Linear(dims[n][1], d) for n in dims})
        self.delta_out = nn.ModuleDict({n: nn.Linear(d, dims[n][0]) for n in dims})
        self.rew_out = nn.ModuleDict({n: nn.Linear(d, 1) for n in dims})
        self.emb = nn.Embedding(len(dims), d)
        self.pos = nn.Embedding(K, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.ln = nn.LayerNorm(d)

    def forward(self, name, s, a):
        L = s.shape[1]
        eid = torch.tensor(self.names.index(name), device=s.device)
        x = self.s_in[name](s) + self.a_in[name](a) + self.emb(eid) + self.pos(torch.arange(L, device=s.device))
        mask = nn.Transformer.generate_square_subsequent_mask(L, device=s.device)
        h = self.ln(self.enc(x, mask=mask, is_causal=True))
        return self.delta_out[name](h), self.rew_out[name](h).squeeze(-1)


def rollout(model, name, nrm, s_ctx, a_all, H, return_rew=False):
    """s_ctx (B,c,S) normalised states; a_all (B,c+H-1,A) actions (token i pairs state i with action i).
    Returns predicted states (B,H,S); with return_rew also the predicted normalised reward (B,H) of each
    transition taken (reward j belongs to action c-1+j)."""
    states, preds, rews = s_ctx, [], []
    for _ in range(H):
        L = states.shape[1]
        st = max(0, L - model.K)
        d, r = model(name, states[:, st:], a_all[:, st:L])
        nxt = states[:, -1] + d[:, -1] * nrm.t["d_scale"] + nrm.t["d_shift"]
        preds.append(nxt); rews.append(r[:, -1])
        states = torch.cat([states, nxt[:, None]], 1)
    out = torch.stack(preds, 1)
    return (out, torch.stack(rews, 1)) if return_rew else out


# ----------------------------------------------------------------------------- batches / eval
def to_t(x, dev):
    return torch.tensor(x, dtype=torch.float32, device=dev)


def sample_windows(split, nrm, L, B, rng, dev):
    """L transitions per window (L+1 states). Episodes shorter than L+1 states are skipped."""
    ok = [i for i, x in enumerate(split["s"]) if x.shape[0] >= L + 1]
    S, A, R = [], [], []
    for _ in range(B):
        e = ok[int(rng.integers(len(ok)))]
        t0 = int(rng.integers(0, split["s"][e].shape[0] - L))
        S.append(split["s"][e][t0:t0 + L + 1]); A.append(split["a"][e][t0:t0 + L]); R.append(split["r"][e][t0:t0 + L])
    ns = (to_t(np.stack(S), dev) - nrm.t["s_mean"]) / nrm.t["s_std"]
    return ns, to_t(np.stack(A), dev), (to_t(np.stack(R), dev) - nrm.r_mean) / nrm.r_std


@torch.no_grad()
def evaluate(model, name, split, nrm, dev, ctx, horizons, stride=25):
    # stride is in model steps; with --repeat > 1 main() passes a smaller stride
    """Windows start every `stride` steps; only episodes long enough for ctx+max(horizons) are used."""
    Hm = max(horizons)
    S, A, R = [], [], []
    for e, x in enumerate(split["s"]):
        for t in range(0, x.shape[0] - (ctx + Hm), stride):
            S.append(x[t:t + ctx + Hm]); A.append(split["a"][e][t:t + ctx + Hm - 1]); R.append(split["r"][e][t:t + ctx])
    if not S:
        return {}
    s = (to_t(np.stack(S), dev) - nrm.t["s_mean"]) / nrm.t["s_std"]
    a = to_t(np.stack(A), dev)
    rt = (to_t(np.stack(R), dev) - nrm.r_mean) / nrm.r_std
    model.eval()
    pred = rollout(model, name, nrm, s[:, :ctx], a, Hm)          # (B,Hm,S)
    truth = s[:, ctx:]
    base = s[:, ctx - 1:ctx].expand(-1, Hm, -1)                   # predict no change
    out = {"n_windows": len(S)}
    for h in horizons:
        out[f"model_h{h}"] = F.mse_loss(pred[:, h - 1], truth[:, h - 1]).item()
        out[f"nochange_h{h}"] = F.mse_loss(base[:, h - 1], truth[:, h - 1]).item()
    d, r = model(name, s[:, :ctx], a[:, :ctx])                    # one-step reward error (teacher forced)
    out["reward_mse_norm"] = F.mse_loss(r, rt).item()
    model.train()
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="name:dir[,name:dir]  e.g. boxhead:data/bh,ant:data/ant")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--K", type=int, default=16, help="max context length (tokens)")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--rollout_h", type=int, default=5, help="0 disables the rollout loss")
    ap.add_argument("--rollout_w", type=float, default=1.0)
    ap.add_argument("--rew_w", type=float, default=0.1)
    ap.add_argument("--rew_clip", type=float, default=1.0, help="clip the shaping part of the reward (0 = off); unclipped v1 reward has heavy spikes")
    ap.add_argument("--reward", choices=["v1", "v2"], default="v2", help="v1 speed-based, v2 distance-based")
    ap.add_argument("--repeat", type=int, default=1, help="action repeat k: model one step = k simulator steps (macro action = mean of the k raw actions)")
    ap.add_argument("--polar", action="store_true", help="model ego positions as (range, cos, sin bearing, z) instead of (x, y, z)")
    ap.add_argument("--all_players", action="store_true", help="condition on all 4 players' actions")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--eval_test", action="store_true", help="also report the held-out test split at the end")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    global REW_CLIP, REWARD
    REW_CLIP, REWARD = args.rew_clip, args.reward
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=1)

    data, norms, dims = {}, {}, {}
    for item in args.data.split(","):
        name, path = item.split(":", 1)
        data[name] = load_embodiment(path, args.all_players, args.repeat, args.polar)
        norms[name] = Norm(data[name]["train"]).tensors(dev)
        dims[name] = (data[name]["train"]["s"][0].shape[-1], data[name]["train"]["a"][0].shape[-1])
    names = list(data)
    for n in names:  # saved so eval_in_sim.py can reuse the exact normalisation
        nr = norms[n]
        np.savez(os.path.join(args.out, f"norm_{n}.npz"), s_mean=nr.s_mean, s_std=nr.s_std, d_mean=nr.d_mean,
                 d_std=nr.d_std, r_mean=nr.r_mean, r_std=nr.r_std)
    json.dump({n: list(dims[n]) for n in names}, open(os.path.join(args.out, "dims.json"), "w"))
    print("embodiments (state_dim, action_dim):", dims, "device:", dev)

    model = WorldModel(dims, args.d, args.layers, args.heads, args.K).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(args.seed)
    step0, ck = 0, os.path.join(args.out, "ckpt.pt")
    if args.resume and os.path.exists(ck):
        c = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); step0 = c["step"]
        rng.bit_generator.state = c["rng"]; torch.set_rng_state(c["torch_rng"].cpu())
        print(f"resumed from step {step0}")

    ctx, horizons = max(4, args.K // 2), [1, 5, 10, 20]
    eval_stride = 25 if args.repeat == 1 else 5
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t_start = time.time()
    for step in range(step0 + 1, args.steps + 1):
        name = names[int(rng.integers(len(names)))]
        nrm = norms[name]
        L = args.K
        s, a, r = sample_windows(data[name]["train"], nrm, L, args.batch, rng, dev)
        d, rp = model(name, s[:, :-1], a)
        tgt = ((s[:, 1:] - s[:, :-1]) * nrm.t["s_std"] - nrm.t["d_shift"] * nrm.t["s_std"]) / nrm.t["d_std"]
        loss_1 = F.mse_loss(d, tgt)
        loss_r = F.mse_loss(rp, r)
        loss = loss_1 + args.rew_w * loss_r
        loss_ro = torch.zeros(())
        if args.rollout_h > 0:
            c = max(2, args.K // 2)
            s2, a2, _ = sample_windows(data[name]["train"], nrm, c + args.rollout_h, args.batch, rng, dev)
            pred = rollout(model, name, nrm, s2[:, :c], a2, args.rollout_h)
            loss_ro = F.mse_loss(pred, s2[:, c:c + args.rollout_h])
            loss = loss + args.rollout_w * loss_ro
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0:
            rec = dict(step=step, emb=name, loss=loss.item(), one_step=loss_1.item(), rew=loss_r.item(),
                       rollout=float(loss_ro), time=time.time() - t_start)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec)
        if step % args.eval_every == 0 or step == args.steps:
            for n in names:
                m = evaluate(model, n, data[n]["val"], norms[n], dev, ctx, horizons, stride=eval_stride)
                print(f"[val {n}] " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))
                log.write(json.dumps(dict(step=step, split="val", emb=n, **m)) + "\n"); log.flush()
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step,
                            rng=rng.bit_generator.state, torch_rng=torch.get_rng_state()), ck)

    final = {}
    for n in names:
        final[n] = {"val": evaluate(model, n, data[n]["val"], norms[n], dev, ctx, horizons, stride=eval_stride)}
        if args.eval_test:
            final[n]["test"] = evaluate(model, n, data[n]["test"], norms[n], dev, ctx, horizons, stride=eval_stride)
    json.dump(final, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    print("final metrics written to", os.path.join(args.out, "metrics.json"))


if __name__ == "__main__":
    main()
