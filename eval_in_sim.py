"""Evaluate controllers in the REAL dm_control soccer simulator on held-out seeds.

Player 0 is the agent; players 1..3 play 'sticky' (random actions held for 5-20 steps) in every run, so
all controllers face the same kind of partners/opponents.

Controllers for player 0:
  random | sticky | chase | aim      scripted (collect_data.Policy)
  mpc                                CEM planning with a trained world model; reward computed from predicted states (needs --run, reward v2)
  mpc_head                           same, but scored with the model's learned reward head
  bc                                 behaviour-cloning MLP (needs --bc runs/<dir>/bc.pt)

Metrics per episode: shaped return (same reward as training), goals for/against, mean ball-to-goal speed.
Seeds start at --seed_base (default 900000), disjoint from collect_data's seeds (< 100000 per --seed value).

Examples:
  python eval_in_sim.py --walker boxhead --controllers random,sticky,chase,aim --episodes 20 --out results/scripted.json
  python eval_in_sim.py --walker boxhead --controllers mpc --run runs/bh_s0 --episodes 20 --out results/mpc_bh_s0.json
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from dm_control.locomotion import soccer  # noqa: E402

import collect_data as cd  # noqa: E402
import train_world_model as twm  # noqa: E402
from train_bc import MLP  # noqa: E402
from train_world_model import WorldModel, rollout, shaped_reward  # noqa: E402


class _Nrm:  # minimal stand-in for train_world_model.Norm (tensors only)
    pass


def load_run(run, walker, dev):
    cfg = json.load(open(os.path.join(run, "config.json")))
    if cfg.get("all_players"):
        raise SystemExit("MPC needs a model trained without --all_players (other players' actions are unknown)")
    dims = {k: tuple(v) for k, v in json.load(open(os.path.join(run, "dims.json"))).items()}
    if walker not in dims:
        raise SystemExit(f"run has embodiments {list(dims)}, not '{walker}'")
    model = WorldModel(dims, cfg["d"], cfg["layers"], cfg["heads"], cfg["K"]).to(dev)
    ck = torch.load(os.path.join(run, "ckpt.pt"), map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    z = np.load(os.path.join(run, f"norm_{walker}.npz"))
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)
    n = _Nrm()
    n.s_mean, n.s_std = z["s_mean"], z["s_std"]
    n.r_mean, n.r_std = float(z["r_mean"]), float(z["r_std"])
    n.t = dict(s_mean=t(z["s_mean"]), s_std=t(z["s_std"]), d_mean=t(z["d_mean"]), d_std=t(z["d_std"]))
    n.t["d_scale"] = n.t["d_std"] / n.t["s_std"]
    n.t["d_shift"] = n.t["d_mean"] / n.t["s_std"]
    return model, n, cfg, dims[walker]


class MPC:
    """Random-shooting CEM over action sequences, scored by the model's predicted reward."""

    def __init__(self, model, nrm, spec, dev, H=10, N=64, iters=3, elite=8, ctx=8, replan_every=2, reward_src="state", repeat=1, polar=False, goal_w=0.0, prior=False):
        self.goal_w, self.prior = goal_w, prior
        self.m, self.n, self.dev, self.reward_src, self.repeat, self.polar = model, nrm, dev, reward_src, repeat, polar
        self.H, self.N, self.iters, self.elite, self.ctx, self.every = H, N, iters, elite, ctx, replan_every
        self.lo = torch.tensor(spec.minimum, dtype=torch.float32, device=dev)
        self.hi = torch.tensor(spec.maximum, dtype=torch.float32, device=dev)
        self.reset()

    def reset(self):
        self.S, self.A, self.queue = [], [], []

    @torch.no_grad()
    def act(self, state):
        self.raw = state
        if self.polar:
            state = twm.to_polar(state)
        ns = (torch.tensor(state, dtype=torch.float32, device=self.dev) - self.n.t["s_mean"]) / self.n.t["s_std"]
        self.S.append(ns)
        if not self.queue:
            self.queue = list(self._plan()[: self.every])
        a = self.queue.pop(0)
        self.A.append(a)
        return a.cpu().numpy()

    def _state_score(self, s_now, preds):
        """Reward v2 computed from PREDICTED states (no learned reward head): ball-to-goal and agent-to-ball
        distance decreases, clipped per step. Layout (collect_data.STATE_KEYS): ball_ego_position is state[0:3];
        opponent_goal_mid is state[S-6:S-3]; both are in the agent's egocentric frame."""
        S = preds.shape[-1]
        den = lambda x: x * self.n.t["s_std"] + self.n.t["s_mean"]
        seq = den(torch.cat([s_now[:, None], preds], 1))                     # (B, H+1, S)
        if self.polar:  # features: ball block [r, cos, sin, z] at 0; opponent_goal_mid block at S-8 (team goal last)
            ball = seq[..., 0:1] * seq[..., 1:3]
            goal = seq[..., S - 8:S - 7] * seq[..., S - 7:S - 5]
            d_agent = seq[..., 0].clamp(min=0)
        else:
            ball, goal = seq[..., 0:2], seq[..., S - 6:S - 4]
            d_agent = ball.norm(dim=-1)
        d_goal = (goal - ball).norm(dim=-1)
        r = twm.W_PROG * (d_goal[:, :-1] - d_goal[:, 1:]) + twm.W_APPROACH * (d_agent[:, :-1] - d_agent[:, 1:])
        if twm.REW_CLIP > 0:
            r = r.clamp(-twm.REW_CLIP * self.repeat, twm.REW_CLIP * self.repeat)  # one model step = `repeat` raw steps
        return r.sum(1)

    def _goal_gain(self, s_now, preds):
        """Predicted total decrease of ball-to-goal distance over the horizon (metres, unclipped)."""
        S = preds.shape[-1]
        den = lambda x: x * self.n.t["s_std"] + self.n.t["s_mean"]
        seq = den(torch.cat([s_now[:, None], preds], 1))
        if self.polar:
            ball = seq[..., 0:1] * seq[..., 1:3]; goal = seq[..., S - 8:S - 7] * seq[..., S - 7:S - 5]
        else:
            ball, goal = seq[..., 0:2], seq[..., S - 6:S - 4]
        d = (goal - ball).norm(dim=-1)
        return d[:, 0] - d[:, -1]

    def _aim2_action(self):
        """collect_data 'aim2' rule applied to the real egocentric state (forward is -x); used as the CEM starting mean."""
        S = len(self.raw)
        ball = np.array([-self.raw[0], self.raw[1]]); goal = np.array([-self.raw[S - 6], self.raw[S - 5]])
        gdir = (goal - ball) / (np.linalg.norm(goal - ball) + 1e-6)
        aim_pt = ball - 3.0 * gdir
        target = aim_pt if np.linalg.norm(aim_pt) > 3.0 and np.linalg.norm(ball) > 4.0 else ball
        ang = np.arctan2(target[1], target[0])
        a = np.zeros(self.lo.shape[0], np.float32); a[0] = 1.0 if abs(ang) < 1.2 else 0.0; a[1] = np.clip(2.0 * ang, -1, 1)
        return torch.tensor(a, device=self.dev)

    def _plan(self):
        c = min(len(self.S), self.ctx)
        s_ctx = torch.stack(self.S[-c:])[None].expand(self.N, -1, -1)
        past = (torch.stack(self.A[-(c - 1):])[None].expand(self.N, -1, -1) if c > 1
                else torch.zeros(self.N, 0, self.lo.shape[0], device=self.dev))
        mean = torch.zeros(self.H, self.lo.shape[0], device=self.dev)
        if self.prior:
            mean = self._aim2_action()[None].repeat(self.H, 1)
        std = torch.full_like(mean, 0.5)
        for _ in range(self.iters):
            cand = (mean + std * torch.randn(self.N, self.H, mean.shape[1], device=self.dev)).clamp(self.lo, self.hi)
            preds, r = rollout(self.m, "_", self.n, s_ctx, torch.cat([past, cand], 1), self.H, return_rew=True)
            score = self._state_score(s_ctx[:, -1], preds) if self.reward_src == "state" else r.sum(1)
            if self.goal_w > 0 and self.reward_src != "state":
                score = score + self.goal_w * self._goal_gain(s_ctx[:, -1], preds)
            idx = score.topk(self.elite).indices
            mean, std = cand[idx].mean(0), cand[idx].std(0) + 1e-3
        return mean.clamp(self.lo, self.hi)


class BC:
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.m = MLP(ck["s_dim"], ck["a_dim"]); self.m.load_state_dict(ck["model"]); self.m.eval()
        self.mean, self.std = ck["mean"], ck["std"]

    @torch.no_grad()
    def act(self, state):
        x = torch.tensor((state - self.mean) / self.std, dtype=torch.float32)[None]
        return self.m(x)[0].numpy()


def run_episode(env, ctrl_kind, seed, mpc=None, bc=None, repeat=1):
    specs = env.action_spec()
    rng = np.random.default_rng(seed)
    partners = cd.Policy("sticky", specs, rng)
    is_mpc = ctrl_kind in ("mpc", "mpc_head", "mpc_prior")
    scripted = None if (is_mpc or ctrl_kind == "bc") else cd.Policy(ctrl_kind, specs, rng)
    if mpc:
        mpc.reset()
    ts = env.reset()
    stats = [cd.stats_vec(ts.observation[0])]
    t, held = 0, None
    while not ts.last():
        acts = partners.act(ts)
        if is_mpc:
            if t % repeat == 0:  # decide every `repeat` simulator steps and hold the action in between
                held = mpc.act(cd.flat_state(ts.observation[0]))
            acts[0] = held
        elif ctrl_kind == "bc":
            acts[0] = bc.act(cd.flat_state(ts.observation[0]))
        else:
            acts[0] = scripted.act(ts)[0]
        ts = env.step(acts)
        t += 1
        stats.append(cd.stats_vec(ts.observation[0]))
    st = np.stack(stats)
    return dict(seed=seed, steps=len(st) - 1, shaped_return=float(shaped_reward(st).sum()),
                goals_for=float(st[-1, 4]), goals_against=float(st[-1, 5]),
                mean_ball_to_goal_speed=float(st[1:, 3].mean()),
                ball_progress_m=float(st[0, 6] - st[-1, 6]),       # metres the ball moved toward the opponent goal
                min_agent_ball_dist=float(st[:, 7].min()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walker", choices=["boxhead", "ant"], default="boxhead")
    ap.add_argument("--controllers", default="random,sticky,chase,aim")
    ap.add_argument("--run", help="world-model run dir (needed for mpc)")
    ap.add_argument("--bc", help="path to bc.pt (needed for the bc controller)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--time_limit", type=float, default=10.0)
    ap.add_argument("--seed_base", type=int, default=900000)
    ap.add_argument("--H", type=int, default=10)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--replan_every", type=int, default=None, help="decisions between re-plans (default 2; 1 when the model uses action repeat)")
    ap.add_argument("--rew_clip", type=float, default=1.0, help="reward clip for the reported return; with --run it is taken from the run's config")
    ap.add_argument("--reward", choices=["v1", "v2"], default="v2")
    ap.add_argument("--goal_w", type=float, default=0.0, help="extra weight on predicted ball-to-goal progress added to the learned-reward-head score")
    ap.add_argument("--out", default="results/eval.json")
    args = ap.parse_args()

    twm.REW_CLIP, twm.REWARD = args.rew_clip, args.reward
    if args.run:  # the reported return must use the same reward as the model was trained on
        c = json.load(open(os.path.join(args.run, "config.json")))
        twm.REW_CLIP, twm.REWARD = c.get("rew_clip", 0.0), c.get("reward", "v1")
    print("reward:", twm.REWARD, "clip:", twm.REW_CLIP)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wt = {"boxhead": soccer.WalkerType.BOXHEAD, "ant": soccer.WalkerType.ANT}[args.walker]
    results = {}
    for kind in args.controllers.split(","):
        if kind in ("chase", "aim") and args.walker != "boxhead":
            print(f"skip {kind}: BOXHEAD only"); continue
        mpc, bc, repeat = None, None, 1
        if kind == "bc":
            if not args.bc:
                raise SystemExit("--bc is required for the bc controller")
            bc = BC(args.bc)
        if kind in ("mpc", "mpc_head", "mpc_prior"):
            if not args.run:
                raise SystemExit("--run is required for mpc")
            model, nrm, cfg, (S, A) = load_run(args.run, args.walker, dev)
            class _M:  # planner calls the model with the placeholder name "_"; route it to this embodiment  # route name "_" to the embodiment
                def __init__(s, m): s.m, s.K = m, m.K
                def __call__(s, name, st, a): return s.m(args.walker, st, a)
            spec = soccer.load(team_size=2, time_limit=1.0, walker_type=wt, random_state=0).action_spec()[0]
            repeat = int(cfg.get("repeat", 1))
            every = args.replan_every if args.replan_every else (1 if repeat > 1 else 2)
            mpc = MPC(_M(model), nrm, spec, dev, H=args.H, N=args.N, iters=args.iters, replan_every=every,
                      reward_src="state" if kind == "mpc" else "head", repeat=repeat, goal_w=args.goal_w, prior=(kind == "mpc_prior"),
                      polar=bool(cfg.get("polar", False)))
            print(f"{kind}: action repeat {repeat} (one decision = {repeat} sim steps), horizon {args.H} decisions "
                  f"= {args.H * repeat} sim steps = {args.H * repeat / 40:.1f} s, replan every {every}")
        rows, t0 = [], time.time()
        for ep in range(args.episodes):
            seed = args.seed_base + ep
            env = soccer.load(team_size=2, time_limit=args.time_limit, walker_type=wt, random_state=seed)
            torch.manual_seed(seed)
            rows.append(run_episode(env, kind, seed, mpc, bc, repeat))
            env.close()
        agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
               for k in ["shaped_return", "goals_for", "goals_against", "ball_progress_m", "min_agent_ball_dist", "steps"]}
        results[kind] = dict(summary_mean_std=agg, episodes=rows, seconds=time.time() - t0)
        print(f"{kind:7s} n={args.episodes} return {agg['shaped_return'][0]:.2f}+/-{agg['shaped_return'][1]:.2f} "
              f"goals {agg['goals_for'][0]:.2f}/{agg['goals_against'][0]:.2f} "
              f"ball progress {agg['ball_progress_m'][0]:.2f}m (+/-{agg['ball_progress_m'][1]:.2f}) ({time.time() - t0:.0f}s)")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(dict(args=vars(args), results=results), open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
