"""Collect episodes from dm_control soccer for world-model training.

Each episode is saved as one .npz with:
  states   (T+1, S)  float32  flattened proprioceptive/ball state of player 0
  actions  (T, P, A) float32  actions for all P players (A = 3 for boxhead, 8 for ant)
  rewards  (T,)      float32  reward of player 0
  frames   (T+1, H, W, 3) uint8   only if --render (top-down camera)
  meta     walker, policy, seed

Usage (inside WSL2, MUJOCO_GL=egl or osmesa):
  python collect_data.py --walker boxhead --episodes 20 --policy mix --out data/boxhead   # mix = random/sticky/aim
  python collect_data.py --walker ant --episodes 20 --policy sticky --render --size 64
"""
import argparse
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from dm_control.locomotion import soccer  # noqa: E402

STATE_KEYS = [
    "ball_ego_position", "ball_ego_linear_velocity", "ball_ego_angular_velocity",
    "joints_pos", "joints_vel", "body_height", "prev_action",
    "sensors_velocimeter", "sensors_gyro",
    "teammate_0_ego_position", "opponent_0_ego_position", "opponent_1_ego_position",
    "opponent_goal_mid", "team_goal_mid",
]


STATS_KEYS = [
    "stats_vel_to_ball", "stats_closest_vel_to_ball", "stats_veloc_forward",
    "stats_vel_ball_to_goal", "stats_home_score", "stats_away_score",
    "ball_goal_dist",   # distance from ball to the opponent goal centre (metres, frame-invariant)
    "ball_agent_dist",  # distance from player 0 to the ball (metres)
]


def stats_vec(obs0):
    base = [float(np.ravel(obs0[k])[0]) for k in STATS_KEYS if k.startswith("stats_")]
    ball = np.asarray(obs0["ball_ego_position"]).ravel()[:2]
    goal = np.asarray(obs0["opponent_goal_mid"]).ravel()[:2]
    # both vectors are in the agent's egocentric frame, so |goal - ball| is the true ball-goal distance
    return np.array(base + [np.linalg.norm(goal - ball), np.linalg.norm(ball)], dtype=np.float32)


def flat_state(obs0):
    parts = [np.asarray(obs0[k], dtype=np.float32).ravel() for k in STATE_KEYS if k in obs0]
    return np.concatenate(parts)


class Policy:
    """Per-player action generators. All return actions inside the action spec bounds."""

    def __init__(self, kind, specs, rng):
        self.kind, self.specs, self.rng = kind, specs, rng
        self.kick_mode = os.environ.get("AIM2_KICK", "none")  # aligned | none
        self.hold = [None] * len(specs)
        self.left = [0] * len(specs)

    def _rand(self, s):
        return self.rng.uniform(s.minimum, s.maximum).astype(np.float32)

    def act(self, ts):
        out = []
        for i, s in enumerate(self.specs):
            if self.kind == "random":
                a = self._rand(s)
            elif self.kind == "sticky":  # hold a random action for 5-20 steps -> smoother motion
                if self.left[i] <= 0:
                    self.hold[i] = self._rand(s)
                    self.left[i] = int(self.rng.integers(5, 21))
                self.left[i] -= 1
                a = self.hold[i]
            elif self.kind == "holdlong":  # hold a random action for 24-120 steps (0.6-3 s): covers sustained driving in any direction
                if self.left[i] <= 0:
                    self.hold[i] = self._rand(s)
                    self.left[i] = int(self.rng.integers(24, 121))
                self.left[i] -= 1
                a = self.hold[i]
            elif self.kind == "chase":  # crude: drive forward, steer toward ball (boxhead only; see README)
                bx, by = np.asarray(ts.observation[i]["ball_ego_position"]).ravel()[:2]
                a = np.zeros(s.shape, np.float32)
                a[0] = 1.0                                   # assumed: forward
                a[1] = np.clip(np.arctan2(by, bx), -1, 1)    # assumed: turn
                a = np.clip(a, s.minimum, s.maximum)
            elif self.kind == "aim":  # BOXHEAD: get behind the ball on the line to the opponent goal, push, kick
                o = ts.observation[i]
                ball = np.asarray(o["ball_ego_position"]).ravel()[:2]
                goal = np.asarray(o["opponent_goal_mid"]).ravel()[:2]
                gdir = (goal - ball) / (np.linalg.norm(goal - ball) + 1e-6)
                aim_pt = ball - 3.0 * gdir
                target = aim_pt if np.linalg.norm(aim_pt) > 3.0 and np.linalg.norm(ball) > 4.0 else ball
                a = np.zeros(s.shape, np.float32)
                a[0] = 1.0                                          # roll (BOXHEAD action names: roll, steer, kick)
                a[1] = np.clip(2.0 * np.arctan2(target[1], target[0]), -1, 1)   # steer
                a[2] = 1.0 if np.linalg.norm(ball) < 3.0 else 0.0   # kick when close to the ball
                a = np.clip(a, s.minimum, s.maximum)
            elif self.kind == "chase2":  # corrected-frame chase: drive toward the ball (forward is -x)
                bx, by = np.asarray(ts.observation[i]["ball_ego_position"]).ravel()[:2]
                ang = np.arctan2(by, -bx)
                a = np.zeros(s.shape, np.float32)
                a[0] = 1.0 if abs(ang) < 1.2 else 0.0
                a[1] = np.clip(2.0 * ang, -1, 1)
                a = np.clip(a, s.minimum, s.maximum)
            elif self.kind == "aim2":  # BOXHEAD, CORRECTED frame: measured in this simulator, forward is -x and steer+ lowers atan2(y,-x)
                o = ts.observation[i]
                ball = np.asarray(o["ball_ego_position"]).ravel()[:2] * np.array([-1.0, 1.0])
                goal = np.asarray(o["opponent_goal_mid"]).ravel()[:2] * np.array([-1.0, 1.0])
                gdir = (goal - ball) / (np.linalg.norm(goal - ball) + 1e-6)
                aim_pt = ball - 3.0 * gdir
                target = aim_pt if np.linalg.norm(aim_pt) > 3.0 and np.linalg.norm(ball) > 4.0 else ball
                ang = np.arctan2(target[1], target[0])
                a = np.zeros(s.shape, np.float32)
                a[0] = 1.0 if abs(ang) < 1.2 else 0.0               # do not drive away while badly misaligned
                a[1] = np.clip(2.0 * ang, -1, 1)
                gang = abs(np.arctan2(goal[1], goal[0])) if goal[0] > 0 else 3.14
                a[2] = 1.0 if (self.kick_mode == "aligned" and np.linalg.norm(ball) < 3.0 and ball[0] > 0 and gang < 0.35) else 0.0
                a = np.clip(a, s.minimum, s.maximum)
            else:
                raise ValueError(self.kind)
            out.append(a)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walker", choices=["boxhead", "ant"], default="boxhead")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--policy", choices=["random", "sticky", "holdlong", "chase", "aim", "chase2", "aim2", "mix"], default="mix")
    ap.add_argument("--team_size", type=int, default=2)
    ap.add_argument("--time_limit", type=float, default=10.0, help="seconds of game time")
    ap.add_argument("--render", action="store_true", help="also save top-down frames")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--camera", default="top_down")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    walker = {"boxhead": soccer.WalkerType.BOXHEAD, "ant": soccer.WalkerType.ANT}[args.walker]

    for ep in range(args.episodes):
        seed = args.seed * 100000 + ep
        rng = np.random.default_rng(seed)
        env = soccer.load(team_size=args.team_size, time_limit=args.time_limit,
                          walker_type=walker, random_state=seed)
        specs = env.action_spec()
        kind = args.policy
        if kind == "mix":
            kind = ["random", "sticky", "aim" if args.walker == "boxhead" else "sticky"][ep % 3]
        pol = Policy(kind, specs, rng)

        ts = env.reset()
        states, actions, rewards, frames = [flat_state(ts.observation[0])], [], [], []
        stats = [stats_vec(ts.observation[0])]
        if args.render:
            frames.append(env.physics.render(args.size, args.size, camera_id=args.camera))
        while not ts.last():
            acts = pol.act(ts)
            ts = env.step(acts)
            actions.append(np.stack(acts))
            rewards.append(float(ts.reward[0]) if ts.reward is not None else 0.0)
            states.append(flat_state(ts.observation[0]))
            stats.append(stats_vec(ts.observation[0]))
            if args.render:
                frames.append(env.physics.render(args.size, args.size, camera_id=args.camera))

        data = dict(states=np.stack(states), actions=np.stack(actions).astype(np.float32),
                    rewards=np.array(rewards, np.float32),
                    stats=np.stack(stats), stats_keys=np.array(STATS_KEYS),
                    meta=np.array([args.walker, kind, str(seed)]))
        if args.render:
            data["frames"] = np.stack(frames)
        np.savez_compressed(os.path.join(args.out, f"ep_{ep:05d}.npz"), **data)
        print(f"ep {ep}: policy={kind} T={len(rewards)} state_dim={data['states'].shape[1]} "
              f"act={data['actions'].shape[1:]} return={sum(rewards):.1f}")
        env.close()


if __name__ == "__main__":
    main()
