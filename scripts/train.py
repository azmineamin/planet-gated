"""Train a PlaNet agent on one DMC task from pixels, with checkpoint/resume for Kaggle sessions.

Example:
  python scripts/train.py --task cartpole-swingup --seed 0 --outdir runs/cartpole_s0
  python scripts/train.py ... --resume /kaggle/input/<prev-output>/runs/cartpole_s0/ckpt.pt
"""
import argparse
import csv
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from planet.agent import Agent, random_action
from planet.buffer import ReplayBuffer
from planet.envs import DMCEnv
from planet.models import WorldModel


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="cartpole-swingup")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default="runs/debug")
    p.add_argument("--resume", default=None, help="path to a ckpt.pt to continue from")
    p.add_argument("--episodes", type=int, default=500, help="total collected episodes incl. seed episodes")
    p.add_argument("--seed-episodes", type=int, default=5)
    p.add_argument("--updates", type=int, default=100, help="gradient updates per collected episode")
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--chunk", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--free-nats", type=float, default=3.0)
    p.add_argument("--expl-noise", type=float, default=0.3)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--candidates", type=int, default=1000)
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--deterministic", action="store_true", help="deterministic-only RSSM control variant")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--ckpt-minutes", type=float, default=30)
    p.add_argument("--max-hours", type=float, default=11.0, help="stop + save before Kaggle's 12 h limit")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_torch(batch, device):
    return {
        "obs": torch.as_tensor(batch["obs"], device=device),
        "action": torch.as_tensor(batch["action"], device=device),
        "reward": torch.as_tensor(batch["reward"], device=device),
    }


def run_episode(env, agent=None, rng=None, explore_noise=0.0):
    obs = env.reset()
    if agent is not None:
        agent.reset()
    O, A, R = [obs], [np.zeros(env.action_dim, np.float32)], [0.0]
    plan_ms, kls, done = [], [], False
    while not done:
        if agent is None:
            a = random_action(env.action_dim, rng)
        else:
            t0 = time.perf_counter()
            a, info = agent.act(obs, explore_noise)
            plan_ms.append(1000 * (time.perf_counter() - t0))
            kls.append(info["kl"])
        obs, r, done = env.step(a)
        O.append(obs); A.append(a.astype(np.float32)); R.append(r)
    ep = {"obs": np.stack(O), "action": np.stack(A), "reward": np.array(R, np.float32)}
    info = {"return": float(sum(R)),
            "plan_ms": float(np.mean(plan_ms)) if plan_ms else 0.0,
            "kl": float(np.mean(kls)) if kls else 0.0}
    return ep, info


def save_ckpt(path, model, optim, buffer, state):
    tmp = path + ".tmp"
    torch.save({
        "model": model.state_dict(), "optim": optim.state_dict(), "buffer": buffer.episodes,
        "state": state, "py_rng": random.getstate(), "np_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }, tmp)
    os.replace(tmp, path)


def main():
    args = parse()
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    env = DMCEnv(args.task, seed=args.seed)
    eval_env = DMCEnv(args.task, seed=10_000 + args.seed)
    model = WorldModel(env.action_dim, stochastic=not args.deterministic).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-4)
    buffer = ReplayBuffer()
    plan_cfg = dict(horizon=args.horizon, iterations=args.iterations,
                    candidates=args.candidates, top_k=args.top_k)
    agent = Agent(model, env.action_dim, device, plan_cfg)
    state = {"episode": 0, "updates": 0, "train_hours": 0.0}

    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); optim.load_state_dict(ck["optim"])
        buffer.episodes = ck["buffer"]; state = ck["state"]
        random.setstate(ck["py_rng"]); np.random.set_state(ck["np_rng"]); torch.set_rng_state(ck["torch_rng"])
        if ck["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        rng = np.random.default_rng(args.seed + 1000 * state["episode"])  # fresh but reproducible stream
        print(f"resumed at episode {state['episode']}")

    log_path = os.path.join(args.outdir, "log.csv")
    fields = ["episode", "env_steps", "train_return", "eval_return", "img_loss", "rew_loss", "kl",
              "plan_ms", "update_ms", "train_hours"]
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            csv.DictWriter(f, fields).writeheader()
    with open(os.path.join(args.outdir, "config.txt"), "a") as f:
        f.write(f"{vars(args)} torch={torch.__version__} device={device} "
                f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}\n")

    ckpt_path = os.path.join(args.outdir, "ckpt.pt")
    session_start = last_ckpt = time.time()

    # seed episodes with random actions
    while state["episode"] < args.seed_episodes:
        ep, info = run_episode(env, rng=rng)
        buffer.add(ep); state["episode"] += 1
        print(f"seed episode {state['episode']} return {info['return']:.1f}")
        rpath = os.path.join(args.outdir, "random_returns.csv")  # random-action baseline
        new = not os.path.exists(rpath)
        with open(rpath, "a") as f:
            if new:
                f.write("episode,return\n")
            f.write(f"{state['episode']},{info['return']}\n")

    while state["episode"] < args.episodes:
        t_start = time.time()
        # ---- model learning ----
        model.train()
        logs = []
        t0 = time.perf_counter()
        for _ in range(args.updates):
            batch = to_torch(buffer.sample(args.batch, args.chunk, rng), device)
            loss, l = model.loss(batch, args.free_nats)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1000.0)
            optim.step()
            logs.append(l)
        update_ms = 1000 * (time.perf_counter() - t0) / args.updates
        state["updates"] += args.updates

        # ---- data collection ----
        model.eval()
        ep, info = run_episode(env, agent, explore_noise=args.expl_noise)
        buffer.add(ep); state["episode"] += 1

        eval_ret = ""
        if state["episode"] % args.eval_every == 0:
            eval_ret = float(np.mean([run_episode(eval_env, agent)[1]["return"]
                                      for _ in range(args.eval_episodes)]))
        state["train_hours"] += (time.time() - t_start) / 3600
        row = {"episode": state["episode"], "env_steps": buffer.num_steps * env.action_repeat,
               "train_return": info["return"], "eval_return": eval_ret,
               "img_loss": np.mean([l["img_loss"] for l in logs]),
               "rew_loss": np.mean([l["rew_loss"] for l in logs]),
               "kl": np.mean([l["kl"] for l in logs]),
               "plan_ms": info["plan_ms"], "update_ms": update_ms, "train_hours": state["train_hours"]}
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fields).writerow(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

        # model snapshots at 25/50/75/100% of training, used for the counterfactual study (RQ1)
        if state["episode"] % max(1, args.episodes // 4) == 0:
            torch.save(model.state_dict(), os.path.join(args.outdir, f"model_ep{state['episode']}.pt"))
        if time.time() - last_ckpt > 60 * args.ckpt_minutes:
            save_ckpt(ckpt_path, model, optim, buffer, state); last_ckpt = time.time()
        if time.time() - session_start > 3600 * args.max_hours:
            print("session time limit reached, saving and exiting")
            break

    save_ckpt(ckpt_path, model, optim, buffer, state)
    torch.save(model.state_dict(), os.path.join(args.outdir, f"model_ep{state['episode']}.pt"))
    print("done", state)


if __name__ == "__main__":
    main()
