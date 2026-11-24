"""Exact counterfactual value-of-computation labels (guideline §3.2).

At probe states of Fixed-10 episodes: snapshot env + belief, plan THIS step with k CEM iterations,
continue M-1 decisions with the default planner, record the M-step return. Common random numbers:
the same continuation seed is used for every k.

  python scripts/counterfactual.py --task cartpole-swingup --model runs/cartpole-swingup_s0/model_ep500.pt \
      --seed 0 --out cf/cartpole_s0_ep500.npz
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from planet.agent import Agent
from planet.envs import DMCEnv
from planet.features import ALL_FEATURES, compute_features
from planet.models import WorldModel


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--states-per-episode", type=int, default=20)
    p.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 4, 6, 10])
    p.add_argument("--cem-seeds", type=int, default=3)
    p.add_argument("--continue-decisions", type=int, default=20, help="M")
    p.add_argument("--k0", type=int, default=2)
    p.add_argument("--candidates", type=int, default=1000)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--max-hours", type=float, default=11.0)
    return p.parse_args()


def main():
    args = parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    env = DMCEnv(args.task, seed=20_000 + args.seed)  # separate from train (seed) and eval (10000+seed)
    model = WorldModel(env.action_dim, stochastic=not args.deterministic).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()
    agent = Agent(model, env.action_dim, device,
                  dict(horizon=12, iterations=10, candidates=args.candidates, top_k=args.candidates // 10))
    rng = np.random.default_rng(args.seed)
    K, C, M = args.budgets, args.cem_seeds, args.continue_decisions
    rec = {"features": [], "R": [], "h": [], "s": [], "episode": [], "t": []}
    start = time.time()

    def save():
        np.savez_compressed(args.out, features=np.array(rec["features"]), R=np.array(rec["R"]),
                            h=np.array(rec["h"]), s=np.array(rec["s"]), episode=np.array(rec["episode"]),
                            t=np.array(rec["t"]), budgets=np.array(K), feature_names=np.array(ALL_FEATURES),
                            task=args.task, model=args.model)

    for ep in range(args.episodes):
        obs, done, t = env.reset(), False, 0
        agent.reset()
        n_probe = min(args.states_per_episode, env.max_decisions - M)
        probes = set(rng.choice(env.max_decisions - M, size=n_probe, replace=False).tolist())
        while not done:
            if t in probes:
                env_snap, ag_snap = env.snapshot(), agent.snapshot()
                # features after k0 iterations (fixed seed so features are reproducible)
                torch.manual_seed(999)
                _, info = agent.act(obs, iterations=args.k0)
                feats = compute_features(model, agent.h, agent.s, info["kl"], info["cem"], info["plan"])
                h, s = agent.h[0].cpu().numpy(), agent.s[0].cpu().numpy()
                R = np.zeros((len(K), C))
                for i, k in enumerate(K):
                    for c in range(C):
                        env.restore(env_snap); agent.restore(ag_snap)
                        torch.manual_seed(c)
                        a, _ = agent.act(obs, iterations=k)
                        o, r, d = env.step(a)
                        ret = r
                        torch.manual_seed(10_000 + c)  # same continuation randomness for every k
                        for _ in range(M - 1):
                            if d:
                                break
                            a, _ = agent.act(o)
                            o, r, d = env.step(a)
                            ret += r
                        R[i, c] = ret
                env.restore(env_snap); agent.restore(ag_snap)
                rec["features"].append([feats[n] for n in ALL_FEATURES]); rec["R"].append(R)
                rec["h"].append(h); rec["s"].append(s); rec["episode"].append(ep); rec["t"].append(t)
            a, _ = agent.act(obs)
            obs, _, done = env.step(a)
            t += 1
        save()
        print(f"episode {ep + 1}/{args.episodes}: {len(rec['R'])} states, "
              f"{(time.time() - start) / 3600:.2f} h", flush=True)
        if time.time() - start > 3600 * args.max_hours:
            print("time limit reached")
            break
    save()


if __name__ == "__main__":
    main()
