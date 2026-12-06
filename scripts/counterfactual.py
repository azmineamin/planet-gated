"""Exact counterfactual value-of-computation ratings for BLOCK-level planning budgets.

iCEM no longer has to run at every control step. An episode is split into blocks of B consecutive steps; at the
first step of a block a gate picks one budget for the whole block (0 = the Dreamer actor, k >= 1 = iCEM with k
iterations at every step of the block). This script produces the labels for such gates:

At every block start t = 0, B, 2B, ... of default-planner episodes: snapshot env + belief + iCEM warm start,
compute the gate features after k0 iCEM iterations, then for every budget k act B steps with budget k and
continue M more steps with the continuation budget (default 0 = actor, cheap), and record the (B + M)-step return
R_k. The continuous R_k for every budget is the graded rating used by the rating gate; a binary label
"iCEM in this block or not" can be derived from it. Common random numbers: planner seed c and the continuation
seed 10000 + c are the same for every k.

  python scripts/counterfactual.py --task cartpole-swingup --model runs/cartpole-swingup_s0/model_ep250.pt \
      --seed 0 --block 20 --out cf/cartpole-swingup_s0_B20.npz
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from planet.envs import DMCEnv
from planet.features import ALL_FEATURES, compute_features
from planet.loading import load_agent


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--block", type=int, default=20, help="B: consecutive steps that share one budget")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--states-per-episode", type=int, default=None,
                   help="random subset of the block starts per episode (default: all of them)")
    p.add_argument("--budgets", type=int, nargs="+", default=[0, 1, 2, 4, 6])
    p.add_argument("--cem-seeds", type=int, default=3)
    p.add_argument("--continue-steps", type=int, default=20, help="M: steps after the block")
    p.add_argument("--continue-budget", type=int, default=0, help="budget for the M continuation steps")
    p.add_argument("--k0", type=int, default=1)
    p.add_argument("--max-hours", type=float, default=11.0)
    p.add_argument("--population", type=int, default=270, help="iCEM initial population")
    return p.parse_args()


def main():
    args = parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    env = DMCEnv(args.task, seed=20_000 + args.seed)  # separate from train (seed) and eval (10000+seed)
    agent, model, ac = load_agent(args.model, env, device, population=args.population)
    kmax = max(args.budgets)
    rng = np.random.default_rng(args.seed)
    K, C, B, M = args.budgets, args.cem_seeds, args.block, args.continue_steps
    rec = {"features": [], "R": [], "h": [], "s": [], "episode": [], "t": []}
    start = time.time()

    def save():
        np.savez_compressed(args.out, features=np.array(rec["features"]), R=np.array(rec["R"]),
                            h=np.array(rec["h"], np.float32), s=np.array(rec["s"], np.float32),
                            episode=np.array(rec["episode"]), t=np.array(rec["t"]), budgets=np.array(K),
                            k0=args.k0, block=B, continue_steps=M, continue_budget=args.continue_budget,
                            feature_names=np.array(ALL_FEATURES), task=args.task, model=args.model)

    def run(obs, budget, steps):
        ret, done = 0.0, False
        for _ in range(steps):
            a, _ = agent.act(obs, iterations=budget)
            obs, r, done = env.step(a)
            ret += r
            if done:
                break
        return obs, ret, done

    starts = [t for t in range(0, env.max_decisions, B) if t + B + M <= env.max_decisions]
    timed_out = False
    for ep in range(args.episodes):
        obs, done, t = env.reset(), False, 0
        agent.reset()
        n = len(starts) if args.states_per_episode is None else min(args.states_per_episode, len(starts))
        probes = set(rng.choice(starts, size=n, replace=False).tolist())
        while not done:
            if t in probes:
                env_snap, ag_snap = env.snapshot(), agent.snapshot()
                torch.manual_seed(999)  # features after k0 iterations, reproducible
                _, info = agent.act(obs, iterations=args.k0)
                with agent._fp16():  # the same precision as the gate's features at test time
                    feats = compute_features(model, ac, agent.h, agent.s, info["kl"], info["cem"], info["plan"],
                                             ag_snap[3] / env.max_decisions)
                h, s = agent.h[0].cpu().numpy(), agent.s[0].cpu().numpy()
                R = np.zeros((len(K), C))
                for i, k in enumerate(K):
                    for c in range(C):
                        env.restore(env_snap); agent.restore(ag_snap)
                        torch.manual_seed(c)
                        o, ret, d = run(obs, k, B)
                        torch.manual_seed(10_000 + c)  # same continuation randomness for every k
                        if not d:
                            ret += run(o, args.continue_budget, M)[1]
                        R[i, c] = ret
                env.restore(env_snap); agent.restore(ag_snap)
                rec["features"].append([feats[n] for n in ALL_FEATURES]); rec["R"].append(R)
                rec["h"].append(h); rec["s"].append(s); rec["episode"].append(ep); rec["t"].append(t)
            a, _ = agent.act(obs, iterations=kmax)
            obs, _, done = env.step(a)
            t += 1
            if time.time() - start > 3600 * args.max_hours:
                timed_out = True
                break
        save()
        print(f"B={B} episode {ep + 1}/{args.episodes}: {len(rec['R'])} states, "
              f"{(time.time() - start) / 3600:.2f} h", flush=True)
        if timed_out:
            print("time limit reached")
            break
    save()


if __name__ == "__main__":
    main()
