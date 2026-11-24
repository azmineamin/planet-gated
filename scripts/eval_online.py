"""Online test-time evaluation of planners/gates on paired episodes (RQ3 confirmation).

  python scripts/eval_online.py --task cartpole-swingup --model runs/cartpole-swingup_s0/model_ep500.pt \
      --gate-json gates_cartpole.json --out results/cartpole/online_s0.csv
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from planet.agent import Agent
from planet.envs import DMCEnv
from planet.gates import load_gates
from planet.models import WorldModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gate-json", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--fixed", type=int, nargs="+", default=[1, 2, 4, 6, 10])
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe = DMCEnv(args.task, seed=0)
    model = WorldModel(probe.action_dim, stochastic=not args.deterministic).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device)); model.eval()
    agent = Agent(model, probe.action_dim, device, dict(horizon=12, iterations=10, candidates=1000, top_k=100))

    methods = {f"fixed{k}": (None, k) for k in args.fixed}
    if args.gate_json:
        methods.update({name: (g, 10) for name, g in load_gates(args.gate_json).items()})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["method", "episode", "return", "mean_iterations", "ms_per_step"])
        for name, (gate, iters) in methods.items():
            for ep in range(args.episodes):
                env = DMCEnv(args.task, seed=30_000 + ep)  # identical initial states for every method
                torch.manual_seed(ep)
                obs, done, ret, its, ms = env.reset(), False, 0.0, [], []
                agent.reset()
                while not done:
                    t0 = time.perf_counter()
                    a, info = agent.act(obs, gate=gate, iterations=iters)
                    ms.append(1000 * (time.perf_counter() - t0)); its.append(info["iterations"])
                    obs, r, done = env.step(a); ret += r
                w.writerow([name, ep, ret, np.mean(its), np.mean(ms)]); f.flush()
                print(f"{name:18s} ep {ep}: return {ret:7.1f}  iters {np.mean(its):4.1f}  {np.mean(ms):6.1f} ms", flush=True)


if __name__ == "__main__":
    main()
