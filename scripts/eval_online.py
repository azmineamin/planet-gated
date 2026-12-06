"""Online test-time evaluation of planners/gates on paired episodes (RQ3 confirmation).

Methods: fixed{k} for each k (k = 0 is the Dreamer actor alone, k >= 1 is iCEM with k iterations at every
step) and every gate in each --gate-json file (binary baselines and graded rating gates). A gate file written
from block-level data (key "block" = B) is run block-level: one decision per block of B steps, method name
"<gate>@B<B>". Per episode the CSV records the return, mean iCEM iterations per step, wall-clock ms per step and
the fraction of steps that ran iCEM.

  python scripts/eval_online.py --task cartpole-swingup --model runs/cartpole-swingup_s0/model_ep250.pt \
      --gate-json results/cartpole/gates_B10.json results/cartpole/gates_B20.json --out results/cartpole/online.csv
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from planet.envs import DMCEnv
from planet.gates import load_gates
from planet.loading import load_agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gate-json", nargs="*", default=[])
    ap.add_argument("--gates", nargs="*", default=None, help="only these gate names (default: all in the files)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--fixed", type=int, nargs="+", default=[0, 1, 2, 4, 6])
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--population", type=int, default=270, help="iCEM initial population")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent, _, _ = load_agent(args.model, DMCEnv(args.task, seed=0), device, population=args.population)

    methods = {f"fixed{k}": (None, k, 1) for k in args.fixed}
    for path in args.gate_json:
        if not os.path.exists(path):
            print("missing", path); continue
        block = int(json.load(open(path)).get("block", 1))
        suffix = f"@B{block}" if block > 1 else ""
        methods.update({name + suffix: (g, g.kmax, block) for name, g in load_gates(path).items()
                        if args.gates is None or name in args.gates})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    start = time.time()
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "episode", "return", "mean_iterations", "ms_per_step", "icem_frac"])
        # episode-major order, so a time limit still leaves every method with the same episodes
        for ep in range(args.episodes):
            if time.time() - start > 3600 * args.max_hours:
                print("time limit reached"); break
            for name, (gate, iters, block) in methods.items():
                env = DMCEnv(args.task, seed=30_000 + ep)  # identical initial states for every method
                torch.manual_seed(ep)
                obs, done, ret, its, ms = env.reset(), False, 0.0, [], []
                agent.reset()
                while not done:
                    t0 = time.perf_counter()
                    a, info = agent.act(obs, gate=gate, iterations=iters, block=block)
                    ms.append(1000 * (time.perf_counter() - t0)); its.append(info["iterations"])
                    obs, r, done = env.step(a); ret += r
                frac = float(np.mean(np.array(its) > 0))
                w.writerow([name, ep, ret, np.mean(its), np.mean(ms), frac]); f.flush()
                print(f"{name:22s} ep {ep}: return {ret:7.1f}  iters {np.mean(its):4.2f}  {np.mean(ms):6.1f} ms  "
                      f"iCEM steps {frac:4.2f}", flush=True)


if __name__ == "__main__":
    main()
