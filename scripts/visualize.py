"""Demo figures for a trained model:
  1. predictions.png  real frames vs. the model's open-loop predicted frames
  2. episode.gif      the agent acting in the environment
  3. curve.png        learning curve from log.csv (eval return vs. random-action seed episodes)

  python scripts/visualize.py --task cartpole-swingup --run runs/cartpole_demo --model runs/cartpole_demo/model_ep100.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from planet.agent import Agent
from planet.envs import DMCEnv
from planet.models import WorldModel, preprocess


def to_img(x):  # (3,H,W) in [-0.5,0.5] -> uint8 HWC
    return ((x.clamp(-0.5, 0.5) + 0.5) * 255).byte().permute(1, 2, 0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--run", required=True, help="run directory with log.csv; figures are written here")
    ap.add_argument("--model", required=True)
    ap.add_argument("--context", type=int, default=5)
    ap.add_argument("--predict", type=int, default=30)
    ap.add_argument("--candidates", type=int, default=1000)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = DMCEnv(args.task, seed=40_000)
    model = WorldModel(env.action_dim).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device)); model.eval()
    agent = Agent(model, env.action_dim, device,
                  dict(horizon=12, iterations=10, candidates=args.candidates, top_k=args.candidates // 10))

    # ---- run one episode with the planner, keep frames and actions ----
    obs, done, ret = env.reset(), False, 0.0
    agent.reset()
    frames, actions = [obs], []
    while not done:
        a, _ = agent.act(obs)
        obs, r, done = env.step(a)
        frames.append(obs); actions.append(a); ret += r
    print(f"episode return: {ret:.1f}")
    gif = [Image.fromarray(f).resize((192, 192), Image.NEAREST) for f in frames]
    gif[0].save(os.path.join(args.run, "episode.gif"), save_all=True, append_images=gif[1:], duration=60, loop=0)

    # ---- open-loop prediction: filter `context` real frames, then imagine with the real actions ----
    with torch.no_grad():
        start = 20
        h, s = model.rssm.init_state(1, device)
        prev_a = torch.zeros(1, env.action_dim, device=device)
        # warm up the belief on all frames up to `start + context` (posterior / filtering)
        for t in range(start + args.context):
            e = model.encoder(preprocess(torch.as_tensor(frames[t], device=device)[None], noise=False))
            h, s, _, _ = model.rssm.obs_step(h, s, prev_a, e)
            prev_a = torch.as_tensor(actions[t], device=device)[None]
        preds = []
        for k in range(args.predict):
            t = start + args.context + k
            if t >= len(actions):
                break
            h, s, _, _ = model.rssm.img_step(h, s, prev_a)
            preds.append(to_img(model.decoder(torch.cat([h, s], -1))[0]))
            prev_a = torch.as_tensor(actions[t], device=device)[None]
    show = list(range(0, len(preds), max(1, len(preds) // 8)))[:8]
    fig, ax = plt.subplots(2, len(show), figsize=(1.6 * len(show), 3.6))
    for j, k in enumerate(show):
        ax[0, j].imshow(frames[start + args.context + k + 1]); ax[0, j].set_title(f"t+{k + 1}", fontsize=8)
        ax[1, j].imshow(preds[k])
        for r in (0, 1):
            ax[r, j].axis("off")
    ax[0, 0].text(-8, 32, "real", rotation=90, va="center", ha="right")
    ax[1, 0].text(-8, 32, "model", rotation=90, va="center", ha="right")
    fig.suptitle(f"Open-loop prediction from {args.context} context frames (no images seen after that)", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(args.run, "predictions.png"), dpi=150)

    # ---- learning curve ----
    log = pd.read_csv(os.path.join(args.run, "log.csv"))
    plt.figure(figsize=(5, 3.2))
    plt.plot(log.episode, log.train_return, alpha=.4, label="training episodes (with exploration noise)")
    ev = log.dropna(subset=["eval_return"])
    plt.plot(ev.episode, ev.eval_return, "o-", label="evaluation (no noise)")
    rand = pd.read_csv(os.path.join(args.run, "random_returns.csv")) if os.path.exists(
        os.path.join(args.run, "random_returns.csv")) else None
    if rand is not None:
        plt.axhline(rand["return"].mean(), color="k", ls="--", lw=1, label="random actions")
    plt.xlabel("episode"); plt.ylabel("return"); plt.title(args.task); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(args.run, "curve.png"), dpi=150)
    print("wrote", [f for f in ("episode.gif", "predictions.png", "curve.png")])


if __name__ == "__main__":
    main()
