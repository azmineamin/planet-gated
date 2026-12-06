"""Figures for one run: episode GIF, open-loop predictions vs real frames, learning curve.

  python scripts/visualize.py --task cartpole-swingup --run runs/cartpole-swingup_s0 \
      --model runs/cartpole-swingup_s0/model_ep250.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image

from planet.envs import DMCEnv
from planet.loading import load_agent
from planet.models import preprocess


def to_img(x):  # (3,H,W) in [-0.5,0.5] -> uint8 HWC
    return ((x.clamp(-0.5, 0.5) + 0.5) * 255).byte().permute(1, 2, 0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--run", required=True, help="run directory with log.csv; figures are written here")
    ap.add_argument("--model", required=True)
    ap.add_argument("--context", type=int, default=5, help="real frames the model sees before predicting")
    ap.add_argument("--start", type=int, default=20, help="first context frame")
    ap.add_argument("--predict", type=int, default=30)
    ap.add_argument("--mode", default="policy", choices=["policy", "plan"])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = DMCEnv(args.task, seed=40_000)
    agent, model, _ = load_agent(args.model, env, device)

    # ---- run one episode, keep frames and actions ----
    obs, done, ret = env.reset(), False, 0.0
    agent.reset()
    frames, actions = [obs], []
    while not done:
        a, _ = agent.act(obs, mode=args.mode)
        obs, r, done = env.step(a)
        frames.append(obs); actions.append(a); ret += r
    print(f"episode return ({args.mode}): {ret:.1f}")
    gif = [Image.fromarray(f).resize((192, 192), Image.NEAREST) for f in frames]
    gif[0].save(os.path.join(args.run, "episode.gif"), save_all=True, append_images=gif[1:], duration=60, loop=0)

    # ---- open-loop prediction: filter `context` real frames, then imagine with the real actions ----
    # frames[t] is the result of actions[t-1]. The model starts from an empty belief at frame `start`, sees
    # frames start .. start+context-1, then predicts frames start+context, ... from actions alone.
    with torch.no_grad():
        h, s = model.rssm.init_state(1, device)
        prev_a = torch.zeros(1, env.action_dim, device=device)
        for t in range(args.start, args.start + args.context):
            e = model.encoder(preprocess(torch.as_tensor(frames[t], device=device)[None]))
            h, s, _, _ = model.rssm.obs_step(h, s, prev_a, e)
            prev_a = torch.as_tensor(actions[t], device=device)[None]
        preds = []
        for k in range(args.predict):
            t = args.start + args.context + k          # frame being predicted = result of actions[t-1]
            if t >= len(frames):
                break
            h, s, _ = model.rssm.img_step(h, s, prev_a)
            preds.append(to_img(model.decoder(torch.cat([h, s], -1))[0]))
            if t < len(actions):
                prev_a = torch.as_tensor(actions[t], device=device)[None]
    show = list(range(0, len(preds), max(1, len(preds) // 8)))[:8]
    fig, ax = plt.subplots(2, len(show), figsize=(1.6 * len(show), 3.6))
    for j, k in enumerate(show):
        ax[0, j].imshow(frames[args.start + args.context + k]); ax[0, j].set_title(f"t+{k + 1}", fontsize=8)
        ax[1, j].imshow(preds[k])
        for r in (0, 1):
            ax[r, j].axis("off")
    ax[0, 0].text(-8, 32, "real", rotation=90, va="center", ha="right")
    ax[1, 0].text(-8, 32, "model", rotation=90, va="center", ha="right")
    fig.suptitle(f"Open-loop prediction after {args.context} context frames (no images seen after that)", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(args.run, "predictions.png"), dpi=150); plt.close()

    # ---- learning curve ----
    log = pd.read_csv(os.path.join(args.run, "log.csv"))
    plt.figure(figsize=(5, 3.2))
    plt.plot(log.env_steps, log.train_return, alpha=.4, label="training episodes (sampled actions)")
    ev = log.dropna(subset=["eval_return"])
    plt.plot(ev.env_steps, ev.eval_return, "o-", ms=3, label="evaluation: Dreamer actor")
    if "eval_iqm" in log and log.eval_iqm.notna().any():  # resumed runs: IQM of 10 evaluation episodes
        evq = log.dropna(subset=["eval_iqm"])
        plt.plot(evq.env_steps, evq.eval_iqm, "^-", ms=3, label="evaluation: Dreamer actor (IQM)")
    evp = log.dropna(subset=["eval_return_plan"])
    if len(evp):
        plt.plot(evp.env_steps, evp.eval_return_plan, "s-", ms=3, label="evaluation: iCEM planner")
    rpath = os.path.join(args.run, "random_returns.csv")
    if os.path.exists(rpath):
        plt.axhline(pd.read_csv(rpath)["return"].mean(), color="k", ls="--", lw=1, label="random actions")
    plt.xlabel("environment steps"); plt.ylabel("return"); plt.title(args.task); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(args.run, "curve.png"), dpi=150); plt.close()
    print("wrote", [f for f in ("episode.gif", "predictions.png", "curve.png")])


if __name__ == "__main__":
    main()
