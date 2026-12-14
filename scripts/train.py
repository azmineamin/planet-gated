"""Train a Dreamer agent (DreamerV3 world model + actor-critic) on one DMC task from pixels, with
checkpoint/resume for Kaggle sessions. Data is collected with the actor (as in DreamerV3); evaluation reports
both the actor and the iCEM planner on the same world model.

Mixed precision: --precision fp16 (default on CUDA) runs the world-model loss, the imagination rollout and acting
under float16 autocast with dynamic loss scaling (one GradScaler per optimiser). Checkpoints store the replay
buffer zlib-compressed. Actor evaluations report the mean and the interquartile mean (IQM, rliable) of the
evaluation episodes; the iCEM evaluation runs every --plan-eval-every episodes only.

Example:
  python scripts/train.py --task cartpole-swingup --seed 0 --outdir runs/cartpole-swingup_s0
  python scripts/train.py ... --resume /kaggle/input/<prev-output>/runs/cartpole-swingup_s0/ckpt.pt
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

from planet.actor_critic import ActorCritic
from planet.agent import Agent, random_action
from planet.buffer import ReplayBuffer, pack_episodes, unpack_episodes
from planet.envs import DMCEnv
from planet.icem import NOISE_BETA
from planet.models import SIZES, WorldModel


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="cartpole-swingup")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default="runs/debug")
    p.add_argument("--resume", default=None, help="path to a ckpt.pt to continue from")
    p.add_argument("--size", default="S", choices=list(SIZES))
    p.add_argument("--steps", type=int, default=250_000, help="environment steps (incl. action repeat)")
    p.add_argument("--action-repeat", type=int, default=None)
    p.add_argument("--seed-episodes", type=int, default=5)
    p.add_argument("--train-ratio", type=float, default=256,
                   help="replayed steps per policy step (DreamerV3 dmc_vision: 256)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--model-lr", type=float, default=1e-4)
    p.add_argument("--ac-lr", type=float, default=3e-5)
    p.add_argument("--deterministic", action="store_true", help="deterministic-latent control variant (RQ2)")
    p.add_argument("--precision", default="fp16", choices=["fp16", "fp32"], help="fp16 = autocast + loss scaling")
    # iCEM (evaluation planner)
    p.add_argument("--horizon", type=int, default=15)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--population", type=int, default=270)
    p.add_argument("--elites", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=10, help="episodes")
    p.add_argument("--eval-episodes", type=int, default=10, help="actor evaluation episodes (mean and IQM)")
    p.add_argument("--plan-eval-episodes", type=int, default=1, help="iCEM evaluation episodes")
    p.add_argument("--plan-eval-every", type=int, default=50, help="episodes between iCEM evaluations")
    p.add_argument("--ckpt-minutes", type=float, default=60)
    p.add_argument("--max-hours", type=float, default=11.0, help="stop + save before Kaggle's 12 h limit")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def to_torch(batch, device):
    return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}


def plan_cfg_from(args, task):
    return dict(horizon=args.horizon, iterations=args.iterations, population=args.population,
                elites=args.elites, beta=NOISE_BETA.get(task, 2.0),
                init_std=1.0 if task == "cartpole-swingup" else 0.5)  # iCEM: sigma_init 1.0 for cartpole


def run_episode(env, agent=None, rng=None, mode="policy", explore=False):
    obs = env.reset()
    if agent is not None:
        agent.reset()
    O, A, R = [obs], [np.zeros(env.action_dim, np.float32)], [0.0]
    act_ms, kls, iters, done = [], [], [], False
    while not done:
        if agent is None:
            a = random_action(env.action_dim, rng)
        else:
            t0 = time.perf_counter()
            a, info = agent.act(obs, mode=mode, explore=explore)
            act_ms.append(1000 * (time.perf_counter() - t0)); kls.append(info["kl"]); iters.append(info["iterations"])
        obs, r, done = env.step(a)
        O.append(obs); A.append(a.astype(np.float32)); R.append(r)
        yield None  # lets the caller interleave training updates with environment steps
    ep = {"obs": np.stack(O), "action": np.stack(A), "reward": np.array(R, np.float32)}
    info = {"return": float(sum(R)), "act_ms": float(np.mean(act_ms)) if act_ms else 0.0,
            "kl": float(np.mean(kls)) if kls else 0.0}
    yield ep, info


def episode(env, agent=None, rng=None, mode="policy", explore=False, on_step=None):
    for out in run_episode(env, agent, rng, mode, explore):
        if out is None:
            if on_step:
                on_step()
        else:
            return out


def iqm(x):
    """Interquartile mean (Agarwal et al. 2021): mean of the middle 50% of the values."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float(x[int(np.floor(0.25 * n)):int(np.ceil(0.75 * n))].mean()) if n >= 4 else float(x.mean())


def save_ckpt(path, model, ac, model_opt, buffer, state, scaler):
    tmp = path + ".tmp"
    torch.save({
        "model": model.state_dict(), "ac": ac.state_dict(), "model_opt": model_opt.state_dict(),
        "actor_opt": ac.actor_opt.state_dict(), "critic_opt": ac.critic_opt.state_dict(),
        "scalers": {"model": scaler.state_dict(), "actor": ac.actor_scaler.state_dict(),
                    "critic": ac.critic_scaler.state_dict()},
        "buffer": pack_episodes(buffer.episodes), "state": state, "py_rng": random.getstate(),
        "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }, tmp)
    os.replace(tmp, path)


def save_weights(path, model, ac, args):
    torch.save({"model": model.state_dict(), "ac": ac.state_dict(), "size": args.size,
                "deterministic": args.deterministic, "task": args.task}, path)


def main():
    args = parse()
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    env = DMCEnv(args.task, seed=args.seed, action_repeat=args.action_repeat)
    eval_env = DMCEnv(args.task, seed=10_000 + args.seed, action_repeat=args.action_repeat)
    model = WorldModel(env.action_dim, stochastic=not args.deterministic, size=args.size).to(device)
    cfg = SIZES[args.size]
    amp = args.precision == "fp16" and device.type == "cuda"
    ac = ActorCritic(model.rssm.feat_dim, env.action_dim, cfg["units"], cfg["layers"],
                     horizon=args.horizon, lr=args.ac_lr, amp=amp).to(device)
    model_opt = torch.optim.Adam(model.parameters(), lr=args.model_lr, eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    buffer = ReplayBuffer()
    agent = Agent(model, ac, env.action_dim, device, plan_cfg_from(args, args.task), env.max_decisions, amp=amp)
    state = {"episode": 0, "updates": 0, "policy_steps": 0, "credit": 0.0, "train_hours": 0.0}

    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); ac.load_state_dict(ck["ac"]); model_opt.load_state_dict(ck["model_opt"])
        ac.actor_opt.load_state_dict(ck["actor_opt"]); ac.critic_opt.load_state_dict(ck["critic_opt"])
        buffer.episodes = unpack_episodes(ck["buffer"]); state = ck["state"]
        if "scalers" in ck:  # checkpoints written before the fp16 change have no scaler state
            scaler.load_state_dict(ck["scalers"]["model"])
            ac.actor_scaler.load_state_dict(ck["scalers"]["actor"]); ac.critic_scaler.load_state_dict(ck["scalers"]["critic"])
        # RNG states must be CPU ByteTensors; map_location=cuda above moved them to the GPU
        random.setstate(ck["py_rng"]); np.random.set_state(ck["np_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu().to(torch.uint8))
        if ck["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in ck["cuda_rng"]])
        rng = np.random.default_rng(args.seed + 1000 * state["episode"])
        print(f"resumed at episode {state['episode']} ({buffer.num_steps} buffer steps), precision {args.precision}")
        del ck

    log_path = os.path.join(args.outdir, "log.csv")
    fields = ["episode", "env_steps", "updates", "train_return", "eval_return", "eval_iqm", "eval_return_plan",
              "plan_ms", "img_loss", "rew_loss", "kl", "actor_loss", "critic_loss", "imag_return", "entropy",
              "update_ms", "train_hours"]
    old_rows = None
    if os.path.exists(log_path):  # a log from an older version (other columns) is rewritten with the new header
        with open(log_path, newline="") as f:
            r = csv.DictReader(f)
            if r.fieldnames != fields:
                old_rows = list(r)
    if not os.path.exists(log_path) or old_rows is not None:
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fields, restval="", extrasaction="ignore")
            w.writeheader()
            w.writerows(old_rows or [])
    with open(os.path.join(args.outdir, "config.txt"), "a") as f:
        f.write(f"{vars(args)} torch={torch.__version__} device={device} "
                f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}\n")

    ckpt_path = os.path.join(args.outdir, "ckpt.pt")
    session_start = last_ckpt = time.time()
    updates_per_step = args.train_ratio / (args.batch * args.chunk)
    total_episodes = args.steps // (env.max_decisions * env.action_repeat)
    snapshots = {int(total_episodes * q) for q in (0.25, 0.5, 0.75)}
    logs, update_times = [], []

    def train_step():
        """Called after every policy step: DreamerV3 train ratio -> fractional updates per step."""
        state["policy_steps"] += 1
        state["credit"] += updates_per_step
        while state["credit"] >= 1:
            state["credit"] -= 1
            t0 = time.perf_counter()
            batch = to_torch(buffer.sample(args.batch, args.chunk, rng), device)
            model.train()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss, l, (h, s) = model.loss(batch)
            model_opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(model_opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1000.0)
            scaler.step(model_opt)
            scaler.update()
            h, s = h.float(), s.float()
            l.update(ac.update(model, h, s))
            model.eval()
            logs.append(l); update_times.append(time.perf_counter() - t0)
            state["updates"] += 1

    while state["episode"] < args.seed_episodes:
        ep, info = episode(env, rng=rng)
        buffer.add(ep); state["episode"] += 1
        print(f"seed episode {state['episode']} return {info['return']:.1f}", flush=True)
        rpath = os.path.join(args.outdir, "random_returns.csv")  # random-action baseline
        new = not os.path.exists(rpath)
        with open(rpath, "a") as f:
            if new:
                f.write("episode,return\n")
            f.write(f"{state['episode']},{info['return']}\n")

    while state["episode"] < total_episodes:
        t_start = time.time()
        logs.clear(); update_times.clear()
        ep, info = episode(env, agent, mode="policy", explore=True, on_step=train_step)
        buffer.add(ep); state["episode"] += 1

        eval_ret, eval_iqm, eval_plan, plan_ms = "", "", "", ""
        last = state["episode"] == total_episodes
        if state["episode"] % args.eval_every == 0 or last:
            rets = [episode(eval_env, agent, mode="policy")[1]["return"] for _ in range(args.eval_episodes)]
            eval_ret, eval_iqm = float(np.mean(rets)), iqm(rets)
            if args.plan_eval_episodes and (state["episode"] % args.plan_eval_every == 0 or last):
                pe = [episode(eval_env, agent, mode="plan")[1] for _ in range(args.plan_eval_episodes)]
                eval_plan = float(np.mean([p["return"] for p in pe])); plan_ms = float(np.mean([p["act_ms"] for p in pe]))
        state["train_hours"] += (time.time() - t_start) / 3600
        mean = lambda k: float(np.mean([l[k] for l in logs])) if logs else ""
        row = {"episode": state["episode"], "env_steps": buffer.num_steps * env.action_repeat,
               "updates": state["updates"], "train_return": info["return"], "eval_return": eval_ret, "eval_iqm": eval_iqm,
               "eval_return_plan": eval_plan, "plan_ms": plan_ms,
               **{k: mean(k) for k in ("img_loss", "rew_loss", "kl", "actor_loss", "critic_loss",
                                       "imag_return", "entropy")},
               "update_ms": 1000 * float(np.mean(update_times)) if update_times else "",
               "train_hours": state["train_hours"]}
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fields).writerow(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

        # weight snapshots at 25/50/75/100% of training, used for the counterfactual study (RQ1)
        if state["episode"] in snapshots:
            save_weights(os.path.join(args.outdir, f"model_ep{state['episode']}.pt"), model, ac, args)
        if time.time() - last_ckpt > 60 * args.ckpt_minutes:
            save_ckpt(ckpt_path, model, ac, model_opt, buffer, state, scaler); last_ckpt = time.time()
        if time.time() - session_start > 3600 * args.max_hours:
            print("session time limit reached, saving and exiting")
            break

    save_ckpt(ckpt_path, model, ac, model_opt, buffer, state, scaler)
    save_weights(os.path.join(args.outdir, f"model_ep{state['episode']}.pt"), model, ac, args)
    print("done", state)


if __name__ == "__main__":
    main()
