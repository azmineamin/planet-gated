"""Load a model_ep*.pt written by scripts/train.py into a ready-to-use Agent."""
import torch

from .actor_critic import ActorCritic
from .agent import Agent
from .icem import NOISE_BETA
from .models import SIZES, WorldModel


def load_agent(path, env, device, **plan_overrides):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = WorldModel(env.action_dim, stochastic=not ck["deterministic"], size=ck["size"]).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    cfg = SIZES[ck["size"]]
    ac = ActorCritic(model.rssm.feat_dim, env.action_dim, cfg["units"], cfg["layers"]).to(device)
    ac.load_state_dict(ck["ac"]); ac.eval()
    plan_cfg = dict(horizon=15, iterations=6, population=270, elites=10,
                    beta=NOISE_BETA.get(env.name, 2.0), init_std=1.0 if env.name == "cartpole-swingup" else 0.5)
    plan_cfg.update(plan_overrides)
    return Agent(model, ac, env.action_dim, device, plan_cfg, env.max_decisions), model, ac
