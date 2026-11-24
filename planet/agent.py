"""Acting: filter the belief with each new image, then plan with CEM."""
import numpy as np
import torch

from .cem import cem_plan
from .models import preprocess


class Agent:
    def __init__(self, model, action_dim, device, plan_cfg):
        self.model, self.action_dim, self.device, self.plan_cfg = model, action_dim, device, plan_cfg
        self.reset()

    def reset(self):
        self.h, self.s = self.model.rssm.init_state(1, self.device)
        self.prev_a = torch.zeros(1, self.action_dim, device=self.device)

    # belief snapshot for counterfactual branching
    def snapshot(self):
        return self.h.clone(), self.s.clone(), self.prev_a.clone()

    def restore(self, snap):
        self.h, self.s, self.prev_a = (x.clone() for x in snap)

    @torch.no_grad()
    def act(self, obs_uint8, explore_noise=0.0, gate=None, **plan_overrides):
        obs = preprocess(torch.as_tensor(obs_uint8, device=self.device)[None], noise=False)
        embed = self.model.encoder(obs)
        self.h, self.s, (pm, ps), (qm, qs) = self.model.rssm.obs_step(self.h, self.s, self.prev_a, embed)
        kl = self.model.rssm.divergence(pm, ps, qm, qs).item()
        if gate is not None:
            gate.set_context(self.model, self.h, self.s, kl)
        cfg = {**self.plan_cfg, **plan_overrides}
        a, stats, plan = cem_plan(self.model, self.h, self.s, self.action_dim, gate=gate, **cfg)
        if explore_noise > 0:
            a = a + explore_noise * torch.randn_like(a)
        a = a.clamp(-1, 1)
        self.prev_a = a[None]
        return a.cpu().numpy(), {"kl": kl, "iterations": len(stats), "cem": stats, "plan": plan}


def random_action(action_dim, rng):
    return rng.uniform(-1, 1, action_dim).astype(np.float32)
