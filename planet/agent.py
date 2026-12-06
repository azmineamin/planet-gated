"""Acting: filter the belief with each new image, then act with the Dreamer policy or plan with iCEM.

Block-level gating: with block=B > 1 a gate decides once at the first step of every block of B consecutive
control steps (t = 0, B, 2B, ...) and the chosen budget is used for the whole block. Budget 0 = the Dreamer actor
for the whole block (no iCEM at all), so iCEM only runs in the blocks the gate pays for. The decision step itself
runs k0 iCEM iterations to compute the gate features; if the gate picks budget 0 that work is discarded (the actor
acts and the planner's warm start is restored), so a block with budget k is identical to fixed-k acting.

Inference runs under float16 autocast on CUDA (amp=True); the belief (h, s) is kept in float32."""
import numpy as np
import torch

from .icem import ICEM
from .models import preprocess


class Agent:
    def __init__(self, model, ac, action_dim, device, plan_cfg, episode_len=500, amp=None):
        self.model, self.ac, self.action_dim, self.device = model, ac, action_dim, device
        self.dev_type = torch.device(device).type
        self.amp = (self.dev_type == "cuda") if amp is None else amp
        self.planner = ICEM(model, ac, action_dim, **plan_cfg)
        self.episode_len = episode_len
        self.reset()

    def reset(self):
        self.h, self.s = self.model.rssm.init_state(1, self.device)
        self.prev_a = torch.zeros(1, self.action_dim, device=self.device)
        self.t = 0
        self.block_budget = None
        self.planner.reset()

    # belief + planner warm start, for counterfactual branching
    def snapshot(self):
        return self.h.clone(), self.s.clone(), self.prev_a.clone(), self.t, self.planner.state(), self.block_budget

    def restore(self, snap):
        h, s, a, self.t, pst, self.block_budget = snap
        self.h, self.s, self.prev_a = h.clone(), s.clone(), a.clone()
        self.planner.set_state(pst)

    @torch.no_grad()
    def observe(self, obs_uint8):
        with self._fp16():
            embed = self.model.encoder(preprocess(torch.as_tensor(obs_uint8, device=self.device)[None]))
            h, s, prior, post = self.model.rssm.obs_step(self.h, self.s, self.prev_a, embed)
        self.h, self.s = h.float(), s.float()
        return self.model.rssm.kl(post.float(), prior.float()).item()

    def _fp16(self):
        return torch.autocast(device_type=self.dev_type, dtype=torch.float16, enabled=self.amp)

    def _policy(self, feat, explore):
        return self.ac.actor.sample(feat)[0][0] if explore else self.ac.actor.mode(feat)[0]

    @torch.no_grad()
    def act(self, obs_uint8, mode="plan", explore=False, gate=None, iterations=None, block=1):
        """mode: 'plan' (iCEM with `iterations`, optionally gated) or 'policy' (Dreamer actor).
        iterations=0 is the same as mode='policy'. block > 1 with a gate: block-level decisions (see top)."""
        kl = self.observe(obs_uint8)
        feat = torch.cat([self.h, self.s], -1)
        info = {"kl": kl, "iterations": 0, "cem": [], "plan": None, "decision": None}
        with self._fp16():
            if gate is not None and block > 1:
                if self.t % block == 0 or self.block_budget is None:    # decide once for the whole block
                    pst = self.planner.state()
                    gate.set_context(self.model, self.ac, self.h, self.s, kl, self.t / self.episode_len)
                    a, stats, plan = self.planner.plan(self.h, self.s, iterations=gate.kmax, gate=gate)
                    self.block_budget = gate.target
                    info.update(iterations=len(stats), cem=stats, plan=plan, decision=gate.target)
                    if self.block_budget == 0:
                        self.planner.set_state(pst)
                        a = self._policy(feat, explore)
                elif self.block_budget == 0:
                    a = self._policy(feat, explore)
                else:
                    a, stats, plan = self.planner.plan(self.h, self.s, iterations=self.block_budget)
                    info.update(iterations=len(stats), cem=stats, plan=plan)
            elif mode == "policy" or iterations == 0:
                a = self._policy(feat, explore)
            else:
                if gate is not None:
                    gate.set_context(self.model, self.ac, self.h, self.s, kl, self.t / self.episode_len)
                a, stats, plan = self.planner.plan(self.h, self.s, iterations=iterations, gate=gate)
                info.update(iterations=len(stats), cem=stats, plan=plan)
        a = a.float().clamp(-1, 1)
        self.prev_a = a[None]
        self.t += 1
        return a.cpu().numpy(), info


def random_action(action_dim, rng):
    return rng.uniform(-1, 1, action_dim).astype(np.float32)
