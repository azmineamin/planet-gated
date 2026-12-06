"""Actor-critic learned in imagination, following DreamerV3 (arXiv 2301.04104) unless noted.

From DreamerV3: imagination horizon 15, discount 0.997, lambda 0.95, symlog two-hot critic (255 bins) with
zero-initialised output, slow critic (EMA rate 0.02) used as a regulariser and for bootstrapping, returns
normalised by an EMA (decay 0.99) of the 5th-95th percentile range, divided by max(1, S), entropy scale 3e-4,
actor/critic Adam lr 3e-5, eps 1e-5, gradient clip 100.

Deviation (documented): for continuous actions the actor is trained by backpropagating through the learned
dynamics (DreamerV2's choice for continuous control, rho = 0) with a tanh-squashed Normal, instead of
DreamerV3's REINFORCE estimator. Dynamics gradients learn faster at our small step budgets.

Mixed precision: with amp=True the imagination rollout and the critic run under float16 autocast, and each
optimiser has its own dynamic loss scaler (gradients are unscaled before clipping). Softmax, log-softmax,
two-hot targets, returns and losses stay in float32 (autocast keeps these ops in float32; returns are cast).
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from .models import TwoHotHead, mlp


class Actor(nn.Module):
    def __init__(self, feat_dim, action_dim, units, layers, min_std=0.1, max_std=1.0):
        super().__init__()
        self.net = mlp(feat_dim, 2 * action_dim, units, layers)
        self.min_std, self.max_std = min_std, max_std

    def dist(self, feat):
        mean, std = self.net(feat).float().chunk(2, -1)  # float32 even under fp16 autocast
        std = (self.max_std - self.min_std) * torch.sigmoid(std + 2.0) + self.min_std
        return Normal(mean, std)

    def sample(self, feat):
        """Reparameterised tanh-Normal sample and a single-sample entropy estimate."""
        d = self.dist(feat)
        u = d.rsample()
        a = torch.tanh(u)
        logp = (d.log_prob(u) - torch.log(1 - a.pow(2) + 1e-6)).sum(-1)
        return a, -logp

    def mode(self, feat):
        return torch.tanh(self.dist(feat).mean)


class ActorCritic(nn.Module):
    def __init__(self, feat_dim, action_dim, units, layers, horizon=15, gamma=0.997, lam=0.95,
                 ent_scale=3e-4, slow_rate=0.02, slow_reg=1.0, lr=3e-5, amp=False):
        super().__init__()
        self.actor = Actor(feat_dim, action_dim, units, layers)
        self.critic = TwoHotHead(feat_dim, units, layers)
        self.slow_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.horizon, self.gamma, self.lam = horizon, gamma, lam
        self.ent_scale, self.slow_rate, self.slow_reg = ent_scale, slow_rate, slow_reg
        self.register_buffer("ret_scale", torch.ones(()))
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)
        self.amp = amp
        self.actor_scaler = torch.amp.GradScaler("cuda", enabled=amp)
        self.critic_scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def value(self, feat, slow=False):
        head = self.slow_critic if slow else self.critic
        return head.mean(head(feat))

    def lambda_returns(self, rewards, values):
        """rewards (H,N) for steps 1..H, values (H+1,N) for states 0..H -> returns (H,N) for states 0..H-1."""
        ret, out = values[-1], []
        for t in reversed(range(rewards.shape[0])):
            ret = rewards[t] + self.gamma * ((1 - self.lam) * values[t + 1] + self.lam * ret)
            out.append(ret)
        return torch.stack(out[::-1])

    def update(self, model, h, s):
        """h, s: posterior states from the world-model batch (any leading shape), used as imagination starts."""
        h, s = h.reshape(-1, h.shape[-1]).detach(), s.reshape(-1, s.shape[-1]).detach()
        fp16 = dict(device_type=h.device.type, dtype=torch.float16, enabled=self.amp)
        model.requires_grad_(False)
        with torch.autocast(**fp16):
            feats, ents = [torch.cat([h, s], -1)], []
            for _ in range(self.horizon):
                a, ent = self.actor.sample(feats[-1])
                h, s, _ = model.rssm.img_step(h, s, a)
                feats.append(torch.cat([h, s], -1)); ents.append(ent)
            feats, ents = torch.stack(feats), torch.stack(ents).float()   # (H+1,N,F), (H,N)
            rewards = model.reward(feats[1:, :, :model.rssm.deter], feats[1:, :, model.rssm.deter:]).float()
            values = self.value(feats, slow=True).float()
        rets = self.lambda_returns(rewards, values)                 # (H,N), differentiable w.r.t. actions
        model.requires_grad_(True)

        # return normalisation: S = EMA(P95 - P5), divide by max(1, S)
        with torch.no_grad():
            q = torch.quantile(rets.detach().flatten()[:100_000], torch.tensor([0.05, 0.95], device=rets.device))
            self.ret_scale.mul_(0.99).add_(0.01 * (q[1] - q[0]))
        scale = self.ret_scale.clamp(min=1.0)
        actor_loss = -(rets / scale).mean() - self.ent_scale * ents.mean()
        self.actor_opt.zero_grad(set_to_none=True)
        self.actor_scaler.scale(actor_loss).backward()
        self.actor_scaler.unscale_(self.actor_opt)
        nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0)
        self.actor_scaler.step(self.actor_opt)
        self.actor_scaler.update()

        f = feats[:-1].detach()
        with torch.autocast(**fp16):
            logits = self.critic(f).float()
            slow_target = self.value(f, slow=True).float()
        critic_loss = self.critic.loss(logits, rets.detach()).mean()
        critic_loss = critic_loss + self.slow_reg * self.critic.loss(logits, slow_target).mean()
        self.critic_opt.zero_grad(set_to_none=True)
        self.critic_scaler.scale(critic_loss).backward()
        self.critic_scaler.unscale_(self.critic_opt)
        nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0)
        self.critic_scaler.step(self.critic_opt)
        self.critic_scaler.update()
        with torch.no_grad():
            for p, sp in zip(self.critic.parameters(), self.slow_critic.parameters()):
                sp.lerp_(p, self.slow_rate)
        return {"actor_loss": actor_loss.item(), "critic_loss": critic_loss.item(),
                "imag_return": rets.mean().item(), "entropy": ents.mean().item(), "ret_scale": scale.item()}
