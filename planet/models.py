"""PlaNet networks: conv encoder/decoder, RSSM, reward head."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence


def preprocess(obs_uint8, bit_depth=5, noise=True):
    """uint8 (..., H, W, 3) tensor -> float (..., 3, H, W) in [-0.5, 0.5], 5-bit quantized (as in PlaNet)."""
    x = obs_uint8.float()
    x = torch.floor(x / 2 ** (8 - bit_depth)) / 2 ** bit_depth - 0.5
    if noise:
        x = x + torch.rand_like(x) / 2 ** bit_depth
    return x.movedim(-1, -3)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2), nn.ReLU(),
        )
        self.out_dim = 1024

    def forward(self, x):  # (N, 3, 64, 64)
        return self.net(x).flatten(1)


class Decoder(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.fc = nn.Linear(feat_dim, 1024)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(1024, 128, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 6, 2), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 6, 2),
        )

    def forward(self, feat):  # (N, feat_dim) -> (N, 3, 64, 64)
        return self.net(self.fc(feat).view(-1, 1024, 1, 1))


class RewardModel(nn.Module):
    def __init__(self, feat_dim, hidden=200):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, h, s):
        return self.net(torch.cat([h, s], -1)).squeeze(-1)


class RSSM(nn.Module):
    """stochastic=False gives the deterministic-only control variant (no sampling, MSE instead of KL)."""

    def __init__(self, action_dim, embed_dim=1024, deter=200, stoch=30, hidden=200,
                 min_std=0.1, stochastic=True):
        super().__init__()
        self.deter, self.stoch, self.min_std, self.stochastic = deter, stoch, min_std, stochastic
        self.fc_in = nn.Linear(stoch + action_dim, hidden)
        self.gru = nn.GRUCell(hidden, deter)
        self.prior_net = nn.Sequential(nn.Linear(deter, hidden), nn.ELU(), nn.Linear(hidden, 2 * stoch))
        self.post_net = nn.Sequential(nn.Linear(deter + embed_dim, hidden), nn.ELU(), nn.Linear(hidden, 2 * stoch))

    @property
    def feat_dim(self):
        return self.deter + self.stoch

    def init_state(self, batch, device):
        return (torch.zeros(batch, self.deter, device=device),
                torch.zeros(batch, self.stoch, device=device))

    def _stats(self, x):
        mean, std = x.chunk(2, -1)
        return mean, F.softplus(std) + self.min_std

    def _sample(self, mean, std):
        return mean + std * torch.randn_like(std) if self.stochastic else mean

    def _deter_step(self, h, s, a):
        return self.gru(F.elu(self.fc_in(torch.cat([s, a], -1))), h)

    def img_step(self, h, s, a):
        """Prior (open-loop) step used for planning."""
        h = self._deter_step(h, s, a)
        pm, ps = self._stats(self.prior_net(h))
        return h, self._sample(pm, ps), pm, ps

    def obs_step(self, h, s, a, embed):
        """Posterior (filtering) step: uses the current observation embedding."""
        h = self._deter_step(h, s, a)
        pm, ps = self._stats(self.prior_net(h))
        qm, qs = self._stats(self.post_net(torch.cat([h, embed], -1)))
        return h, self._sample(qm, qs), (pm, ps), (qm, qs)

    def observe(self, embeds, actions, h, s):
        """embeds (L,B,E), actions (L,B,A) -> dict of (L,B,...) tensors."""
        out = {k: [] for k in ("h", "s", "pm", "ps", "qm", "qs")}
        for t in range(embeds.shape[0]):
            h, s, (pm, ps), (qm, qs) = self.obs_step(h, s, actions[t], embeds[t])
            for k, v in zip(out, (h, s, pm, ps, qm, qs)):
                out[k].append(v)
        return {k: torch.stack(v) for k, v in out.items()}

    def divergence(self, pm, ps, qm, qs):
        """Per-step KL(posterior || prior), summed over latent dims. Also the gate's RSSM-uncertainty signal."""
        if self.stochastic:
            return kl_divergence(Normal(qm, qs), Normal(pm, ps)).sum(-1)
        return 0.5 * ((qm - pm) ** 2).sum(-1)


class WorldModel(nn.Module):
    def __init__(self, action_dim, stochastic=True):
        super().__init__()
        self.encoder = Encoder()
        self.rssm = RSSM(action_dim, embed_dim=self.encoder.out_dim, stochastic=stochastic)
        self.decoder = Decoder(self.rssm.feat_dim)
        self.reward = RewardModel(self.rssm.feat_dim)

    def loss(self, batch, free_nats=3.0):
        obs = preprocess(batch["obs"])  # (L,B,3,64,64)
        L, B = obs.shape[:2]
        embeds = self.encoder(obs.flatten(0, 1)).view(L, B, -1)
        h, s = self.rssm.init_state(B, obs.device)
        o = self.rssm.observe(embeds, batch["action"], h, s)
        feat = torch.cat([o["h"], o["s"]], -1)
        recon = self.decoder(feat.flatten(0, 1)).view_as(obs)
        img_loss = 0.5 * ((recon - obs) ** 2).sum((2, 3, 4)).mean()
        # reward[0] of a window belongs to an action taken before the window started -> skip it
        rew_loss = 0.5 * ((self.reward(o["h"], o["s"])[1:] - batch["reward"][1:]) ** 2).mean()
        div = self.rssm.divergence(o["pm"], o["ps"], o["qm"], o["qs"])
        kl_loss = div.clamp(min=free_nats).mean()
        total = img_loss + rew_loss + kl_loss
        return total, {"img_loss": img_loss.item(), "rew_loss": rew_loss.item(), "kl": div.mean().item()}
