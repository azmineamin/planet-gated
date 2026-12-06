"""DreamerV3-style world model (Hafner et al., 2023, arXiv 2301.04104).

Replaces the original PlaNet Gaussian RSSM (still available in git history, commit 5396135).
What comes from which paper:
  - DreamerV2 (Hafner et al., ICLR 2021, arXiv 2010.02193): discrete latents (32 categoricals x 32 classes)
    with straight-through gradients.
  - DreamerV3: 1% uniform mix ("unimix") on every categorical; LayerNorm + SiLU everywhere; KL split into a
    dynamics loss (beta_dyn = 1) and a representation loss (beta_rep = 0.1), each clipped below at 1 nat
    (free bits, applied per time step after summing over latents); reward predicted with a symlog two-hot
    head over 255 bins in [-20, 20] (symlog space) whose output layer is zero-initialised.
  - DMC has no terminal states inside an episode, so the continue predictor is omitted.

Model size "S" follows the small DreamerV3 size of the 2023 arXiv version (GRU 512, CNN depth 32, MLP 512 x 2,
32 x 32 latents); "XS" is for CPU smoke tests. Training and acting run in float16 autocast on CUDA (see
scripts/train.py); softmax, KL and losses stay in float32.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {
    "XS": dict(deter=256, hidden=256, stoch=32, classes=32, depth=16, units=256, layers=1),
    "S": dict(deter=512, hidden=512, stoch=32, classes=32, depth=32, units=512, layers=2),
}


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def preprocess(obs_uint8):
    """uint8 (..., H, W, 3) -> float (..., 3, H, W) in [-0.5, 0.5] (Dreamer convention, no bit quantisation)."""
    return (obs_uint8.float() / 255.0 - 0.5).movedim(-1, -3)


def mlp(inp, out, units, layers, zero_out=False):
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, units, bias=False), nn.LayerNorm(units), nn.SiLU()]
        d = units
    last = nn.Linear(d, out)
    if zero_out:
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
    return nn.Sequential(*mods, last)


class ChanNorm(nn.Module):
    """LayerNorm over channels of a (N, C, H, W) tensor."""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class TwoHotHead(nn.Module):
    """MLP producing logits over 255 bins spaced uniformly in symlog space (DreamerV3 reward/critic head)."""

    def __init__(self, inp, units, layers, bins=255, low=-20.0, high=20.0):
        super().__init__()
        self.net = mlp(inp, bins, units, layers, zero_out=True)
        self.register_buffer("bins", torch.linspace(low, high, bins))

    def forward(self, x):
        return self.net(x)

    def mean(self, logits):
        return symexp((logits.softmax(-1) * self.bins).sum(-1))

    def twohot(self, y):
        x = symlog(y).clamp(self.bins[0], self.bins[-1]).contiguous()
        n = len(self.bins)
        above = torch.searchsorted(self.bins, x).clamp(1, n - 1)
        below = above - 1
        lo, hi = self.bins[below], self.bins[above]
        w_hi = ((x - lo) / (hi - lo)).clamp(0, 1)
        out = torch.zeros(*x.shape, n, device=x.device)
        out.scatter_(-1, below[..., None], (1 - w_hi)[..., None])
        out.scatter_add_(-1, above[..., None], w_hi[..., None])
        return out

    def loss(self, logits, target):
        return -(self.twohot(target) * logits.log_softmax(-1)).sum(-1)


class Encoder(nn.Module):
    def __init__(self, depth):
        super().__init__()
        layers, c_in = [], 3
        for m in (1, 2, 4, 8):  # 64 -> 32 -> 16 -> 8 -> 4
            layers += [nn.Conv2d(c_in, depth * m, 4, 2, 1, bias=False), ChanNorm(depth * m), nn.SiLU()]
            c_in = depth * m
        self.net = nn.Sequential(*layers)
        self.out_dim = depth * 8 * 4 * 4

    def forward(self, x):  # (N, 3, 64, 64)
        return self.net(x).flatten(1)


class Decoder(nn.Module):
    def __init__(self, feat_dim, depth):
        super().__init__()
        self.depth = depth
        self.fc = nn.Linear(feat_dim, depth * 8 * 4 * 4)
        layers = []
        for m_in, m_out in ((8, 4), (4, 2), (2, 1)):  # 4 -> 8 -> 16 -> 32
            layers += [nn.ConvTranspose2d(depth * m_in, depth * m_out, 4, 2, 1, bias=False),
                       ChanNorm(depth * m_out), nn.SiLU()]
        layers += [nn.ConvTranspose2d(depth, 3, 4, 2, 1)]  # 32 -> 64
        self.net = nn.Sequential(*layers)

    def forward(self, feat):  # (N, feat_dim) -> (N, 3, 64, 64)
        return self.net(self.fc(feat).view(-1, self.depth * 8, 4, 4))


class RSSM(nn.Module):
    """Discrete-latent RSSM. stochastic=False is the deterministic control variant for RQ2: the latent is the
    class-probability vector itself (no sampling), so imagined rollouts have no sample spread."""

    def __init__(self, action_dim, embed_dim, deter, hidden, stoch, classes, unimix=0.01, stochastic=True, **_):
        super().__init__()
        self.deter, self.stoch, self.classes, self.unimix, self.stochastic = deter, stoch, classes, unimix, stochastic
        self.stoch_dim = stoch * classes
        self.img_in = nn.Sequential(nn.Linear(self.stoch_dim + action_dim, hidden, bias=False),
                                    nn.LayerNorm(hidden), nn.SiLU())
        self.gru = nn.GRUCell(hidden, deter)
        self.prior_net = mlp(deter, self.stoch_dim, hidden, 1)
        self.post_net = mlp(deter + embed_dim, self.stoch_dim, hidden, 1)

    @property
    def feat_dim(self):
        return self.deter + self.stoch_dim

    def init_state(self, batch, device):
        return (torch.zeros(batch, self.deter, device=device),
                torch.zeros(batch, self.stoch_dim, device=device))

    def _probs(self, logits):
        probs = logits.view(*logits.shape[:-1], self.stoch, self.classes).softmax(-1)
        return (1 - self.unimix) * probs + self.unimix / self.classes

    def _sample(self, probs):
        if not self.stochastic:
            return probs.flatten(-2)
        idx = torch.multinomial(probs.reshape(-1, self.classes), 1)
        onehot = F.one_hot(idx.squeeze(-1), self.classes).float().view_as(probs)
        return (onehot + probs - probs.detach()).flatten(-2)  # straight-through gradients

    def img_step(self, h, s, a):
        """Prior (open-loop) step used for imagination and planning -> h, s, prior_probs."""
        h = self.gru(self.img_in(torch.cat([s, a], -1)), h)
        prior = self._probs(self.prior_net(h))
        return h, self._sample(prior), prior

    def obs_step(self, h, s, a, embed):
        """Posterior (filtering) step -> h, s, prior_probs, post_probs."""
        h = self.gru(self.img_in(torch.cat([s, a], -1)), h)
        prior = self._probs(self.prior_net(h))
        post = self._probs(self.post_net(torch.cat([h, embed], -1)))
        return h, self._sample(post), prior, post

    def observe(self, embeds, actions, h, s):
        """embeds (L,B,E), actions (L,B,A) -> dict of (L,B,...) tensors."""
        out = {k: [] for k in ("h", "s", "prior", "post")}
        for t in range(embeds.shape[0]):
            h, s, prior, post = self.obs_step(h, s, actions[t], embeds[t])
            for k, v in zip(out, (h, s, prior, post)):
                out[k].append(v)
        return {k: torch.stack(v) for k, v in out.items()}

    @staticmethod
    def kl(post, prior):
        """KL(post || prior) per step, summed over the latent categoricals. Also the gate's RSSM signal."""
        return (post * (post.log() - prior.log())).sum((-2, -1))

    @staticmethod
    def entropy(probs):
        return -(probs * probs.log()).sum((-2, -1))


class WorldModel(nn.Module):
    def __init__(self, action_dim, stochastic=True, size="S"):
        super().__init__()
        cfg = SIZES[size]
        self.size = size
        self.encoder = Encoder(cfg["depth"])
        self.rssm = RSSM(action_dim, self.encoder.out_dim, stochastic=stochastic, **cfg)
        self.decoder = Decoder(self.rssm.feat_dim, cfg["depth"])
        self.reward_head = TwoHotHead(self.rssm.feat_dim, cfg["units"], cfg["layers"])

    def reward(self, h, s):
        return self.reward_head.mean(self.reward_head(torch.cat([h, s], -1)))

    def loss(self, batch, free_nats=1.0, dyn_scale=1.0, rep_scale=0.1):
        obs = preprocess(batch["obs"])  # (L,B,3,64,64)
        L, B = obs.shape[:2]
        embeds = self.encoder(obs.flatten(0, 1)).view(L, B, -1)
        h, s = self.rssm.init_state(B, obs.device)
        o = self.rssm.observe(embeds, batch["action"], h, s)
        feat = torch.cat([o["h"], o["s"]], -1)
        recon = self.decoder(feat.flatten(0, 1)).view_as(obs)
        img_loss = 0.5 * ((recon - obs) ** 2).sum((2, 3, 4)).mean()
        # reward[0] of a window belongs to an action taken before the window started -> skip it
        rew_loss = self.reward_head.loss(self.reward_head(feat[1:]), batch["reward"][1:]).mean()
        kl_dyn = self.rssm.kl(o["post"].detach(), o["prior"])
        kl_rep = self.rssm.kl(o["post"], o["prior"].detach())
        dyn_loss = kl_dyn.clamp(min=free_nats).mean()
        rep_loss = kl_rep.clamp(min=free_nats).mean()
        total = img_loss + rew_loss + dyn_scale * dyn_loss + rep_scale * rep_loss
        logs = {"img_loss": img_loss.item(), "rew_loss": rew_loss.item(), "kl": kl_dyn.mean().item()}
        return total, logs, (o["h"].detach(), o["s"].detach())
