"""iCEM planner in latent space (Pinneri et al., "Sample-efficient Cross-Entropy Method for Real-time
Planning", CoRL 2020, arXiv 2008.06389), Algorithm 1. Replaces standard CEM, which (as the paper argues)
throws away the fitted distribution and all elite sets after every step and samples white noise along the
horizon, which produces incoherent action sequences.

iCEM components implemented (paper defaults in brackets):
  - colored noise along the horizon, PSD ~ 1/f^beta, per action dimension [beta per task, Table S6]
  - population decay N_i = max(N * gamma^-i, 2K)                           [gamma = 1.25]
  - keep a fraction of the elite set for the next iteration                 [fraction 0.3]
  - shift a fraction of the last elite set to the next env step, appending a random action
  - warm-start mean = previous mean shifted by one step (last step repeated); std reset to sigma_init
  - add the mean to the samples in the last iteration
  - momentum on the Gaussian fit: mu <- alpha * mu + (1 - alpha) * mu_elite (same for std)  [alpha = 0.1]
  - clip samples to the action bounds; execute the first action of the best sequence seen

Additions for the Dreamer agent (not in iCEM): plan scores add a terminal critic value,
R = sum_t gamma^t r_t + gamma^H V(z_H) (as in TD-MPC / LOOP), and a few actor rollouts join every
iteration's population (as in TD-MPC), so planning never does worse than the learned policy on the model.

Per-iteration statistics are recorded for the gates (RQ2/RQ3).
"""
import math

import torch

# beta from iCEM Table S6 (PlaNet tasks); tasks not listed use 2.0
NOISE_BETA = {"cartpole-swingup": 0.25, "cheetah-run": 0.25, "reacher-easy": 2.5, "walker-walk": 2.5,
              "cup-catch": 2.5, "finger-spin": 2.5}


def colored_noise(beta, n, horizon, action_dim, device):
    """(n, horizon, action_dim) Gaussian noise with power spectrum ~ 1/f^beta along the horizon, unit variance."""
    if beta == 0:
        return torch.randn(n, horizon, action_dim, device=device)
    f = torch.fft.rfftfreq(horizon, device=device)
    f[0] = 1.0 / horizon  # low-frequency cutoff, as in the colorednoise package
    scale = f ** (-beta / 2)
    spec = torch.complex(torch.randn(n, action_dim, len(f), device=device),
                         torch.randn(n, action_dim, len(f), device=device)) * scale
    x = torch.fft.irfft(spec, n=horizon)
    x = x / x.std().clamp(min=1e-6)
    return x.transpose(1, 2)


class ICEM:
    def __init__(self, model, ac, action_dim, horizon=15, iterations=6, population=270, elites=10,
                 keep_frac=0.3, decay=1.25, alpha=0.1, init_std=0.5, beta=2.0, policy_samples=16,
                 gamma=0.997, use_value=True):
        self.model, self.ac, self.action_dim = model, ac, action_dim
        self.horizon, self.iterations, self.population, self.elites = horizon, iterations, population, elites
        self.keep_frac, self.decay, self.alpha, self.init_std, self.beta = keep_frac, decay, alpha, init_std, beta
        self.policy_samples, self.gamma, self.use_value = policy_samples, gamma, use_value
        self.reset()

    # ---- warm-start state (part of the agent snapshot for counterfactual branching) ----
    def reset(self):
        self.prev_mean, self.prev_elites = None, None

    def state(self):
        c = lambda x: None if x is None else x.clone()
        return c(self.prev_mean), c(self.prev_elites)

    def set_state(self, st):
        self.prev_mean, self.prev_elites = (None if x is None else x.clone() for x in st)

    @torch.no_grad()
    def evaluate(self, h, s, actions):
        """h (1,D), s (1,S), actions (N,H,A) -> predicted return (N,)."""
        n = actions.shape[0]
        h, s = h.expand(n, -1), s.expand(n, -1)
        total = torch.zeros(n, device=actions.device)
        disc = 1.0
        for t in range(actions.shape[1]):
            h, s, _ = self.model.rssm.img_step(h, s, actions[:, t])
            total += disc * self.model.reward(h, s)
            disc *= self.gamma
        if self.use_value and self.ac is not None:
            total += disc * self.ac.value(torch.cat([h, s], -1))
        return total

    @torch.no_grad()
    def policy_rollouts(self, h, s, n):
        h, s = h.expand(n, -1), s.expand(n, -1)
        acts = []
        for _ in range(self.horizon):
            a, _ = self.ac.actor.sample(torch.cat([h, s], -1))
            acts.append(a)
            h, s, _ = self.model.rssm.img_step(h, s, a)
        return torch.stack(acts, 1)

    @torch.no_grad()
    def plan(self, h, s, iterations=None, gate=None):
        """h, s: (1, D) / (1, S). gate: optional callable(stats, mean, std) -> True to stop.
        Returns (first_action, stats_list, mean_plan)."""
        iters = iterations or self.iterations
        H, A, K, dev = self.horizon, self.action_dim, self.elites, h.device
        if self.prev_mean is None:
            mean = torch.zeros(H, A, device=dev)
        else:
            mean = torch.cat([self.prev_mean[1:], self.prev_mean[-1:]])
        std = torch.full((H, A), self.init_std, device=dev)
        n_keep = max(1, math.ceil(self.keep_frac * K))
        pol = self.policy_rollouts(h, s, self.policy_samples) if (self.ac is not None and self.policy_samples) else None
        stats, elites = [], None
        best_ret, best_seq = -float("inf"), None
        for i in range(iters):
            n = max(int(self.population * self.decay ** (-i)), 2 * K)
            cand = [(mean + colored_noise(self.beta, n, H, A, dev) * std).clamp(-1, 1)]
            if i == 0 and self.prev_elites is not None:
                shifted = torch.cat([self.prev_elites[:, 1:],
                                     torch.rand(len(self.prev_elites), 1, A, device=dev) * 2 - 1], 1)
                cand.append(shifted)
            elif i > 0:
                cand.append(elites[:n_keep])
            if pol is not None:
                cand.append(pol)
            if i == iters - 1:
                cand.append(mean[None])
            cand = torch.cat(cand)
            returns = self.evaluate(h, s, cand)
            top_ret, top_idx = returns.topk(K)
            elites = cand[top_idx]
            if top_ret[0] > best_ret:
                best_ret, best_seq = top_ret[0].item(), elites[0]
            new_mean, new_std = elites.mean(0), elites.std(0, unbiased=False)
            stats.append({
                "iter": i + 1,
                "elite_return": top_ret.mean().item(),
                "pop_return": returns.mean().item(),
                "first_action_shift": (new_mean[0] - mean[0]).norm().item(),
                "elite_first_std": new_std[0].mean().item(),
                "samples": len(cand),
            })
            mean = self.alpha * mean + (1 - self.alpha) * new_mean
            std = self.alpha * std + (1 - self.alpha) * new_std
            if gate is not None and gate(stats, mean, std):
                break
        self.prev_mean, self.prev_elites = mean, elites[:n_keep]
        return best_seq[0], stats, mean
