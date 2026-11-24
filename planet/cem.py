"""CEM planner in latent space. Records per-iteration statistics for the gate (RQ2/RQ3)."""
import torch


@torch.no_grad()
def imagine_returns(model, h, s, actions):
    """h (N,D), s (N,S), actions (N,H,A) -> predicted H-step return (N,)."""
    total = torch.zeros(actions.shape[0], device=actions.device)
    for t in range(actions.shape[1]):
        h, s, _, _ = model.rssm.img_step(h, s, actions[:, t])
        total += model.reward(h, s)
    return total


@torch.no_grad()
def cem_plan(model, h, s, action_dim, horizon=12, iterations=10, candidates=1000, top_k=100,
             gate=None, min_iterations=1):
    """h, s: (1, D) / (1, S) current belief.

    gate: optional callable(stats_list, mean, std) -> True to stop early. Called after each
          iteration >= min_iterations. Returns (first_action, stats_list, mean_plan).
    """
    dev = h.device
    mean = torch.zeros(horizon, action_dim, device=dev)
    std = torch.ones(horizon, action_dim, device=dev)
    hN, sN = h.expand(candidates, -1), s.expand(candidates, -1)
    stats = []
    for i in range(iterations):
        acts = (mean + std * torch.randn(candidates, horizon, action_dim, device=dev)).clamp(-1, 1)
        returns = imagine_returns(model, hN, sN, acts)
        top_ret, top_idx = returns.topk(top_k)
        elites = acts[top_idx]
        new_mean, new_std = elites.mean(0), elites.std(0, unbiased=False)
        stats.append({
            "iter": i + 1,
            "elite_return": top_ret.mean().item(),
            "first_action_shift": (new_mean[0] - mean[0]).norm().item(),
            "elite_first_std": new_std[0].mean().item(),
        })
        mean, std = new_mean, new_std
        if gate is not None and i + 1 >= min_iterations and gate(stats, mean, std):
            break
    return mean[0], stats, mean
