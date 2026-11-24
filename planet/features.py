"""Gate features computed after k0 CEM iterations (guideline §3.3)."""
import torch

RSSM_FEATURES = ["kl", "ret_std", "prior_std"]                              # ours: model uncertainty
PLANNER_FEATURES = ["first_action_shift", "elite_first_std", "elite_gain"]  # SCR-style baseline
CONTEXT_FEATURES = ["ret_mean"]
ALL_FEATURES = RSSM_FEATURES + PLANNER_FEATURES + CONTEXT_FEATURES


@torch.no_grad()
def rssm_features(model, h, s, mean_plan, n_samples=16):
    """Spread of predicted return over stochastic latent rollouts of the current mean plan."""
    hN, sN = h.expand(n_samples, -1), s.expand(n_samples, -1)
    total = torch.zeros(n_samples, device=h.device)
    prior_std = []
    for t in range(mean_plan.shape[0]):
        a = mean_plan[t].expand(n_samples, -1)
        hN, sN, _, ps = model.rssm.img_step(hN, sN, a)
        total += model.reward(hN, sN)
        prior_std.append(ps.mean())
    return {"ret_std": total.std().item(), "ret_mean": total.mean().item(),
            "prior_std": torch.stack(prior_std).mean().item()}


def planner_features(stats):
    last = stats[-1]
    return {"first_action_shift": last["first_action_shift"],
            "elite_first_std": last["elite_first_std"],
            "elite_gain": last["elite_return"] - stats[0]["elite_return"]}


def compute_features(model, h, s, kl, stats, mean_plan):
    f = {"kl": kl}
    f.update(rssm_features(model, h, s, mean_plan))
    f.update(planner_features(stats))
    return f
