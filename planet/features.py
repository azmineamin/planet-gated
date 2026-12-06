"""Gate features computed after k0 iCEM iterations (guideline section 3.3, adapted to the Dreamer world model)."""
import torch

RSSM_FEATURES = ["kl", "ret_std", "prior_ent"]                              # ours: model uncertainty
PLANNER_FEATURES = ["first_action_shift", "elite_first_std", "elite_gain"]  # SCR-style baseline
CONTEXT_FEATURES = ["ret_mean", "value", "t_frac"]
ALL_FEATURES = RSSM_FEATURES + PLANNER_FEATURES + CONTEXT_FEATURES


@torch.no_grad()
def rssm_features(model, ac, h, s, mean_plan, n_samples=16, gamma=0.997):
    """Spread of the predicted return (rewards + terminal value) over stochastic latent rollouts of the current
    mean plan, and the mean entropy of the prior along it (categorical analogue of PlaNet's prior std)."""
    hN, sN = h.expand(n_samples, -1), s.expand(n_samples, -1)
    total = torch.zeros(n_samples, device=h.device)
    ents, disc = [], 1.0
    for t in range(mean_plan.shape[0]):
        hN, sN, prior = model.rssm.img_step(hN, sN, mean_plan[t].expand(n_samples, -1))
        total += disc * model.reward(hN, sN)
        disc *= gamma
        ents.append(model.rssm.entropy(prior).mean())
    if ac is not None:
        total += disc * ac.value(torch.cat([hN, sN], -1))
    return {"ret_std": total.std().item(), "ret_mean": total.mean().item(),
            "prior_ent": torch.stack(ents).mean().item()}


def planner_features(stats):
    last = stats[-1]
    return {"first_action_shift": last["first_action_shift"],
            "elite_first_std": last["elite_first_std"],
            "elite_gain": last["elite_return"] - stats[0]["pop_return"]}


def compute_features(model, ac, h, s, kl, stats, mean_plan, t_frac):
    f = {"kl": kl, "t_frac": t_frac}
    f.update(rssm_features(model, ac, h, s, mean_plan))
    f.update(planner_features(stats))
    f["value"] = ac.value(torch.cat([h, s], -1)).item() if ac is not None else 0.0
    return f
