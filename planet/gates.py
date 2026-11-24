"""Gates decide once, after k0 CEM iterations, whether to stop or continue to the full budget.

cem_plan calls gate(stats, mean, std) after every iteration; returning True stops the search.
"""
import json

import numpy as np

from .features import compute_features


class Gate:
    k0 = 2

    def set_context(self, model, h, s, kl):
        self.model, self.h, self.s, self.kl = model, h, s, kl

    def continue_search(self, feats):
        raise NotImplementedError

    def __call__(self, stats, mean, std):
        if len(stats) != self.k0:
            return False  # only decide at k0; after that run to the full budget
        feats = compute_features(self.model, self.h, self.s, self.kl, stats, mean)
        self.last_features = feats
        return not self.continue_search(feats)


class RuleGate(Gate):
    """Label-free: continue only if the RSSM's return spread is high."""

    def __init__(self, tau, k0=2):
        self.tau, self.k0 = tau, k0

    def continue_search(self, f):
        return f["ret_std"] >= self.tau


class LogisticGate(Gate):
    """Logistic regression fitted offline on counterfactual labels (scripts/analyze_gates.py)."""

    def __init__(self, names, mean, scale, coef, intercept, threshold, k0=2):
        self.names, self.k0 = names, k0
        self.mean, self.scale = np.array(mean), np.array(scale)
        self.coef, self.intercept, self.threshold = np.array(coef), intercept, threshold

    def prob(self, f):
        x = (np.array([f[n] for n in self.names]) - self.mean) / self.scale
        return 1 / (1 + np.exp(-(x @ self.coef + self.intercept)))

    def continue_search(self, f):
        return self.prob(f) >= self.threshold


def load_gates(path):
    """JSON written by analyze_gates.py -> dict name -> Gate."""
    cfg = json.load(open(path))
    gates = {"rule": RuleGate(cfg["rule_tau"], cfg["k0"])}
    for name, g in cfg["logistic"].items():
        gates[name] = LogisticGate(k0=cfg["k0"], **g)
    return gates
