"""Gates choose how many iCEM iterations to spend at a step, deciding once after k0 iterations.

Binary-exit gates (the original design, kept as baselines): stop at k0 or continue to kmax.
  - RuleGate:     label-free, continue if the RSSM return spread >= tau.
  - LogisticGate: logistic regression on a binary label "kmax beats k0 by more than the CEM noise".

Graded rating gate (mentor feedback: replace the binary exit with a rating over all budgets):
  - RatingGate: ridge regressions predict, for every budget k in the grid, the value of computation
    VOC_k = R_k - R_k0 (continuous counterfactual return gain). The gate picks
        k* = argmax_k  VOC_k_hat - lambda * (k - k0)
    i.e. one universal exchange rate lambda (return per extra iteration) for every state, instead of a
    yes/no threshold. Sweeping lambda traces the whole return-vs-compute curve with a single model.

Block-level use (Agent.act with block=B): the decision is made once per block of B steps and also covers
budget 0 (the actor alone for the whole block). Binary gates then choose between `low` (0 = actor) and kmax,
i.e. "run iCEM in this block or not"; the rating gate's budget list includes 0.

cem/icem calls gate(stats, mean, std) after every iteration; returning True stops the search.
"""
import json

import numpy as np

from .features import compute_features


class Gate:
    k0, kmax, low = 1, 6, None

    @property
    def low_budget(self):
        return self.k0 if self.low is None else self.low

    def set_context(self, model, ac, h, s, kl, t_frac):
        self.model, self.ac, self.h, self.s, self.kl, self.t_frac = model, ac, h, s, kl, t_frac
        self.target = None

    def choose_budget(self, feats):
        raise NotImplementedError

    def __call__(self, stats, mean, std):
        if len(stats) == self.k0:
            feats = compute_features(self.model, self.ac, self.h, self.s, self.kl, stats, mean, self.t_frac)
            self.last_features = feats
            self.target = self.choose_budget(feats)
        return self.target is not None and len(stats) >= self.target


class RuleGate(Gate):
    def __init__(self, tau, k0=1, kmax=6, low=None):
        self.tau, self.k0, self.kmax, self.low = tau, k0, kmax, low

    def choose_budget(self, f):
        return self.kmax if f["ret_std"] >= self.tau else self.low_budget


class LogisticGate(Gate):
    def __init__(self, names, mean, scale, coef, intercept, threshold, k0=1, kmax=6, low=None):
        self.names, self.k0, self.kmax, self.low = names, k0, kmax, low
        self.mean, self.scale = np.array(mean), np.array(scale)
        self.coef, self.intercept, self.threshold = np.array(coef), intercept, threshold

    def prob(self, f):
        x = (np.array([f[n] for n in self.names]) - self.mean) / self.scale
        return 1 / (1 + np.exp(-(x @ self.coef + self.intercept)))

    def choose_budget(self, f):
        return self.kmax if self.prob(f) >= self.threshold else self.low_budget


class RatingGate(Gate):
    """budgets: the candidate budgets (may include 0 = actor). k0: the reference budget (VOC = 0), default
    budgets[0]. coef[j], intercept[j] predict VOC for the j-th budget other than k0, in list order."""

    def __init__(self, names, mean, scale, budgets, coef, intercept, lam, y_scale=1.0, k0=None):
        self.names, self.budgets, self.lam = names, list(budgets), lam
        self.k0 = self.budgets[0] if k0 is None else k0
        self.kmax = max(self.budgets)
        self.mean, self.scale = np.array(mean), np.array(scale)
        self.coef, self.intercept, self.y_scale = np.array(coef), np.array(intercept), y_scale

    def predict_voc(self, f):
        x = (np.array([f[n] for n in self.names]) - self.mean) / self.scale
        out = np.zeros(len(self.budgets))
        out[[j for j, k in enumerate(self.budgets) if k != self.k0]] = (self.coef @ x + self.intercept) * self.y_scale
        return out

    def choose_budget(self, f):
        utility = self.predict_voc(f) - self.lam * (np.array(self.budgets) - self.k0)
        return int(self.budgets[int(np.argmax(utility))])


def load_gates(path):
    """JSON written by analyze_gates.py -> dict name -> Gate."""
    cfg = json.load(open(path))
    k0, kmax, low = cfg["k0"], cfg["kmax"], cfg.get("low")
    gates = {"rule": RuleGate(cfg["rule_tau"], k0, kmax, low)}
    for name, g in cfg.get("logistic", {}).items():
        gates[name] = LogisticGate(k0=k0, kmax=kmax, low=low, **g)
    for name, g in cfg.get("rating", {}).items():
        gates[name] = RatingGate(**g)
    return gates
