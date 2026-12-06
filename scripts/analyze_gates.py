"""Offline analysis of counterfactual data: RQ1 (heterogeneity), RQ2 (prediction quality), RQ3 (Pareto).

Block-level data (counterfactual.py --block B): the gate decides once per block of B steps between all budgets
of the grid, including 0 (the actor for the whole block); the binary baseline chooses "actor" (0) or kmax.
Costs are mean iCEM iterations per control step. Per-step data (block 1, older files): choices are budgets >= k0
and the binary gate chooses k0 or kmax. Confirm online with eval_online.py --block B.

Two gate families are compared:
  - binary exit (old design, baseline): stop at k0 or go to kmax, from a binary label;
  - graded rating (new): predict the value of computation VOC_k = R_k - R_k0 for every budget (ridge
    regression on the continuous counterfactual returns), pick argmax_k VOC_k_hat - lambda * (k - k0).
Validation is leave-one-episode-out, so a single seed is enough to run it.

  python scripts/analyze_gates.py --files "cf/cartpole-swingup_s*_ep250.npz" --outdir results/cartpole \
      --gate-json results/cartpole/gates.json
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from planet.features import ALL_FEATURES, CONTEXT_FEATURES, PLANNER_FEATURES, RSSM_FEATURES

SETS = {
    "all": RSSM_FEATURES + PLANNER_FEATURES + CONTEXT_FEATURES,
    "rssm": RSSM_FEATURES + CONTEXT_FEATURES,
    "planner": PLANNER_FEATURES + CONTEXT_FEATURES,  # SCR-style baseline
}


def load(files):
    parts = []
    for g, f in enumerate(sorted(files)):
        d = np.load(f, allow_pickle=True)
        if len(d["R"]) == 0:
            continue
        parts.append({"X": d["features"], "R": d["R"], "z": np.concatenate([d["h"], d["s"]], 1),
                      "group": g * 1000 + d["episode"], "budgets": [int(b) for b in d["budgets"]],
                      "names": list(d["feature_names"]), "block": int(d["block"]) if "block" in d else 1})
    assert parts, "no counterfactual states found"
    assert all(p["names"] == ALL_FEATURES for p in parts)
    assert len({p["block"] for p in parts}) == 1, "do not mix block sizes in one analysis"
    cat = lambda k: np.concatenate([p[k] for p in parts])
    return cat("X"), cat("R"), cat("z"), cat("group"), parts[0]["budgets"], parts[0]["block"]


def mahalanobis(z_train, z_test):
    mu = z_train.mean(0)
    cov = np.cov(z_train, rowvar=False) + 1e-3 * np.eye(z_train.shape[1])
    d = z_test - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", d, np.linalg.pinv(cov), d))


def bootstrap_diff(stat, y, p1, p2, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(len(y), size=len(y))
        if len(np.unique(y[i])) < 2:
            continue
        try:
            d = stat(y[i], p1[i]) - stat(y[i], p2[i])
        except ValueError:
            continue
        if np.isfinite(d):
            diffs.append(d)
    return np.percentile(diffs, [2.5, 50, 97.5]).tolist() if diffs else None


def spearman(a, b):
    return float(spearmanr(a, b).correlation)


def choose(voc_hat, lam, gb, k0):
    """voc_hat (N, len(gb)), column of k0 = zeros -> chosen column index per state."""
    return np.argmax(voc_hat - lam * (np.array(gb) - k0), 1)


def fit_rating(X, voc):
    sc = StandardScaler().fit(X)
    y_scale = max(float(np.abs(voc).std()), 1e-6)
    reg = Ridge(alpha=1.0).fit(sc.transform(X), voc / y_scale)
    return sc, reg, y_scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--gate-json", required=True)
    ap.add_argument("--k0", type=int, default=1)
    ap.add_argument("--target-cost", type=float, default=None,
                    help="mean iterations the fitted rating gate should spend (default: midpoint of k0..kmax)")
    args = ap.parse_args()
    files = [f for pat in args.files for f in glob.glob(pat)]
    os.makedirs(args.outdir, exist_ok=True)
    X, R, Z, group, budgets, block = load(files)
    col = {n: i for i, n in enumerate(ALL_FEATURES)}
    k0, kmax = args.k0, max(budgets)
    # budgets the gate can choose: block-level gates may also pick the actor (0) for the whole block
    gb = list(budgets) if block > 1 else [k for k in budgets if k >= k0]
    low = min(gb)                                            # the binary gate's cheap option
    gi = [budgets.index(k) for k in gb]
    i0, imax, ilow = budgets.index(k0), budgets.index(kmax), budgets.index(low)
    j0 = gb.index(k0)                                        # column of the reference budget (VOC = 0)
    others = [j for j in range(len(gb)) if j != j0]          # columns the rating regression predicts
    Rm = R.mean(2)                                           # (N, K) mean over planner seeds
    voc = Rm[:, gi] - Rm[:, [i0]]                            # (N, len(gb)) graded rating
    gain = Rm[:, imax] - Rm[:, ilow]                         # binary decision: kmax vs the cheap option
    noise = np.sqrt((R[:, imax].var(1) + R[:, ilow].var(1)) / R.shape[2])
    y = (gain > noise).astype(int)                           # binary label (old design)
    report = {"n_states": len(y), "groups": int(len(np.unique(group))), "budgets": budgets, "k0": k0,
              "block": block, "gate_budgets": gb, "binary_low": low,
              "positive_rate": float(y.mean()),
              "fixed_k_mean_return": {int(k): float(Rm[:, i].mean()) for i, k in enumerate(budgets)}}

    # ---- RQ1: heterogeneity of the value of computation ----
    pos = np.sort(np.clip(gain, 0, None))[::-1]
    report["rq1_share_of_gain_from_top30pct_states"] = float(
        pos[: max(1, int(0.3 * len(pos)))].sum() / max(pos.sum(), 1e-9))
    report["rq1_voc_mean_per_budget"] = {int(k): float(voc[:, j].mean()) for j, k in enumerate(gb)}
    report["rq1_frac_states_best_budget"] = {int(k): float((voc.argmax(1) == j).mean()) for j, k in enumerate(gb)}
    plt.figure(figsize=(4, 3))
    plt.plot(np.linspace(0, 1, len(pos)), np.cumsum(pos) / max(pos.sum(), 1e-9))
    plt.plot([0, 1], [0, 1], "k--", lw=.8)
    plt.xlabel("fraction of states (sorted by gain)"); plt.ylabel(f"share of gain {low}->{kmax} iters")
    plt.tight_layout(); plt.savefig(os.path.join(args.outdir, "rq1_gain_concentration.png"), dpi=150)
    plt.close()

    # ---- RQ2: leave-one-episode-out predictions ----
    binary = {n: np.zeros(len(y)) for n in list(SETS) + ["mahalanobis"]}
    rating = {n: np.zeros_like(voc) for n in SETS}
    for g in np.unique(group):
        tr, te = group != g, group == g
        for name, feats in SETS.items():
            idx = [col[f] for f in feats]
            sc, reg, ys = fit_rating(X[tr][:, idx], voc[tr][:, others])
            rating[name][np.ix_(te, others)] = reg.predict(sc.transform(X[te][:, idx])).reshape(te.sum(), -1) * ys
            if y[tr].min() == y[tr].max():
                binary[name][te] = y[tr].mean()
                continue
            clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(X[tr][:, idx]), y[tr])
            binary[name][te] = clf.predict_proba(sc.transform(X[te][:, idx]))[:, 1]
        binary["mahalanobis"][te] = mahalanobis(Z[tr], Z[te])
    binary["rule_ret_std"] = X[:, col["ret_std"]]
    binary["kl_only"] = X[:, col["kl"]]
    pred_gain = {n: rating[n][:, -1] - rating[n][:, gb.index(low)] for n in rating}  # predicted kmax - low
    report["rq2_rating_spearman_kmax"] = {n: spearman(pred_gain[n], gain) for n in rating}
    report["rq2_rating_diff_rssm_minus_planner_ci95"] = bootstrap_diff(
        spearman, gain, pred_gain["rssm"], pred_gain["planner"])
    if 0 < y.mean() < 1:
        scores = {**binary, **{f"rating_{n}": pred_gain[n] for n in rating}}
        report["rq2_auroc"] = {k: float(roc_auc_score(y, v)) for k, v in scores.items()}
        report["rq2_auroc_diff_rssm_minus_planner_ci95"] = bootstrap_diff(
            roc_auc_score, y, binary["rssm"], binary["planner"])

    # ---- RQ3: offline return-vs-compute Pareto ----
    plt.figure(figsize=(5.5, 3.8))
    plt.plot(budgets, Rm.mean(0), "ks-", label="fixed k")
    frac = np.linspace(0, 1, 21)
    plt.plot(low + frac * (kmax - low), Rm[:, ilow].mean() + frac * gain.mean(), "k:", label="random gate")
    pareto = {}
    lams = np.concatenate([[-1e9], np.quantile(np.abs(voc[:, others]), np.linspace(0, 1, 30)) / max(kmax - low, 1),
                           [1e9]])

    def rating_curve(vh):
        pts = []
        for lam in lams:
            c = choose(vh, lam, gb, k0)
            pts.append((np.array(gb)[c].mean(), Rm[:, gi][np.arange(len(c)), c].mean()))
        return np.array(sorted(pts))

    pts = rating_curve(voc); pareto["oracle_rating"] = pts.tolist()
    plt.plot(pts[:, 0], pts[:, 1], "r--", lw=1, label="oracle (true rating)")
    for name in ["all", "rssm", "planner"]:
        pts = rating_curve(rating[name]); pareto[f"rating_{name}"] = pts.tolist()
        plt.plot(pts[:, 0], pts[:, 1], "o-", ms=3, label=f"rating {name}")
    for name in ["all", "planner", "mahalanobis", "rule_ret_std"]:
        p, pts = binary[name], []
        for q in np.linspace(0, 1, 21):
            cont = p >= np.quantile(p, q)
            pts.append((low + cont.mean() * (kmax - low), np.where(cont, Rm[:, imax], Rm[:, ilow]).mean()))
        pts = np.array(pts); pareto[f"binary_{name}"] = pts.tolist()
        plt.plot(pts[:, 0], pts[:, 1], ".:", label=f"binary {name}")
    report["rq3_pareto"] = pareto
    plt.xlabel("mean iCEM iterations per step" + (f" (blocks of {block})" if block > 1 else " at the gated step"))
    plt.ylabel("mean counterfactual return")
    plt.legend(fontsize=6); plt.tight_layout(); plt.savefig(os.path.join(args.outdir, "rq3_pareto.png"), dpi=150)
    plt.close()

    json.dump(report, open(os.path.join(args.outdir, "report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "rq3_pareto"}, indent=1))

    # ---- fit final gates on all data for online evaluation ----
    target = args.target_cost if args.target_cost is not None else (low + kmax) / 2
    gate_cfg = {"k0": k0, "kmax": kmax, "low": low, "block": block,
                "rule_tau": float(np.median(X[:, col["ret_std"]])), "logistic": {}, "rating": {}}
    for name in ["all", "rssm", "planner"]:
        idx = [col[f] for f in SETS[name]]
        sc, reg, ys = fit_rating(X[:, idx], voc[:, others])
        vh = np.zeros_like(voc)
        vh[:, others] = reg.predict(sc.transform(X[:, idx])).reshape(len(X), -1) * ys
        # lambda: the best in-sample return among settings that spend at most `target` mean iterations
        best = None
        for lam in lams[1:-1]:
            c = choose(vh, lam, gb, k0)
            cost, ret = np.array(gb)[c].mean(), Rm[:, gi][np.arange(len(c)), c].mean()
            if cost <= target and (best is None or ret > best[1]):
                best = (float(lam), ret)
        lam = best[0] if best else float(lams[-2])
        gate_cfg["rating"][f"rating_{name}"] = {
            "names": SETS[name], "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "budgets": gb,
            "coef": np.atleast_2d(reg.coef_).tolist(), "intercept": np.atleast_1d(reg.intercept_).tolist(),
            "lam": lam, "y_scale": ys, "k0": k0}
    if y.min() == y.max():
        print(f"WARNING: all binary labels are {y[0]}; binary logistic gates not fitted")
    for name in (["all", "planner"] if y.min() != y.max() else []):
        idx = [col[f] for f in SETS[name]]
        sc = StandardScaler().fit(X[:, idx])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(X[:, idx]), y)
        p = clf.predict_proba(sc.transform(X[:, idx]))[:, 1]
        gate_cfg["logistic"][f"binary_{name}"] = {
            "names": SETS[name], "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]), "threshold": float(np.median(p))}
    json.dump(gate_cfg, open(args.gate_json, "w"), indent=1)
    print("wrote", args.gate_json)


if __name__ == "__main__":
    main()
