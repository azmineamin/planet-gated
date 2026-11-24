"""Offline analysis of counterfactual data: RQ1 (heterogeneity), RQ2 (AUROC), RQ3 (Pareto).

Gates decide between k0 (=2) and kmax (=10) iterations at a single step; the rest of the
trajectory uses the default planner (one-step-deviation evaluation; confirm online with eval_online.py).

  python scripts/analyze_gates.py --files cf/cartpole_s*_ep500.npz --outdir results/cartpole --gate-json gates_cartpole.json
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from planet.features import ALL_FEATURES, PLANNER_FEATURES, RSSM_FEATURES, CONTEXT_FEATURES

SETS = {
    "all": RSSM_FEATURES + PLANNER_FEATURES + CONTEXT_FEATURES,
    "rssm": RSSM_FEATURES + CONTEXT_FEATURES,
    "planner": PLANNER_FEATURES + CONTEXT_FEATURES,  # SCR-style baseline
}


def load(files):
    parts = []
    for g, f in enumerate(sorted(files)):
        d = np.load(f, allow_pickle=True)
        parts.append({"X": d["features"], "R": d["R"], "z": np.concatenate([d["h"], d["s"]], 1),
                      "group": np.full(len(d["R"]), g), "budgets": list(d["budgets"]),
                      "names": list(d["feature_names"])})
    assert all(p["names"] == ALL_FEATURES for p in parts)
    cat = lambda k: np.concatenate([p[k] for p in parts])
    return cat("X"), cat("R"), cat("z"), cat("group"), parts[0]["budgets"]


def mahalanobis(z_train, z_test):
    mu = z_train.mean(0)
    cov = np.cov(z_train, rowvar=False) + 1e-3 * np.eye(z_train.shape[1])
    inv = np.linalg.pinv(cov)
    d = z_test - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))


def bootstrap_auc_diff(y, p1, p2, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(len(y), size=len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    return np.percentile(diffs, [2.5, 50, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--gate-json", required=True)
    ap.add_argument("--k0", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=10)
    args = ap.parse_args()
    files = [f for pat in args.files for f in glob.glob(pat)]
    os.makedirs(args.outdir, exist_ok=True)
    X, R, Z, group, budgets = load(files)
    col = {n: i for i, n in enumerate(ALL_FEATURES)}
    i0, imax = budgets.index(args.k0), budgets.index(args.kmax)
    Rm = R.mean(2)                                   # (N, K) mean over CEM seeds
    gain = Rm[:, imax] - Rm[:, i0]
    noise = np.sqrt((R[:, imax].var(1) + R[:, i0].var(1)) / R.shape[2])
    y = (gain > noise).astype(int)
    report = {"n_states": len(y), "groups": int(group.max() + 1), "positive_rate": float(y.mean())}

    # ---- RQ1: heterogeneity of the value of computation ----
    pos = np.sort(np.clip(gain, 0, None))[::-1]
    top30 = pos[: max(1, int(0.3 * len(pos)))].sum() / max(pos.sum(), 1e-9)
    report["rq1_share_of_gain_from_top30pct_states"] = float(top30)
    report["fixed_k_mean_return"] = {int(k): float(Rm[:, i].mean()) for i, k in enumerate(budgets)}
    plt.figure(figsize=(4, 3))
    plt.plot(np.linspace(0, 1, len(pos)), np.cumsum(pos) / max(pos.sum(), 1e-9))
    plt.plot([0, 1], [0, 1], "k--", lw=.8)
    plt.xlabel("fraction of states (sorted by gain)"); plt.ylabel(f"share of gain {args.k0}->{args.kmax} iters")
    plt.tight_layout(); plt.savefig(os.path.join(args.outdir, "rq1_gain_concentration.png"), dpi=150)

    # ---- RQ2: leave-one-group-out gate predictions ----
    oof = {name: np.zeros(len(y)) for name in list(SETS) + ["mahalanobis"]}
    for g in np.unique(group):
        tr, te = group != g, group == g
        for name, feats in SETS.items():
            idx = [col[f] for f in feats]
            if y[tr].min() == y[tr].max():  # one class only in this fold: constant prediction
                oof[name][te] = y[tr].mean()
                continue
            sc = StandardScaler().fit(X[tr][:, idx])
            clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(X[tr][:, idx]), y[tr])
            oof[name][te] = clf.predict_proba(sc.transform(X[te][:, idx]))[:, 1]
        oof["mahalanobis"][te] = mahalanobis(Z[tr], Z[te])
    oof["rule_ret_std"] = X[:, col["ret_std"]]
    oof["kl_only"] = X[:, col["kl"]]
    if 0 < y.mean() < 1:
        report["rq2_auroc"] = {k: float(roc_auc_score(y, v)) for k, v in oof.items()}
        report["rq2_auroc_diff_rssm_minus_planner_ci95"] = bootstrap_auc_diff(y, oof["rssm"], oof["planner"]).tolist()
        report["rq2_auroc_diff_all_minus_planner_ci95"] = bootstrap_auc_diff(y, oof["all"], oof["planner"]).tolist()

    # ---- RQ3: offline return-vs-compute Pareto ----
    plt.figure(figsize=(5, 3.5))
    plt.plot(budgets, Rm.mean(0), "ks-", label="fixed k")
    frac = np.linspace(0, 1, 21)
    plt.plot(args.k0 + frac * (args.kmax - args.k0), Rm[:, i0].mean() + frac * gain.mean(), "k:", label="random gate")
    orc = np.where(gain > 0, Rm[:, imax], Rm[:, i0])
    plt.plot([args.k0 + (gain > 0).mean() * (args.kmax - args.k0)], [orc.mean()], "r*", ms=10, label="oracle")
    pareto = {}
    for name in ["all", "rssm", "planner", "mahalanobis", "rule_ret_std"]:
        p = oof[name]
        pts = []
        for q in np.linspace(0, 1, 21):
            cont = p >= np.quantile(p, q)
            pts.append((args.k0 + cont.mean() * (args.kmax - args.k0),
                        np.where(cont, Rm[:, imax], Rm[:, i0]).mean()))
        pts = np.array(pts); pareto[name] = pts.tolist()
        plt.plot(pts[:, 0], pts[:, 1], ".-", label=name)
    report["rq3_pareto"] = pareto
    plt.xlabel("mean CEM iterations at the gated step"); plt.ylabel("mean M-step return")
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(args.outdir, "rq3_pareto.png"), dpi=150)

    json.dump(report, open(os.path.join(args.outdir, "report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "rq3_pareto"}, indent=1))

    # ---- fit final gates on all data for online evaluation; threshold = continue on 50% of states ----
    gate_cfg = {"k0": args.k0, "rule_tau": float(np.median(X[:, col["ret_std"]])), "logistic": {}}
    if y.min() == y.max():
        print(f"WARNING: all labels are {y[0]}; logistic gates not fitted (only the rule gate is written)")
    for name in (["all", "planner"] if y.min() != y.max() else []):
        idx = [col[f] for f in SETS[name]]
        sc = StandardScaler().fit(X[:, idx])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(X[:, idx]), y)
        p = clf.predict_proba(sc.transform(X[:, idx]))[:, 1]
        gate_cfg["logistic"][f"logistic_{name}"] = {
            "names": SETS[name], "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
            "threshold": float(np.median(p))}
    json.dump(gate_cfg, open(args.gate_json, "w"), indent=1)
    print("wrote", args.gate_json)


if __name__ == "__main__":
    main()
