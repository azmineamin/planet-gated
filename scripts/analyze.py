"""Reliable evaluation of the online results with rliable (Agarwal et al., "Deep Reinforcement Learning at the
Edge of the Statistical Precipice", NeurIPS 2021, arXiv 2108.13264).

Why: reacher-easy returns are bimodal (an episode either reaches the target, ~900-1000, or misses it, ~0-100),
so the mean over 10 episodes jumps by hundreds when one episode flips. The interquartile mean (IQM, the mean of
the middle 50% of episodes) is robust to these outlier episodes and has much smaller confidence intervals than
the median; stratified bootstrap CIs show the remaining uncertainty. Scores are normalised by 1000 (the DMC
maximum), and the aggregate over tasks gives every task the same weight.

For every method in the online CSVs (fixed budgets and block-level gates) it reports, per task and aggregated:
IQM, median, mean and optimality gap with 95% stratified bootstrap CIs, the probability of improvement of each
method over the actor (fixed0) and over full iCEM (fixed6), and a performance profile. Episodes play the role of
runs; only episodes that every method finished are used, so all comparisons are paired.

If rliable cannot be imported (its arch dependency breaks with some pandas versions), the same estimators are
computed with a small numpy implementation of the stratified percentile bootstrap.

  python scripts/analyze.py --online "results/*/online.csv" --outdir results/rliable
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from rliable import library as rly
    from rliable import metrics as rmetrics
    HAVE_RLIABLE = True
except Exception as e:  # noqa: BLE001
    print("rliable unavailable, using the numpy fallback:", repr(e)[:200])
    HAVE_RLIABLE = False

MAX_RETURN = 1000.0


def iqm(x):
    """x (runs, tasks) -> scalar IQM over all entries (rliable's aggregate_iqm)."""
    x = np.sort(np.asarray(x, float).ravel())
    n = len(x)
    return float(x[int(np.floor(0.25 * n)):int(np.ceil(0.75 * n))].mean())


def optimality_gap(x, gamma=1.0):
    return float(gamma - np.minimum(np.asarray(x, float), gamma).mean())


def median_of_means(x):
    """rliable's aggregate_median (median over tasks of the per-task mean score); for a single task, where that
    would equal the mean, the median over episodes."""
    x = np.asarray(x, float)
    return float(np.median(x)) if x.shape[1] == 1 else float(np.median(x.mean(0)))


def aggregate(x):
    if HAVE_RLIABLE:
        return np.array([rmetrics.aggregate_iqm(x), median_of_means(x), rmetrics.aggregate_mean(x),
                         rmetrics.aggregate_optimality_gap(x)])
    return np.array([iqm(x), median_of_means(x), float(np.mean(x)), optimality_gap(x)])


def interval_estimates(scores, reps, seed=0):
    """scores: {method: (runs, tasks)} -> ({method: point (4,)}, {method: (2, 4) CI})."""
    global HAVE_RLIABLE
    if HAVE_RLIABLE:
        try:
            return rly.get_interval_estimates(scores, aggregate, reps=reps)
        except Exception as e:  # noqa: BLE001  (rliable 1.2 + arch >= 8: random_state type check fails)
            print("rliable bootstrap failed, using the numpy fallback:", repr(e)[:200])
            HAVE_RLIABLE = False
    rng = np.random.default_rng(seed)
    point, ci = {}, {}
    for m, x in scores.items():
        point[m] = aggregate(x)
        boots = []
        for _ in range(reps):  # stratified: resample runs independently within each task
            idx = rng.integers(x.shape[0], size=x.shape)
            boots.append(aggregate(np.take_along_axis(x, idx, 0)))
        ci[m] = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    return point, ci


def prob_improvement(x, y, reps, seed=0):
    """P(X > Y) averaged over tasks (Mann-Whitney U / (n m)), with a stratified bootstrap CI."""
    def p(a, b):
        return float(np.mean([np.mean((a[:, t][:, None] > b[:, t][None]) + 0.5 * (a[:, t][:, None] == b[:, t][None]))
                              for t in range(a.shape[1])]))
    if HAVE_RLIABLE:
        point, ci = rly.get_interval_estimates({"p": (x, y)}, lambda a, b: np.array([rmetrics.probability_of_improvement(a, b)]),
                                               reps=reps)
        return float(point["p"][0]), ci["p"][:, 0].tolist()
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(reps):
        ix, iy = rng.integers(x.shape[0], size=x.shape), rng.integers(y.shape[0], size=y.shape)
        boots.append(p(np.take_along_axis(x, ix, 0), np.take_along_axis(y, iy, 0)))
    return p(x, y), np.percentile(boots, [2.5, 97.5]).tolist()


def performance_profile(scores, taus):
    """Fraction of (episode, task) scores above tau, per method."""
    return {m: np.array([(x > t).mean() for t in taus]) for m, x in scores.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", nargs="+", required=True, help="online.csv files or globs; task = parent folder")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--reps", type=int, default=2000, help="bootstrap resamples")
    args = ap.parse_args()
    files = sorted({f for pat in args.online for f in glob.glob(pat)})
    assert files, "no online.csv found"
    os.makedirs(args.outdir, exist_ok=True)
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["task"] = os.path.basename(os.path.dirname(f))
        frames.append(d)
    df = pd.concat(frames)
    tasks = sorted(df.task.unique())
    # methods present for every task; episodes finished by every method of every task (paired)
    methods = [m for m in df.method.unique() if all(((df.task == t) & (df.method == m)).any() for t in tasks)]
    per_task_eps = {}
    for t in tasks:
        d = df[df.task == t]
        per_task_eps[t] = sorted(set.intersection(*[set(d[d.method == m].episode) for m in methods]))
    n_runs = min(len(v) for v in per_task_eps.values())
    print(f"tasks {tasks}, {len(methods)} methods, {n_runs} paired episodes per task, rliable={HAVE_RLIABLE}")

    def matrix(m, ts):
        cols = []
        for t in ts:
            d = df[(df.task == t) & (df.method == m)].set_index("episode").loc[per_task_eps[t][:n_runs]]
            cols.append(d["return"].to_numpy() / MAX_RETURN)
        return np.stack(cols, 1)  # (runs, tasks)

    names = ["IQM", "Median", "Mean", "OptimalityGap"]
    rows, report = [], {"tasks": tasks, "paired_episodes_per_task": n_runs,
                        "per_task": {}, "aggregate": {}, "prob_improvement": {}}
    for scope in tasks + ["aggregate"]:
        ts = tasks if scope == "aggregate" else [scope]
        scores = {m: matrix(m, ts) for m in methods}
        point, ci = interval_estimates(scores, args.reps)
        for m in methods:
            d = df[(df.method == m) & df.task.isin(ts)]
            row = {"scope": scope, "method": m, "episodes": n_runs,
                   "mean_iterations": d.mean_iterations.mean(), "ms_per_step": d.ms_per_step.mean()}
            if "icem_frac" in d:
                row["icem_frac"] = d.icem_frac.mean()
            for j, n in enumerate(names):
                row[n] = point[m][j] * (1 if n == "OptimalityGap" else MAX_RETURN) if scope != "aggregate" else point[m][j]
                lo, hi = ci[m][0][j], ci[m][1][j]
                k = MAX_RETURN if scope != "aggregate" and n != "OptimalityGap" else 1
                row[f"{n}_lo"], row[f"{n}_hi"] = lo * k, hi * k
            rows.append(row)
        key = "aggregate" if scope == "aggregate" else "per_task"
        out = {m: {n: [float(point[m][j]), float(ci[m][0][j]), float(ci[m][1][j])] for j, n in enumerate(names)}
               for m in methods}
        if scope == "aggregate":
            report["aggregate"] = out
        else:
            report["per_task"][scope] = out

        # interval-estimate figure (normalised scores)
        fig, axes = plt.subplots(1, 4, figsize=(13, 0.32 * len(methods) + 1.2), sharey=True)
        for j, (n, ax) in enumerate(zip(names, axes)):
            for i, m in enumerate(methods):
                ax.plot([ci[m][0][j], ci[m][1][j]], [i, i], lw=5, alpha=.5, color="C0" if m.startswith("fixed") else "C3")
                ax.plot(point[m][j], i, "k|", ms=10)
            ax.set_title(n); ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods, fontsize=7)
            ax.grid(axis="x", alpha=.3)
        fig.suptitle(f"{scope}: normalised score (return / 1000), 95% stratified bootstrap CIs", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(args.outdir, f"intervals_{scope}.png"), dpi=150); plt.close(fig)

    # probability of improvement over the actor and over full iCEM, aggregated over tasks
    allscores = {m: matrix(m, tasks) for m in methods}
    for ref in ["fixed0", "fixed6"]:
        if ref not in allscores:
            continue
        report["prob_improvement"][f"vs_{ref}"] = {
            m: prob_improvement(allscores[m], allscores[ref], min(args.reps, 1000)) for m in methods if m != ref}

    # performance profile
    taus = np.linspace(0, 1, 101)
    prof = performance_profile(allscores, taus)
    plt.figure(figsize=(5.5, 3.8))
    for m in methods:
        plt.plot(taus, prof[m], lw=1.2, ls="-" if m.startswith("fixed") else "--", label=m)
    plt.xlabel(r"normalised score $\tau$"); plt.ylabel(r"fraction of episodes with score $> \tau$")
    plt.legend(fontsize=6, ncol=2); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "performance_profile.png"), dpi=150); plt.close()

    report["estimator"] = "rliable" if HAVE_RLIABLE else "numpy fallback (same estimators)"
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.outdir, "rliable_summary.csv"), index=False)
    json.dump(report, open(os.path.join(args.outdir, "rliable_report.json"), "w"), indent=1)
    show = ["scope", "method", "IQM", "IQM_lo", "IQM_hi", "Mean", "Median", "mean_iterations", "ms_per_step"]
    show += ["icem_frac"] if "icem_frac" in table else []
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(table[show].round(3).to_string(index=False))
    print(json.dumps(report["prob_improvement"], indent=1))


if __name__ == "__main__":
    main()
