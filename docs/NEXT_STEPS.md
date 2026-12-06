# Next steps after the mentor-feedback rewrite (4 Dec 2026)

Status: the code now uses a DreamerV3-style agent, the iCEM planner and a graded rating gate (see README,
"Changes after mentor feedback"). CPU tests pass. A first full run (cartpole-swingup and reacher-easy, seed 0) runs as
the private Kaggle kernel `planet-dreamer-icem`; its outputs are the reference for everything below.

## 1. Confirm with the mentor (before 5 Dec)

- **"Universal rating".** We read it as: replace the binary stop/continue decision and the binary label with a
  continuous rating of every budget (the counterfactual return gain VOC_k for k in {1, 2, 4, 6}) and one shared
  ("universal") price lambda per iteration, `k* = argmax_k VOC_k_hat - lambda (k - k0)`. If the mentor meant
  something else (for example one gate shared across tasks, or a different rating scale), only `planet/gates.py`
  (`RatingGate`) and the "rating" parts of `scripts/analyze_gates.py` change.
- **DreamerV3 vs V2.** We used the V3 world model and actor-critic at size S (fits a T4). Two deviations to mention:
  dynamics backprop for the actor (V2's continuous-control choice) instead of V3's REINFORCE, and no continue head.
- **iCEM on top of Dreamer.** Dreamer itself does not plan; iCEM plans in its world model and adds the critic value at
  the horizon. Budget 0 (the actor alone) is now a natural baseline.

## 2. Read the first run (when the kernel finishes)

Download: `.venv/Scripts/kaggle kernels output mdazmineaminmormo/planet-dreamer-icem -p runs_kaggle/2026-12-04`

Check, in this order:
1. `runs/<task>_s0/log.csv` and `curve.png`: the actor evaluation return should rise well above the random
   baseline. Rough expectation for Dreamer at 250k env steps (from memory, check against the DreamerV3 paper's
   per-task curves before quoting): cartpole-swingup ~ 700-850, reacher-easy ~ 600-900.
   If a task stays near random, stop and debug the agent first (sanity gate, guideline section 3.1).
2. `eval_return_plan` vs `eval_return`: iCEM should match or beat the actor. If it is clearly worse, check
   `NOISE_BETA` / `init_std` in `planet/icem.py` and the population size.
3. `results/<task>/report.json`:
   - RQ1: `rq1_share_of_gain_from_top30pct_states` (hypothesis: > 0.7) and `rq1_frac_states_best_budget`.
   - RQ2: `rq2_rating_spearman_kmax` (rating gates) and `rq2_auroc` (binary baselines); RSSM vs planner CI.
   - RQ3: `rq3_pareto.png`: the rating curves should lie above the fixed-k line and the binary curves.
4. `results/<task>/online.csv`: return vs `mean_iterations` and `ms_per_step` for fixed0..fixed6, binary and
   rating gates on identical episodes.
5. `ms_per_step` / `update_ms` in the logs: use them to size the remaining runs.

## 3. Remaining runs (4-7 Dec, spread over the three Kaggle accounts)

| Priority | Run | Notes |
|---|---|---|
| 1 | Seeds 1 and 2 for both tasks | Same notebook with `SEED = 1` / `2`. Gate fitting needs dev seeds (0-1) and test seeds (2), guideline section 4. |
| 2 | Counterfactuals at the 50% snapshot (`model_ep*.pt` at 50%) | RQ1 "does heterogeneity shrink as the model improves?" |
| 3 | Deterministic-latent control, cartpole, 2 seeds | `train.py --deterministic`, then counterfactual + analysis. RQ2 control. |
| 4 | Online eval with gates fitted on seeds 0-1, tested on seed 2 | `analyze_gates.py --files` on dev seeds only, then `eval_online.py` on the test seed. |

If a run stops at the time limit before 250k steps, continue it: attach the previous kernel output as input and add
`--resume /kaggle/input/<output>/runs/<run>/ckpt.pt`.

## 4. Code still to write

- `scripts/analyze.py` (owner Sakib): IQM and stratified bootstrap CIs over seeds with `rliable`, Pareto figure with
  all methods, paired bootstrap of gate vs fixed-k differences.
- Optional: a three-level budget grid study (already supported: change `--budgets`), lambda sweep online
  (`eval_online.py` with several lambdas written into gates.json).

## 5. Writing

- Progress report / paper method section: replace PlaNet+CEM by Dreamer+iCEM, cite DreamerV2 (arXiv 2010.02193),
  DreamerV3 (arXiv 2301.04104) and iCEM (arXiv 2008.06389); describe the rating gate and keep the binary gate as
  baseline. The Fig. 1 caption "after seeing only 5 frames" was inaccurate for the old figure; the new
  `visualize.py` really uses 5 context frames.
- Novelty check (guideline section 2.4) now also needs: "Dreamer MPC", "planning with Dreamer world model",
  "adaptive iCEM".

## 6. Housekeeping

- Nothing from the rewrite is committed yet. Review `git diff`, then commit on a branch.
- `.gitignore` already excludes `.venv/`, `runs_kaggle/` and the LaTeX build files.
