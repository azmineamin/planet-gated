# Project Guideline: Uncertainty-Gated Planning for an Online PlaNet Agent

**Course:** Neural Networks and Pattern Recognition
**Team:** Sarker Sadman Saalim · Md. Azmine Amin Mormo · Md Sakib Sarker
**Platform:** Kaggle Notebooks (GPU)
**Literature checked up to:** 23 Nov 2026

---

## 0. TL;DR

- **Do not** build a plain PlaNet re-implementation with ablations. The original paper already reports those ablations, so the result would not be novel.
- **Do** study *how much planning each control step actually needs* in a PlaNet agent, and build a gate that decides how many CEM iterations to spend at each step.
- **Our novelty claim is the combination below, which no paper we found covers:**
  1. The model is a **PlaNet RSSM that is still being trained online** from **pixels** on DeepMind Control. Every 2026 paper in this area uses a frozen, pretrained model.
  2. The gate uses the **RSSM's own stochastic uncertainty** as its signal: the prior–posterior KL and the spread of imagined returns. Others use elite statistics, rank agreement, deviation from the predicted state, or out-of-distribution scores.
  3. Labels come from **exact counterfactual branching** with simulator state cloning: "how much return does each extra CEM iteration buy *from this exact state*?" The closest paper, SCR (arXiv 2611.24470), lists this as future work and has not done it.
  4. We measure the **effect of gated planning during training**: does saving compute during data collection hurt what the model learns?
- **Risk:** this area moves fast. Five related preprints appeared between Oct and Nov 2026. Repeat the search every week (§2.4) and post an arXiv preprint as soon as results are solid.

---

## 1. Research questions and hypotheses

| ID | Question | Hypothesis (falsifiable) |
|---|---|---|
| RQ1 | How much return does each extra CEM iteration add, state by state, and does this change over online training? | The value of extra iterations is **heterogeneous**: under 30% of states account for over 70% of the total gain from iterations 2→10. Heterogeneity shrinks as the model improves. |
| RQ2 | Do RSSM uncertainty signals predict *which* states need more search, better than signals from the planner alone? | AUROC of the RSSM-signal gate > AUROC of the elite-statistics gate (SCR-style) by ≥ 0.05, paired over the same states. |
| RQ3 | Does a gate built on these signals give a better return-vs-compute trade-off than fixed and published adaptive baselines? | At matched average iterations, gated CEM reaches ≥ 95% of Fixed-10 return with ≤ 50% of the model evaluations, on ≥ 2 of 3 tasks. |
| RQ4 | Does using the gate *during training* change sample efficiency or final return compared with full planning? | Final return differs by less than 5%, while total training wall-clock drops by ≥ 25%. |

**If RQ1's hypothesis fails** (the value is roughly uniform across states), per-step gating cannot help. In that case we pivot to a characterization paper: "how much planning does PlaNet really need, and how does that change during training?" It is weaker, but still publishable.

A deterministic-only model variant (no stochastic latent) is a natural control for RQ2. It has no KL or sample-spread signal, so it shows whether the stochastic path is what makes the gate work. This keeps one ablation from the original proposal and gives it a purpose.

---

## 2. Literature: what exists and where the gap is

### 2.1 Closest 2026 work (all read in full or in large part)

| Paper | What it adapts | Signal | Model | Online or frozen | Benchmarks | Overlap with us |
|---|---|---|---|---|---|---|
| [When to Refine: Selective Search for Frozen Visual World Models](https://arxiv.org/abs/2611.24470) (Huang, Nov 2026) | CEM depth (5 or 15 iterations) per planning event | Logistic gate on elite movement, cost drop, elite spread | LeWM (JEPA), frozen | Frozen | PushT (pixels) | **High on mechanism.** Gap: no model uncertainty, no online training, labels from whole episodes (the author calls this a proxy), 2 seeds, CIs include zero |
| [How Much Planning Is Enough? (SufficientPlan)](https://arxiv.org/abs/2610.08350) (Li et al., Oct 2026) | One fixed budget per model–task pair, certified offline | Paired success vs full planning | LeWM, C-JEPA, PRISM, INTACT, frozen | Frozen | PushT, Cube, Reacher, TwoRoom | Medium. Not per step. **Use as a baseline** |
| [SOAR](https://arxiv.org/abs/2611.27639) (Li, Liu et al., Nov 2026) | Token compression of rollouts per decision | Rank agreement of probe candidates | JEPA-WM, frozen | Frozen | Maze, PushT, MetaWorld, RoboCasa | Low (adapts a different knob) |
| [AdaReP](https://arxiv.org/abs/2606.23079) (Cheng et al., ICANN 2026) | Replan or reuse the cached plan, per step | Observed deviation from the predicted feature | TD-MPC2, SVG, frozen | Frozen | DMC (via TD-MPC2), RoboDesk, Franka | Medium. **Possible baseline** (plan reuse) |
| [Think Fast, Plan Selectively (Fast-TD-MPC)](https://arxiv.org/abs/2609.32591) (Goh et al., Sep 2026) | Plan with MPPI or use the distilled policy, per step | Mahalanobis OOD score on the latent | TD-MPC2, frozen | Frozen | 103 tasks incl. 39 DMC, **state inputs** | Medium. Plan-or-not, not iteration count. Mahalanobis signal is a **baseline signal** |
| [Adaptive Compute in Latent World Models](https://arxiv.org/abs/2607.10203) (Sivasankar, Jul 2026) | Predictor depth per rollout step | Learned difficulty head | MLP predictor | Frozen | 9 DMC tasks, **states** | Low. Different knob; reports that routing ≈ a fixed middle depth |
| [When More Planning Hurts](https://arxiv.org/abs/2610.37891) (Chen, Oct 2026) | Learned plan updater; adaptive gates tested and **failed** | Gradient features | LeWM | Frozen | PushT | Warning: adaptive effort does not always help |
| [When to Plan](https://arxiv.org/abs/2607.16421) (Labiosa & Hanna, RLC 2026) | Reactive vs planning, per step | Ensemble disagreement, PPO meta-policy | **Perfect model** (A*) | – | Grid, Fetch, navigation | Low. They name "learned models with uncertainty" as future work |
| [ELASTIC](https://arxiv.org/abs/2606.31132) (Li et al., Jun 2026) | Denoising steps and samples for diffusion policies | RL meta-policy | No world model | – | PushT, Robomimic, LIBERO | Low |
| [DREAMer-VXS](https://arxiv.org/abs/2512.00005) (2025) | Nothing (uses the RSSM KL as a curiosity reward) | – | RSSM | Online | LiDAR navigation | Low. Shows the KL is a meaningful signal |

### 2.2 Found only as citations; read these in week 1

- Zhang et al. (2026): early termination of CEM on LeWM (cited as ref. 27 in the SCR paper). **Potentially close; find it.**
- Magnino & Prorok (2026): "Learning Robot Metareasoning: Adaptive Computation Budgets for Real-Time Control" ([ResearchGate listing](https://www.researchgate.net/publication/416254543_Learning_Robot_Metareasoning_Adaptive_Computation_Budgets_for_Real-Time_Control); not read). An RL budget policy for navigation, quadrotors and manipulation.
- Sparse Imagination (variance-based rollout dropping), cited in SOAR.
- Budd, Lacerda, Hawes, "Stop! Planner Time", AAAI 2024 (metareasoning with performance profiles).

### 2.3 Foundational work to cite (IDs from memory; verify)

PlaNet (arXiv 1811.04551) · Dreamer (1912.01603) · DreamerV3 (2301.04104) · TD-MPC2 (2310.16828) · PETS (1805.12114) · iCEM (2008.06389) · rliable / Agarwal et al. 2021 (2108.13264) · Hamrick et al., Metacontrol (1705.02670).

### 2.4 Ongoing novelty check (owner: all; every Monday, 20 minutes)

Search arXiv (cs.LG, cs.RO, last 7 days) and Google Scholar for: `adaptive CEM iterations`, `planning budget world model`, `selective search world model`, `RSSM uncertainty planning`, `value of computation MPC`. Add every hit to the table in §2.1. If a paper appears that does online RSSM + uncertainty gating + counterfactual labels, stop and re-scope the same week.

---

## 3. Method

### 3.1 Base agent: PlaNet (RSSM + CEM)

Write a compact PyTorch implementation, about 600–900 lines. Use Kaixhin/PlaNet (GitHub) and the paper's appendix as references, but do not depend on old repos. They target pre-2021 MuJoCo/dm_control and will cost more time to fix than to rewrite.

Starting settings (from the paper's appendix as we recall it; **check each value against the paper before the first run**):

| Setting | Value |
|---|---|
| Image | 64×64 RGB, pixel values scaled to [-0.5, 0.5], 5-bit quantization + noise as in the paper |
| Deterministic state (GRU) | 200 |
| Stochastic state | 30, diagonal Gaussian, min std 0.1 |
| Batch | 50 sequences × length 50 |
| Loss | image NLL + reward NLL + KL(posterior‖prior), free nats = 3 |
| Optimizer | Adam, lr 1e-3, eps 1e-4, grad clip 1000 |
| Data | 5 random seed episodes, then 1 episode collected after every 100 gradient updates |
| Exploration noise | Gaussian, std 0.3 added to the planned action during collection |
| CEM | horizon 12, **10 iterations**, 1000 candidates, top-100 elites |
| Action repeat | cartpole 8, reacher 4, cheetah 4 (paper's values; verify) |
| Overshooting | **off** (the paper's RSSM results do not depend on it; Dreamer dropped it) |

**Sanity gate (must pass before §3.3):** cartpole-swingup reaches a return clearly in line with Table 1 of the PlaNet paper within the episode budget, on 2 seeds. If it does not, fix the base agent first. Nothing else is meaningful until this passes.

### 3.2 Exact counterfactual labels (core contribution 3)

At sampled states during evaluation episodes:

1. Snapshot the **environment** and the **agent's belief** (deterministic state h_t, posterior sample s_t, previous action).
2. For each budget k ∈ {1, 2, 4, 6, 10}, and for each of 3 CEM random seeds:
   - restore the snapshot;
   - choose the action at this step with k CEM iterations;
   - then continue for M = 30 decisions with the **same fixed default planner** (Fixed-10);
   - record the M-step return R_k.
3. Value of computation: VOC_k(state) = mean R_k − mean R_1. Binary label for the gate: `needs_more = (R_10 − R_2) > δ`, where δ = 1 standard deviation of the CEM-seed noise at that state.

```python
# Environment cloning – dm_control
import copy
snapshot = {
    "physics": env.physics.get_state().copy(),
    "step_count": env._step_count,
    # Task-specific model fields set at reset are NOT part of physics state!
    # e.g. reacher target position:
    "target": env.physics.named.model.geom_pos["target"].copy(),
}
def restore(env, snap):
    with env.physics.reset_context():
        env.physics.set_state(snap["physics"])
        env.physics.named.model.geom_pos["target"][:] = snap["target"]
    env._step_count = snap["step_count"]

# Belief cloning – just clone tensors
belief_snap = (h.clone(), s.clone(), prev_action.clone())
```

**Required unit test (owner: Sadman):** from a restored snapshot, replaying the same action sequence must give **bit-identical rewards and images** (within float tolerance) for every task we use. Check each task for fields set at reset that sit outside the physics state, such as reacher's target position.

Cost estimate: 200 states × 5 budgets × 3 seeds × 30 decisions = 90k planning calls per checkpoint. Time this in week 3 and cut the number of states if needed.

### 3.3 Gate features (computed at every step)

Run CEM for k₀ = 2 iterations, then compute:

| Group | Feature | Source |
|---|---|---|
| RSSM uncertainty (**ours**) | KL(posterior‖prior) at the current filtering step | Model |
| | Std of the predicted H-step return of the current mean plan across S = 16 stochastic latent rollouts | Model |
| | Mean prior std along the mean plan's imagined trajectory | Model |
| Planner statistics (SCR-style baseline) | Shift of the first action's mean from iteration 1 to 2; elite return improvement; std of the elites' first actions | Planner |
| OOD (Fast-TD-MPC-style baseline) | Mahalanobis distance of (h, s) to the training-batch latents | Model |
| Context | Predicted return level; time step in the episode | Both |

Gate types:
- **G-rule:** stop after 2 iterations if the return std < τ (label-free, a single threshold).
- **G-logit:** logistic regression on the features above, trained on counterfactual labels from §3.2.
- **G-logit-noRSSM:** the same, without the RSSM uncertainty group. This is the key ablation for RQ2.

Decision: stop at 2 iterations, or continue to 10. A three-level version {2, 4, 10} is optional.

### 3.4 Baselines (all must use the same trained models and the same initial states)

1. Fixed-k for k ∈ {1, 2, 4, 6, 10}. These give the Pareto frontier.
2. Random gate with the same average cost as each gated method.
3. Standard CEM convergence stop: stop when the elite std < ε.
4. SCR-style gate (= G-logit-noRSSM).
5. SufficientPlan-style certified fixed budget: the smallest k whose return is within 2% of Fixed-10 on development episodes.
6. Mahalanobis OOD gate.
7. Optional: AdaReP-style plan reuse (skip planning when the observed latent stays close to the predicted latent).

### 3.5 Online training with the gate (RQ4)

Train three arms from scratch: Fixed-10 (PlaNet), the best gate from §3.3 used **during data collection**, and Fixed-k at the gate's matched average cost. Compare learning curves, final return, and total wall-clock.

---

## 4. Experimental protocol

- **Tasks:** cartpole-swingup and reacher-easy (core, cheap); cheetah-run (third task for RQ3, if compute allows). All from pixels.
- **Seeds:** 5 per configuration for training. Evaluation uses **paired** initial states: the same `task_kwargs={'random': seed}` list for every method.
- **Checkpoints for RQ1–RQ3:** save at 25%, 50% and 100% of training. Run the counterfactual and gate analyses at each.
- **Metrics:**
  - Return (10 eval episodes per checkpoint per seed).
  - Compute: mean CEM iterations per step, model transitions per step, wall-clock ms per step (on the same GPU type, noted in every table).
  - Gate quality: AUROC and Brier score against counterfactual labels.
  - Pareto curves of return against compute.
- **Statistics:** use the IQM with 95% stratified bootstrap CIs via `rliable`, and paired bootstrap for method differences. Claim "better" only when the CI of the paired difference excludes 0. Report every run, including failed ones.
- **Splits:** fit gate thresholds and logistic weights on development seeds 0–1; report only on seeds 2–4. Freeze the gate before you look at test results.

### Run budget

| Experiment | Runs | Notes |
|---|---|---|
| Base PlaNet, 2 core tasks × 5 seeds | 10 training runs | Reused for RQ1–RQ3 |
| Deterministic-only control, 2 tasks × 3 seeds | 6 training runs | RQ2 control |
| cheetah-run × 5 seeds | 5 training runs | Optional |
| RQ4: 2 extra arms × 2 tasks × 3 seeds | 12 training runs | Gate during training |
| Counterfactual + gate evaluation | evaluation only | ~1–3 GPU-h per checkpoint (time it) |

**Total: about 28–33 training runs.** Time one cartpole run in week 2. If one run takes more than about 8 GPU-hours, reduce candidates to 500 and the episode budget, and **state this in the paper**.

---

## 5. Running on Kaggle

### 5.1 Limits (third-party sources, Sep 2026; check your own account's settings page)

- GPU: 1× P100 16 GB or 2× T4.
- Session: up to 12 h.
- Weekly GPU quota: about 30 h per account (it varies; read the number from your account settings).
- **One account per person.** Kaggle's terms forbid multiple accounts. Three members give about 90 GPU-h per week.

### 5.2 Notebook setup cell

```bash
!pip install -q "mujoco" "dm_control" "rliable"
import os
os.environ["MUJOCO_GL"] = "egl"          # set BEFORE importing dm_control
# fallback if EGL fails:  os.environ["MUJOCO_GL"] = "osmesa"
#   (needs: !apt-get install -y libosmesa6 ; CPU rendering, slower but fine at 64x64)
from dm_control import suite
env = suite.load("cartpole", "swingup", task_kwargs={"random": 0})
img = env.physics.render(height=64, width=64, camera_id=0)
print(img.shape)   # (64, 64, 3) – if this works, rendering is OK
```

**First task (week 1, owner: Sadman):** confirm that EGL rendering works on a Kaggle GPU session. Record the render time per frame for EGL and OSMesa.

### 5.3 Workflow rules

1. **Code lives in a GitHub repo.** The notebook only runs `git clone`, installs packages, and calls `python train.py --config configs/xxx.yaml`. Never develop inside notebooks.
2. **Use "Save Version → Save & Run All (Commit)".** Runs then execute in the background without a browser open and keep their outputs.
3. **Every run must resume.** Save a checkpoint (model, optimizer, replay buffer, RNG states, episode counter) every 30 minutes to `/kaggle/working/ckpt/`. To continue in a new session, attach the previous version's output as an input dataset and start with `--resume`.
4. **2× T4:** run two seeds in parallel, one per GPU (`CUDA_VISIBLE_DEVICES=0` and `=1` in two background processes).
5. **Replay buffer size:** store images as `uint8`. 64×64×3 × 1000 steps / action repeat × 500 episodes ≈ 0.75–1.5 GB. Fine on disk; compress with `np.savez_compressed` when checkpointing.
6. **Log** to CSV plus TensorBoard event files in `/kaggle/working/logs/`. Optionally use Weights & Biases with a Kaggle secret.
7. **Fix all seeds** (Python, NumPy, torch, env) and log `torch.__version__`, `mujoco.__version__`, and the GPU type in every run.

### 5.4 Repository layout

```
planet-gated/
├── configs/            # yaml per task / experiment
├── planet/
│   ├── envs.py         # dm_control wrapper, action repeat, pixel preprocessing, clone/restore
│   ├── buffer.py       # episode replay buffer (uint8)
│   ├── models.py       # encoder, decoder, RSSM, reward head
│   ├── train.py        # model learning loop
│   ├── cem.py          # CEM planner, exposes per-iteration stats
│   ├── gates.py        # G-rule, G-logit, baselines
│   └── features.py     # KL, return-spread, elite stats, Mahalanobis
├── scripts/
│   ├── train.py        # entry point with --resume
│   ├── counterfactual.py
│   ├── eval_gates.py
│   └── analyze.py      # rliable plots, Pareto curves
├── tests/              # clone/restore determinism, shapes, CEM sanity
└── notebooks/kaggle_run.ipynb
```

---

## 6. Work split

| Member | Owns | Deliverables |
|---|---|---|
| **Sarker Sadman Saalim** | Environment, data, infrastructure | `envs.py` with clone/restore and its determinism test, `buffer.py`, encoder/decoder, Kaggle notebook, checkpoint/resume, run scheduling across the 3 accounts |
| **Md. Azmine Amin Mormo** | World model | RSSM, training loop, deterministic-only variant, multi-step prediction diagnostics, RSSM uncertainty features (KL, return spread, prior std) |
| **Md Sakib Sarker** | Planner and evaluation | CEM with iteration statistics, all gates and baselines, counterfactual script, `rliable` analysis, Pareto plots |
| **All** | | Weekly novelty check (§2.4), paper writing, internal review |

---

## 7. Implementation deadline: 8 Dec 2026 (14 days)

### Scope that fits 14 days

| Keep (must be done by 8 Dec) | Cut, or after 8 Dec only |
|---|---|
| PlaNet on cartpole-swingup + reacher-easy, **3 seeds each** | 5 seeds (add later if quota is left) |
| Counterfactual labels at 2 checkpoints (50% and 100% of training) | Third checkpoint, cheetah-run |
| RQ1–RQ3 evaluated **offline** from the counterfactual data (`analyze_gates.py`) | RQ4 (gate during training): future work |
| Online confirmation of the gates at test time (`eval_online.py`) | AdaReP / SufficientPlan baselines (fixed-k already covers SufficientPlan's idea) |
| Deterministic-only control: cartpole, 2 seeds | Deterministic control on reacher |

The compute budget, about 3 accounts × ~30 GPU-h/week × 2 weeks, allows roughly 16 training runs if both T4s run in parallel in every session.

### Day-by-day plan

| Date | Sadman (env, infra, runs) | Azmine (model) | Sakib (planner, gates, analysis) | Checkpoint |
|---|---|---|---|---|
| **Tue 24 Nov** | Push repo to GitHub; Kaggle accounts verified; run notebook cells 2–4 | Check hyperparameters against the PlaNet appendix; review `models.py` | Review `cem.py`, `agent.py`; read Zhang et al. + Magnino & Prorok (novelty check) | Rendering + clone test pass |
| **Wed 25 Nov** | Smoke test → **launch cartpole s0, s1** (one account, 2 GPUs) | Watch losses in `log.csv` (img_loss falls, kl ≈ free nats early) | Smoke-test `counterfactual.py` on the smoke-run model with tiny settings | Real runs started |
| **Thu 26 Nov** | Launch **reacher s0, s1** (2nd account); **cartpole s2 + deterministic cartpole s0** (3rd account) | Fix any model bug found in the first curves; restart runs if needed | Smoke-test `analyze_gates.py` and `eval_online.py` on the smoke data | 6 runs going |
| **Fri 27 – Sat 28 Nov** | Resume runs that hit 11 h; launch reacher s2 + deterministic cartpole s1 | **Sanity check:** cartpole eval return climbing toward the paper's value? | Start counterfactuals on the first `model_ep250.pt` files | **Go/no-go:** if cartpole is not learning by Sat, everyone debugs the base agent |
| **Sun 29 Nov – Tue 1 Dec** | Keep runs alive; collect outputs into one Kaggle dataset | Multi-step prediction plot (open-loop image/reward error vs horizon) for the paper | Counterfactuals on final models as they finish | All training finished by **Tue 1 Dec** |
| **Wed 2 – Thu 3 Dec** | Run remaining counterfactual jobs (spread over 3 accounts) | Counterfactuals for deterministic models (RQ2 control) | `analyze_gates.py` per task and checkpoint → RQ1/RQ2/RQ3 numbers | **RQ1 check:** is the gain concentrated? If not → characterization paper |
| **Fri 4 – Sat 5 Dec** | Run `eval_online.py` for all models | Figures: learning curves, KL-vs-gain scatter | IQM + bootstrap CIs (`rliable`) over seeds; Pareto figure | All numbers in tables |
| **Sun 6 – Mon 7 Dec** | Buffer for reruns and failures | Write method section | Write results section | |
| **Tue 8 Dec** | Freeze code, tag the repo, archive all outputs | | | **Implementation complete** |

**Rule:** a run that crashes is restarted the same day from its last `ckpt.pt`. Never leave a GPU idle while a session is open.

---

## 8. Paper plan

- **Working title:** *Planning Only as Hard as Needed: Uncertainty-Gated Search for Online Latent-Dynamics Agents*
- **Figures:** (1) distribution of the value of computation over states, at 3 training stages; (2) gate ROC curves, RSSM signals vs planner signals; (3) return-vs-compute Pareto curves with all baselines; (4) learning curves for RQ4; (5) example frames where the gate asked for more search.
- **Target journals (Q1, check the current Scimago quartile for your subject area):** *Neural Networks*, *IEEE TNNLS*, *Pattern Recognition*, *Neurocomputing*, *Engineering Applications of AI*. Post an arXiv preprint first to establish priority.
- **Honest limitations to state:** small number of tasks; reduced scale compared with the paper; simulation only; CEM only (no MPPI); the gate is fit per task.

---

## 9. Open questions to settle in week 1

- [ ] Find and read Zhang et al. 2026 (early CEM termination on LeWM). Does it use model uncertainty?
- [ ] Read Magnino & Prorok 2026. Is it per step, and with a learned model?
- [ ] Confirm every hyperparameter in §3.1 against the PlaNet appendix.
- [ ] Check the actual weekly GPU quota on each member's Kaggle account.
- [ ] Decide whether the course deadline allows all 12 weeks. If not, drop RQ4 first, then cheetah-run.

---

## Sources

Read for this guideline (Nov 2026):
- https://arxiv.org/abs/2611.24470 · https://arxiv.org/abs/2610.08350 · https://arxiv.org/abs/2611.27639 · https://arxiv.org/abs/2606.23079 · https://arxiv.org/abs/2609.32591 · https://arxiv.org/abs/2607.10203 · https://arxiv.org/abs/2610.37891 · https://arxiv.org/abs/2607.16421 · https://arxiv.org/abs/2606.31132 · https://arxiv.org/abs/2512.00005

Search results only (not opened):
- Magnino & Prorok 2026: https://www.researchgate.net/publication/416254543_Learning_Robot_Metareasoning_Adaptive_Computation_Budgets_for_Real-Time_Control
- Kaggle limits (third-party): https://gpuperhour.com/blog/free-cloud-gpus-and-credits
- MuJoCo headless rendering: https://docs.pytorch.org/rl/stable/reference/generated/knowledge_base/MUJOCO_INSTALLATION.html
