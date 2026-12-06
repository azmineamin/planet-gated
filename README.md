# planet-gated

A Dreamer agent (DreamerV3-style world model + actor-critic) on the DeepMind Control Suite from pixels, with an
iCEM planner on top and a **graded rating gate** that decides how many planner iterations each control step
gets. See [PROJECT_GUIDELINE.md](PROJECT_GUIDELINE.md) for the research plan.

## Changes after mentor feedback (4 Dec 2026)

| Mentor input | What changed | Reference |
|---|---|---|
| "Binary rating / binary exiting -> universal rating" | The gate no longer only chooses stop-at-k0 vs go-to-kmax from a binary label. Counterfactual returns are kept as a continuous rating for every budget; `RatingGate` regresses the value of computation VOC_k for each budget and picks `argmax_k VOC_k - lambda (k - k0)` with one universal price `lambda` per iteration. Binary gates stay as baselines. | `planet/gates.py`, `scripts/analyze_gates.py` |
| "CEM has flaws, use iCEM" | `planet/cem.py` replaced by `planet/icem.py`: colored noise (beta per task), population decay (gamma 1.25), elite keeping and shifting (30%), momentum (alpha 0.1), mean added in the last iteration, best-seen action executed. | Pinneri et al., CoRL 2020, arXiv 2008.06389 |
| "Use DreamerV2, or V3 if compute allows" | Gaussian PlaNet RSSM replaced by a DreamerV3-style model: 32x32 discrete latents (V2), 1% unimix, KL split into dynamics (1.0) / representation (0.1) losses with 1 nat free bits, symlog two-hot reward head, LayerNorm + SiLU. DreamerV3 actor-critic (critic two-hot, slow critic, percentile return normalisation). Size S fits a T4. | Hafner et al., arXiv 2301.04104 (V3), 2010.02193 (V2) |

Documented deviations: the actor uses dynamics backpropagation (DreamerV2's choice for continuous control)
instead of V3's REINFORCE; the continue head is omitted (DMC episodes have no terminal states); iCEM plan scores add
the critic value at the horizon and include a few actor rollouts (as in TD-MPC). Action repeat is 2 (Dreamer).

## Changes on 6 Dec 2026

| Change | What changed | Where |
|---|---|---|
| FP16 mixed precision | World-model loss, imagination and acting run under float16 autocast; one dynamic `GradScaler` per optimiser (unscaled before clipping). Softmax, KL, two-hot targets and losses stay float32. `--precision fp32` restores the old behaviour. | `scripts/train.py`, `planet/actor_critic.py`, `planet/agent.py` |
| Block-level iCEM | The gate decides once per block of B consecutive steps (B = 10, 15, 20) and the budget holds for the whole block; budget 0 = the actor for the whole block, so iCEM runs only in the blocks the gate pays for. Counterfactual labels are block-level: B steps with budget k, then 20 actor steps. Binary baseline = "iCEM in this block or not". The training-time iCEM evaluation now runs every 50 episodes. | `planet/agent.py`, `planet/gates.py`, `scripts/counterfactual.py`, `scripts/analyze_gates.py`, `scripts/eval_online.py` |
| Resume from checkpoints | cartpole-swingup (ep. 217) and reacher-easy (ep. 210) resume to 250k steps. Checkpoints store the replay buffer zlib-compressed (1.6 GB -> 0.4 GB); `scripts/compress_ckpt.py` converts old ones. | `scripts/train.py`, `planet/buffer.py` |
| rliable evaluation | IQM, median, mean, optimality gap with stratified bootstrap CIs, probability of improvement, performance profiles (Agarwal et al. 2021). Training logs the IQM of 10 actor evaluation episodes. Reacher-easy returns are bimodal, so the IQM is the headline metric. | `scripts/analyze.py`, `scripts/train.py` |

## Layout

| Part | File |
|---|---|
| DMC wrapper, action repeat, exact snapshot/restore | `planet/envs.py` |
| Replay buffer (uint8 images) | `planet/buffer.py` |
| World model: encoder, decoder, discrete RSSM, two-hot reward | `planet/models.py` |
| Actor-critic in imagination | `planet/actor_critic.py` |
| iCEM planner with per-iteration stats + gate hook | `planet/icem.py` |
| Agent: filtering, actor or planner, belief + planner snapshot | `planet/agent.py` |
| Gate features (RSSM uncertainty, planner stats, context) | `planet/features.py` |
| Gates: rule, binary logistic, graded rating | `planet/gates.py` |
| Training with checkpoint/resume + time limit | `scripts/train.py` |
| Counterfactual ratings for every budget | `scripts/counterfactual.py` |
| Offline RQ1/RQ2/RQ3 analysis + gate fitting | `scripts/analyze_gates.py` |
| Online paired evaluation | `scripts/eval_online.py` |
| Learning curve, open-loop predictions, GIF | `scripts/visualize.py` |
| Tests | `tests/test_env_clone.py`, `tests/test_smoke.py` |
| Kaggle notebooks | `notebooks/kaggle_blocks.ipynb` (resume + FP16 + block-level gates + rliable), `notebooks/kaggle_dreamer.ipynb` (first full pipeline), `notebooks/kaggle_run.ipynb` (training only) |
| rliable IQM / CIs / performance profiles over online results | `scripts/analyze.py` |
| Compress an old checkpoint's replay buffer | `scripts/compress_ckpt.py` |

## Run

Locally (CPU, a few minutes): `python tests/test_smoke.py` and `python tests/test_env_clone.py`.

On Kaggle, upload the repo as a private dataset and run `notebooks/kaggle_dreamer.ipynb` with **GPU T4 x2** and
Internet **On**. It trains two tasks in parallel, then runs counterfactuals, gate analysis, online evaluation and
figures within one 12 h session. To continue training in a new session, attach the previous output and pass
`--resume /kaggle/input/<name>/runs/<run>/ckpt.pt`.

## Conventions

- `obs[t]`, `action[t]` = action taken *before* `obs[t]`, `reward[t]` = reward for `action[t]` (`action[0]=0`, `reward[0]=0`).
- Budgets are iCEM iterations; budget 0 = the Dreamer actor alone. Default grid 0, 1, 2, 4, 6; gates compute features
  after k0 = 1 iteration. Block-level gates decide at t = 0, B, 2B, ... and hold the budget for B steps.
- Env seeds: train `seed`, eval `10000+seed`, counterfactual `20000+seed`, online eval `30000+episode`. Every method is
  evaluated on the same seeds (paired comparison).
- Every run writes `log.csv`, `config.txt` (args, torch version, GPU name), `ckpt.pt`, and `model_epN.pt`
  (world model + actor-critic weights) at 25/50/75/100% of training.
