# planet-gated

A PlaNet agent (RSSM + CEM) on the DeepMind Control Suite from pixels. Base code for the uncertainty-gated planning project; see [PROJECT_GUIDELINE.md](PROJECT_GUIDELINE.md) for the research plan.

## Status

| Part | File | State |
|---|---|---|
| DMC wrapper, action repeat, clone/restore | `planet/envs.py` | written, **not yet run** |
| Replay buffer | `planet/buffer.py` | written, not yet run |
| Encoder, decoder, RSSM, reward model, loss | `planet/models.py` | written, not yet run |
| CEM planner with per-iteration stats + gate hook | `planet/cem.py` | written, not yet run |
| Agent (filtering + planning, belief snapshot) | `planet/agent.py` | written, not yet run |
| Training with checkpoint/resume + time limit | `scripts/train.py` | written, not yet run |
| Clone/restore determinism test | `tests/test_env_clone.py` | written, not yet run |
| Kaggle notebook | `notebooks/kaggle_run.ipynb` | written |
| RSSM uncertainty + planner features (§3.3) | `planet/features.py` | written, not yet run |
| Rule gate + logistic gates (§3.3) | `planet/gates.py` | written, not yet run |
| Counterfactual labels (§3.2) | `scripts/counterfactual.py` | written, not yet run |
| Offline RQ1/RQ2/RQ3 analysis + gate fitting | `scripts/analyze_gates.py` | written, not yet run |
| Online gate evaluation on paired episodes | `scripts/eval_online.py` | written, not yet run |
| Seed-level IQM / CIs with rliable, paper figures | `scripts/analyze.py` | **TODO (Sakib, 4–5 Dec)** |

The code only passed a Python syntax check; it has never been executed. Expect small bugs in the first run.

## Start here

1. Push this folder to a GitHub repo, then put the repo URL into cell 1 of `notebooks/kaggle_run.ipynb`.
2. On Kaggle: create a new notebook, upload the `.ipynb`, set Accelerator to **GPU T4 x2** and turn Internet **On**.
3. Run cells 1–4 interactively:
   - rendering works;
   - the clone test prints `OK` for all tasks;
   - the smoke test finishes.
4. Edit cell 5 to the task you want, then use **Save Version → Save & Run All (Commit)**. Two seeds run in the background for up to 11 h.
5. To continue a run in a new session: *Add Input* → the previous version's output, then add `--resume /kaggle/input/<name>/runs/<run>/ckpt.pt` to the command.

## Conventions

- `obs[t]`, `action[t]` = action taken *before* `obs[t]`, `reward[t]` = reward for `action[t]` (`action[0]=0`, `reward[0]=0`).
- Evaluation env seed = `10000 + seed`. Every method must be evaluated on the same seeds (paired comparison).
- Every run writes `log.csv`, `config.txt` (args, torch version, GPU name), `ckpt.pt`, and `model_epN.pt`.
