"""Clone/restore must reproduce identical rewards and images. Run: python tests/test_env_clone.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from planet.envs import DMCEnv

TASKS = ["cartpole-swingup", "reacher-easy", "cheetah-run"]


def check(task):
    env = DMCEnv(task, seed=0)
    rng = np.random.default_rng(0)
    env.reset()
    for _ in range(10):
        env.step(rng.uniform(-1, 1, env.action_dim))
    snap = env.snapshot()
    actions = rng.uniform(-1, 1, (20, env.action_dim))

    def rollout():
        out = [env.step(a) for a in actions]
        return np.stack([o for o, _, _ in out]), np.array([r for _, r, _ in out])

    imgs1, rews1 = rollout()
    env.restore(snap)
    imgs2, rews2 = rollout()

    # Also restore into a *different* env instance (different reset randomness), like real branching does.
    other = DMCEnv(task, seed=123)
    other.reset()
    other.restore(snap)
    out3 = [other.step(a) for a in actions]
    imgs3 = np.stack([o for o, _, _ in out3]); rews3 = np.array([r for _, r, _ in out3])

    assert np.allclose(rews1, rews2), f"{task}: rewards differ after restore"
    assert np.abs(imgs1.astype(int) - imgs2.astype(int)).max() <= 1, f"{task}: images differ after restore"
    assert np.allclose(rews1, rews3), f"{task}: restore into another instance fails (missing model field?)"
    print(f"OK  {task}")


if __name__ == "__main__":
    for t in TASKS:
        check(t)
