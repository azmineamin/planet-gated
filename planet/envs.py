"""DeepMind Control Suite wrapper: pixels, action repeat, and exact clone/restore."""
import os
import sys

# Must be set before dm_control is imported. EGL = headless GPU rendering on Linux/Kaggle;
# on Windows (local testing) dm_control's default GLFW backend is used.
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from dm_control import suite

# Dreamer (V1-V3) uses action repeat 2 on every DMC task. PlaNet's per-task values were
# cartpole 8, reacher 4, cheetah 4, finger 2, cup 4, walker 2 (pass --action-repeat to use them).
ACTION_REPEAT = {
    "cartpole-swingup": 2,
    "reacher-easy": 2,
    "cheetah-run": 2,
    "finger-spin": 2,
    "cup-catch": 2,
    "walker-walk": 2,
}

# Model fields that some tasks randomize at reset (e.g. reacher's target position).
# They are NOT part of physics.get_state(), so clone/restore must copy them explicitly.
_MODEL_FIELDS = ("geom_pos", "geom_size", "body_pos", "body_quat", "site_pos")


class DMCEnv:
    def __init__(self, name, seed, img_size=64, action_repeat=None, episode_steps=1000):
        domain, task = name.split("-", 1)
        if domain == "cup":
            domain = "ball_in_cup"
        self.name = name
        self._env = suite.load(domain, task, task_kwargs={"random": seed})
        self.action_repeat = action_repeat or ACTION_REPEAT[name]
        self.img_size = img_size
        spec = self._env.action_spec()
        self.action_dim = spec.shape[0]
        self.action_low, self.action_high = spec.minimum, spec.maximum
        self.max_decisions = episode_steps // self.action_repeat
        self.camera_id = 2 if domain == "quadruped" else 0
        self._t = 0

    @property
    def physics(self):
        return self._env.physics

    def render(self):
        # MuJoCo returns a flipped view (negative strides); torch needs a contiguous copy.
        return np.ascontiguousarray(self.physics.render(self.img_size, self.img_size, camera_id=self.camera_id))

    def reset(self):
        self._t = 0
        self._env.reset()
        return self.render()

    def step(self, action):
        action = np.clip(action, self.action_low, self.action_high)
        reward = 0.0
        for _ in range(self.action_repeat):
            ts = self._env.step(action)
            reward += ts.reward or 0.0
            if ts.last():
                break
        self._t += 1
        done = ts.last() or self._t >= self.max_decisions
        return self.render(), reward, done

    # ---------- exact counterfactual branching ----------
    def snapshot(self):
        p = self.physics
        return {
            "physics": p.get_state().copy(),
            "model": {f: getattr(p.model, f).copy() for f in _MODEL_FIELDS},
            "step_count": self._env._step_count,
            "reset_next": self._env._reset_next_step,
            "t": self._t,
            "task_rng": self._env.task.random.get_state(),
        }

    def restore(self, snap):
        p = self.physics
        with p.reset_context():
            for f, v in snap["model"].items():
                getattr(p.model, f)[:] = v
            p.set_state(snap["physics"])
        self._env._step_count = snap["step_count"]
        self._env._reset_next_step = snap["reset_next"]
        self._t = snap["t"]
        self._env.task.random.set_state(snap["task_rng"])
