"""Episode replay buffer. Images stored as uint8.

Alignment convention (used everywhere in this repo):
  obs[t]    = image at step t
  action[t] = action taken BEFORE obs[t] (action[0] = zeros)
  reward[t] = reward received for action[t] (reward[0] = 0)
"""
import numpy as np


class ReplayBuffer:
    def __init__(self):
        self.episodes = []

    def add(self, episode):
        assert episode["obs"].dtype == np.uint8
        self.episodes.append(episode)

    @property
    def num_steps(self):
        return sum(len(e["reward"]) - 1 for e in self.episodes)

    def sample(self, batch_size, length, rng):
        eps = [e for e in self.episodes if len(e["reward"]) >= length]
        assert eps, "no episode is long enough for the requested sequence length"
        obs, act, rew = [], [], []
        for i in rng.integers(len(eps), size=batch_size):
            e = eps[i]
            start = rng.integers(0, len(e["reward"]) - length + 1)
            sl = slice(start, start + length)
            obs.append(e["obs"][sl])
            act.append(e["action"][sl])
            rew.append(e["reward"][sl])
        # (B, L, ...) -> time-major (L, B, ...)
        return {
            "obs": np.stack(obs).swapaxes(0, 1),
            "action": np.stack(act).swapaxes(0, 1),
            "reward": np.stack(rew).swapaxes(0, 1),
        }


# ---- compressed storage of the buffer inside ckpt.pt (raw uint8 frames are ~1.5 GB at 250k steps) ----
def pack_episodes(episodes, level=1):
    """Episodes -> same dicts with obs replaced by zlib bytes (lossless; DMC frames compress well)."""
    import zlib
    out = []
    for e in episodes:
        if "obs_z" in e:
            out.append(e); continue
        out.append({"obs_z": zlib.compress(np.ascontiguousarray(e["obs"]).tobytes(), level),
                    "obs_shape": e["obs"].shape, "action": e["action"], "reward": e["reward"]})
    return out


def unpack_episodes(episodes):
    """Inverse of pack_episodes; plain episodes pass through (old uncompressed checkpoints)."""
    import zlib
    out = []
    for e in episodes:
        if "obs_z" not in e:
            out.append(e); continue
        obs = np.frombuffer(zlib.decompress(e["obs_z"]), np.uint8).reshape(e["obs_shape"]).copy()
        out.append({"obs": obs, "action": e["action"], "reward": e["reward"]})
    return out
