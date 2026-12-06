"""Rewrite a ckpt.pt with the replay buffer zlib-compressed (train.py reads both formats).

  python scripts/compress_ckpt.py runs/cartpole-swingup_s0/ckpt.pt out/cartpole-swingup_s0/ckpt.pt
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from planet.buffer import pack_episodes

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
ck["buffer"] = pack_episodes(ck["buffer"])
os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
torch.save(ck, dst)
print(f"{src}: {os.path.getsize(src) / 1e6:.0f} MB -> {dst}: {os.path.getsize(dst) / 1e6:.0f} MB, "
      f"episode {ck['state']['episode']}, {len(ck['buffer'])} buffer episodes")
