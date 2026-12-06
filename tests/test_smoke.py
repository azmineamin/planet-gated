"""Fast CPU checks of the Dreamer world model, actor-critic, iCEM and gates. Run: python tests/test_smoke.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from planet.actor_critic import ActorCritic
from planet.agent import Agent
from planet.buffer import pack_episodes, unpack_episodes
from planet.gates import RatingGate, RuleGate
from planet.icem import ICEM, colored_noise
from planet.models import SIZES, WorldModel

A = 2
torch.manual_seed(0)


def build(stochastic=True):
    model = WorldModel(A, stochastic=stochastic, size="XS")
    cfg = SIZES["XS"]
    ac = ActorCritic(model.rssm.feat_dim, A, cfg["units"], cfg["layers"], horizon=5)
    return model, ac


def test_twohot():
    model, _ = build()
    head = model.reward_head
    y = torch.tensor([-300.0, -1.5, 0.0, 0.3, 7.0, 950.0])
    enc = head.twohot(y)
    assert torch.allclose(enc.sum(-1), torch.ones(len(y)))
    dec = head.mean(torch.log(enc + 1e-12))
    assert torch.allclose(dec, y, rtol=1e-3, atol=1e-3), (dec, y)
    assert torch.allclose(head.mean(head(torch.randn(4, model.rssm.feat_dim))), torch.zeros(4), atol=1e-4)  # zero init


def test_colored_noise():
    for beta in (0.0, 0.25, 2.5):
        x = colored_noise(beta, 2000, 15, A, "cpu")
        assert x.shape == (2000, 15, A)
        assert abs(x.std().item() - 1) < 0.05
    x = colored_noise(2.5, 2000, 15, 1, "cpu")[..., 0]
    lag1 = (x[:, 1:] * x[:, :-1]).mean() / x.var()
    assert lag1 > 0.5, "beta=2.5 noise should be strongly correlated in time"


def test_training_step():
    for stochastic in (True, False):
        model, ac = build(stochastic)
        opt = torch.optim.Adam(model.parameters(), 1e-4)
        L, B = 8, 3
        batch = {"obs": torch.randint(0, 255, (L, B, 64, 64, 3), dtype=torch.uint8),
                 "action": torch.rand(L, B, A) * 2 - 1, "reward": torch.rand(L, B)}
        loss, logs, (h, s) = model.loss(batch)
        opt.zero_grad(); loss.backward(); opt.step()
        before = [p.clone() for p in model.parameters()]
        out = ac.update(model, h, s)
        assert all(torch.equal(a, b) for a, b in zip(before, model.parameters())), "AC step changed the model"
        assert np.isfinite(list(logs.values()) + list(out.values())).all(), (logs, out)


def test_icem_and_gates():
    model, ac = build()
    model.eval()
    agent = Agent(model, ac, A, "cpu", dict(horizon=6, iterations=4, population=40, elites=5, beta=2.5), 100)
    obs = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    for it in (0, 1, 4):
        a, info = agent.act(obs, iterations=it)
        assert a.shape == (A,) and np.abs(a).max() <= 1 and info["iterations"] == it
    # population decay
    _, stats, _ = agent.planner.plan(agent.h, agent.s, iterations=4)
    assert stats[0]["samples"] > stats[-1]["samples"]
    # gates: binary rule and graded rating
    rule = RuleGate(tau=-1.0, k0=1, kmax=4)  # always continue
    _, info = agent.act(obs, gate=rule, iterations=4)
    assert info["iterations"] == 4 and rule.target == 4
    names = ["kl", "ret_std"]
    rating = RatingGate(names, [0, 0], [1, 1], budgets=[1, 2, 4], coef=[[0, 0], [0, 0]],
                        intercept=[1.0, 1.5], lam=0.3)  # utilities: 0, 1-0.3, 1.5-0.9 -> choose 2
    _, info = agent.act(obs, gate=rating, iterations=4)
    assert info["iterations"] == 2, info["iterations"]


def test_block_gating():
    """Block-level decisions: one decision per block, budget 0 = actor for the whole block, k = fixed-k acting."""
    model, ac = build()
    model.eval()
    cfg = dict(horizon=6, iterations=4, population=40, elites=5, beta=2.5)
    obs = [np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(8)]
    names = ["kl", "ret_std"]
    # budgets 0, 1, 4 with k0 = 1: predicted VOC 0 -> 2.0, 4 -> 0.5; lam 0.1 -> utilities 2.1, 0, 0.2 -> actor
    actor_gate = RatingGate(names, [0, 0], [1, 1], budgets=[0, 1, 4], coef=[[0, 0], [0, 0]],
                            intercept=[2.0, 0.5], lam=0.1, k0=1)
    agent = Agent(model, ac, A, "cpu", cfg, 100)
    its, decisions = [], []
    for o in obs:
        _, info = agent.act(o, gate=actor_gate, iterations=4, block=4)
        its.append(info["iterations"]); decisions.append(info["decision"])
    assert decisions == [0, None, None, None, 0, None, None, None], decisions
    assert its == [1, 0, 0, 0, 1, 0, 0, 0], its  # only the k0 feature iterations at block starts
    # an actor block leaves no trace in the planner (warm start restored), like fixed-0 acting
    assert agent.planner.prev_mean is None
    # a gate that always picks kmax = 4 runs iCEM-4 at every step of the block
    rule = RuleGate(tau=-1.0, k0=1, kmax=4, low=0)
    agent.reset()
    its = [agent.act(o, gate=rule, iterations=4, block=4)[1]["iterations"] for o in obs]
    assert its == [4] * 8, its
    rule_low = RuleGate(tau=1e9, k0=1, kmax=4, low=0)  # never plans: actor blocks
    agent.reset()
    its = [agent.act(o, gate=rule_low, iterations=4, block=4)[1]["iterations"] for o in obs]
    assert its == [1, 0, 0, 0, 1, 0, 0, 0], its


def test_buffer_pack():
    eps = [{"obs": np.random.randint(0, 255, (11, 64, 64, 3), dtype=np.uint8),
            "action": np.random.rand(11, A).astype(np.float32), "reward": np.random.rand(11).astype(np.float32)}]
    back = unpack_episodes(pack_episodes(eps))
    assert np.array_equal(back[0]["obs"], eps[0]["obs"]) and np.array_equal(back[0]["reward"], eps[0]["reward"])
    assert unpack_episodes(eps)[0] is eps[0]  # old uncompressed checkpoints pass through


def test_snapshot_restore():
    model, ac = build()
    model.eval()
    agent = Agent(model, ac, A, "cpu", dict(horizon=6, iterations=3, population=40, elites=5), 100)
    obs = [np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(4)]
    agent.act(obs[0]); agent.act(obs[1])
    snap = agent.snapshot()
    runs = []
    for _ in range(2):
        agent.restore(snap)
        torch.manual_seed(5)
        runs.append(np.stack([agent.act(o)[0] for o in obs[2:]]))
    assert np.allclose(runs[0], runs[1]), "agent restore is not deterministic"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)
