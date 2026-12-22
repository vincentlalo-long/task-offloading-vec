from pathlib import Path
import numpy as np

from src.agents import AODAIAgent, DQNAgent, RandomAgent, ShortestLatencyAgent, ShortestToleranceAgent
from src.rl import Box, Discrete, EpsGreedyHardDecayPolicy, ReplayBuffer
from src.vec import SimulationConfig, VecEnv

ROOT = Path(__file__).resolve().parent.parent


def test_rl_primitives():
    rng = np.random.default_rng(1)
    d = Discrete(5)
    b = Box(-1.0, 1.0, (4,))
    assert d.contains(d.sample(rng))
    assert b.contains(b.sample(rng))

    buf = ReplayBuffer(capacity=4, state_dim=3)
    for i in range(6):
        buf.push(np.full(3, i, dtype=np.float32), i % 3, -float(i), np.full(3, i + 1, dtype=np.float32), False)
    assert len(buf) == 4
    s, a, r, ns, dn = buf.sample(2, rng=rng)
    assert s.shape == (2, 3) and a.shape == (2,) and r.shape == (2,) and ns.shape == (2, 3) and dn.shape == (2,)

    pol = EpsGreedyHardDecayPolicy(eps=0.1, decay_step=0.05, decay_interval=2, eps_min=0.0)
    q = np.array([0.0, 1.0, 0.5])
    pol.select_action(q, rng=rng)
    pol.select_action(q, rng=rng)
    assert np.isclose(pol.eps, 0.05)


def test_greedy_agents_one_slot():
    cfg = SimulationConfig.from_yaml(ROOT / "configs/smoke.yaml")
    env = VecEnv(cfg, root_dir=ROOT, seed=123)
    for cls in (ShortestLatencyAgent, ShortestToleranceAgent):
        obs = env.reset(slot_idx=0, carry_queues=False)
        agent = cls(env, cfg.state_dim, cfg.action_dim, seed=1)
        done = False
        while not done:
            a = agent.select_action(obs)
            assert 0 <= a < cfg.action_dim
            obs, _, done, _ = env.step(a)

    obs = env.reset(slot_idx=0, carry_queues=False)
    agent = RandomAgent(cfg.state_dim, cfg.action_dim, seed=1)
    done = False
    while not done:
        obs, _, done, _ = env.step(agent.select_action(obs))


def test_dqn_family_one_slot_and_checkpoint(tmp_path):
    cfg = SimulationConfig.from_yaml(ROOT / "configs/smoke.yaml")
    env = VecEnv(cfg, root_dir=ROOT, seed=123)
    variants = [(False, False), (True, False), (False, True), (True, True)]
    for double, dueling in variants:
        agent = DQNAgent(
            state_dim=cfg.state_dim,
            action_dim=cfg.action_dim,
            buffer_capacity=200,
            warmup_steps=10,
            batch_size=16,
            train_interval=4,
            seed=123,
            double=double,
            dueling=dueling,
        )
        obs = env.reset(slot_idx=0, carry_queues=False)
        done = False
        losses = []
        while not done:
            a = agent.select_action(obs)
            next_obs, r, done, _ = env.step(a)
            if not done:
                loss = agent.observe(obs, a, r, next_obs, done)
                if loss is not None:
                    losses.append(loss)
            obs = next_obs
        assert len(losses) > 0
        assert all(np.isfinite(losses))

    ckpt = tmp_path / "dqn.pt"
    agent.save(ckpt)
    agent.load(ckpt)


def test_aodai_agent_volatile_ema_and_checkpoint(tmp_path):
    cfg = SimulationConfig.from_yaml(ROOT / "configs/smoke.yaml")
    env = VecEnv(cfg, root_dir=ROOT, seed=123)
    agent = AODAIAgent(
        state_dim=cfg.state_dim,
        action_dim=cfg.action_dim,
        buffer_capacity=200,
        warmup_steps=10,
        batch_size=16,
        train_interval=cfg.train_interval_aodai,
        expectation_krate=cfg.expectation_update_krate,
        seed=123,
    )
    obs = env.reset(slot_idx=0, carry_queues=False)
    done = False
    losses = []
    while not done:
        a = agent.select_action(obs)
        next_obs, r, done, _ = env.step(a)
        if not done:
            loss = agent.observe(obs, a, r, next_obs, done)
            if loss is not None:
                losses.append(loss)
        obs = next_obs
    assert len(losses) > 0
    assert all(np.isfinite(losses))
    assert agent._volatile_ema is not None and agent._volatile_ema.shape == (3,)
    ckpt = tmp_path / "aodai.pt"
    agent.save(ckpt)
    agent.load(ckpt)
