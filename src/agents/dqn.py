from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.rl.policies import EpsGreedyHardDecayPolicy, GreedyPolicy
from src.rl.replay_buffer import ReplayBuffer
from .base import BaseAgent


class QNetwork(nn.Module):
    """MLP Q-network (128 -> 256 -> action_dim)."""

    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """Dueling head: Q = V(s) + A(s,a) - mean_a A(s,a)."""

    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
        )
        self.value = nn.Linear(256, 1)
        self.advantage = nn.Linear(256, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feature(x)
        value = self.value(feat)
        advantage = self.advantage(feat)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


def _build_network(state_dim: int, action_dim: int, dueling: bool) -> nn.Module:
    return DuelingQNetwork(state_dim, action_dim) if dueling else QNetwork(state_dim, action_dim)


class DQNAgent(BaseAgent):
    """DQN family (vanilla, Double, Dueling, D3QN) on a custom replay buffer."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.995,
        batch_size: int = 32,
        buffer_capacity: int = 5000,
        warmup_steps: int = 10,
        train_interval: int = 8,
        target_update_tau: float = 0.01,
        hard_update_every: int | None = None,
        eps_start: float = 0.1,
        eps_decay: float = 0.01,
        eps_decay_interval: int = 7200,
        eps_min: float = 0.0,
        seed: int | None = None,
        device: str | None = None,
        double: bool = False,
        dueling: bool = False,
        volatile_indices: tuple[int, ...] = (),
        expectation_krate: float = 0.9999,
    ):
        super().__init__(state_dim, action_dim, seed=seed)
        if seed is not None:
            torch.manual_seed(seed)

        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.warmup_steps = int(warmup_steps)
        self.train_interval = int(train_interval)
        self.soft_tau = float(target_update_tau)
        self.hard_update_every = None if not hard_update_every else int(hard_update_every)
        self.double = bool(double)
        self.dueling = bool(dueling)
        self.volatile_indices = tuple(int(i) for i in volatile_indices)
        self.expectation_krate = float(expectation_krate)
        self._volatile_ema: np.ndarray | None = None
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.q_net = _build_network(state_dim, action_dim, self.dueling).to(self.device)
        self.target_net = _build_network(state_dim, action_dim, self.dueling).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.HuberLoss()
        self.buffer = ReplayBuffer(capacity=buffer_capacity, state_dim=state_dim)
        self.train_policy = EpsGreedyHardDecayPolicy(
            eps=eps_start,
            decay_step=eps_decay,
            decay_interval=eps_decay_interval,
            eps_min=eps_min,
        )
        self.eval_policy = GreedyPolicy()
        self.total_steps = 0

    @torch.no_grad()
    def select_action(self, state: np.ndarray) -> int:
        s_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_vals = self.q_net(s_t).squeeze(0).cpu().numpy()
        policy = self.train_policy if self.training else self.eval_policy
        return policy.select_action(q_vals, rng=self.rng)

    def observe(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> float | None:
        if not self.training:
            return None
        if self.volatile_indices:
            sample_vol = np.asarray(state, dtype=np.float32)[list(self.volatile_indices)]
            if self._volatile_ema is None:
                self._volatile_ema = sample_vol.copy()
            else:
                k = self.expectation_krate
                self._volatile_ema = k * self._volatile_ema + (1.0 - k) * sample_vol
        self.buffer.push(state, action, reward, next_state, done=done)
        self.total_steps += 1
        if (
            self.total_steps <= self.warmup_steps
            or len(self.buffer) < self.batch_size
            or self.total_steps % self.train_interval != 0
        ):
            return None
        loss_val = self._train_step()
        self._update_target()
        return loss_val

    def _train_step(self) -> float:
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size, rng=self.rng)
        if self.volatile_indices and self._volatile_ema is not None:
            next_states = next_states.copy()
            next_states[:, list(self.volatile_indices)] = self._volatile_ema
        s_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        a_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        r_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        ns_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        d_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_pred = self.q_net(s_t).gather(1, a_t)
        with torch.no_grad():
            if self.double:
                next_actions = self.q_net(ns_t).argmax(dim=1, keepdim=True)
                q_next = self.target_net(ns_t).gather(1, next_actions)
            else:
                q_next = self.target_net(ns_t).max(dim=1, keepdim=True).values
            q_target = r_t + self.gamma * q_next * (1.0 - d_t)

        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def _update_target(self) -> None:
        if self.hard_update_every is not None:
            if self.total_steps % self.hard_update_every == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())
            return
        for tp, op in zip(self.target_net.parameters(), self.q_net.parameters()):
            tp.data.copy_(self.soft_tau * op.data + (1.0 - self.soft_tau) * tp.data)

    def save(self, path: str | Path) -> None:
        torch.save(self.q_net.state_dict(), path)

    def load(self, path: str | Path) -> None:
        self.q_net.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        self.target_net.load_state_dict(self.q_net.state_dict())


class AODAIAgent(DQNAgent):
    """Advantage-Oriented Dueling Actor-Insulator (AODAI) from IEEE IoTJ 2023."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        volatile_indices: tuple[int, ...] = (0, 1, 2),
        expectation_krate: float = 0.9999,
        train_interval: int = 6,
        **kwargs,
    ):
        kwargs.pop("double", None)
        kwargs.pop("dueling", None)
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            train_interval=train_interval,
            double=True,
            dueling=True,
            volatile_indices=volatile_indices,
            expectation_krate=expectation_krate,
            **kwargs,
        )
