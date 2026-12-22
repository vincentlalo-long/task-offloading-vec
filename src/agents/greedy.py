import numpy as np
from .base import BaseAgent


class RandomAgent(BaseAgent):
    """Uniform random offloading baseline."""

    def select_action(self, state: np.ndarray) -> int:
        return int(self.rng.integers(0, self.action_dim))


class ShortestLatencyAgent(BaseAgent):
    """SL greedy baseline: pick the server with the lowest predicted latency."""

    def __init__(self, env, state_dim: int, action_dim: int, seed: int | None = None):
        super().__init__(state_dim, action_dim, seed=seed)
        self.env = env

    def select_action(self, state: np.ndarray) -> int:
        latencies = [self.env.predict_delay(a) for a in range(self.action_dim)]
        return int(np.argmin(latencies))


class ShortestToleranceAgent(BaseAgent):
    """ST greedy baseline: pick the server with the lowest predicted tolerance."""

    def __init__(self, env, state_dim: int, action_dim: int, seed: int | None = None):
        super().__init__(state_dim, action_dim, seed=seed)
        self.env = env

    def select_action(self, state: np.ndarray) -> int:
        deadline = self.env.current_deadline()
        best_action = 0
        best_extra = -np.inf
        for a in range(self.action_dim):
            lat = self.env.predict_delay(a)
            extra = min(0.0, deadline - lat)
            if extra > best_extra:
                best_extra = extra
                best_action = a
        return best_action
