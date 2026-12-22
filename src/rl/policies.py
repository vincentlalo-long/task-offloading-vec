import numpy as np


class GreedyPolicy:
    """Always pick argmax Q(s, a)."""

    def select_action(self, q_values: np.ndarray, rng: np.random.Generator | None = None) -> int:
        return int(np.argmax(q_values))


class EpsGreedyPolicy:
    """Fixed-epsilon greedy exploration policy."""

    def __init__(self, eps: float = 0.1):
        self.eps = float(eps)

    def select_action(self, q_values: np.ndarray, rng: np.random.Generator | None = None) -> int:
        n = q_values.shape[0]
        u = np.random.random() if rng is None else float(rng.random())
        if u < self.eps:
            return int(np.random.randint(0, n) if rng is None else rng.integers(0, n))
        return int(np.argmax(q_values))


class EpsGreedyHardDecayPolicy:
    """Step-wise hard epsilon decay policy."""

    def __init__(self, eps: float = 0.1, decay_step: float = 0.01, decay_interval: int = 7200, eps_min: float = 0.0):
        self.eps = float(eps)
        self.decay_step = float(decay_step)
        self.decay_interval = max(1, int(decay_interval))
        self.eps_min = float(eps_min)
        self._counter = 0

    def select_action(self, q_values: np.ndarray, rng: np.random.Generator | None = None) -> int:
        self._counter += 1
        if self._counter >= self.decay_interval:
            self._counter = 0
            self.eps = max(self.eps_min, self.eps - self.decay_step)
        n = q_values.shape[0]
        u = np.random.random() if rng is None else float(rng.random())
        if u < self.eps:
            return int(np.random.randint(0, n) if rng is None else rng.integers(0, n))
        return int(np.argmax(q_values))
