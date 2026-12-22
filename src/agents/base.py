from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np


class BaseAgent(ABC):
    """Common agent interface for greedy and RL offloading policies."""

    def __init__(self, state_dim: int, action_dim: int, seed: int | None = None):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.rng = np.random.default_rng(seed)
        self.training = True

    def set_eval(self, eval_mode: bool = True) -> None:
        self.training = not eval_mode

    @abstractmethod
    def select_action(self, state: np.ndarray) -> int:
        raise NotImplementedError

    def observe(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> float | None:
        return None

    def save(self, path: str | Path) -> None:
        pass

    def load(self, path: str | Path) -> None:
        pass
