from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class BaseEnv(ABC):
    """Minimal RL environment interface replacing Gymnasium."""

    action_space: Any = None
    observation_space: Any = None

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def seed(self, seed: int | None = None) -> int | None:
        self.rng = np.random.default_rng(seed)
        return seed

    @abstractmethod
    def reset(self, **kwargs) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        raise NotImplementedError
