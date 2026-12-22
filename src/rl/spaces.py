import numpy as np


class Discrete:
    """Discrete action space {0, ..., n-1}."""

    def __init__(self, n: int):
        if n <= 0:
            raise ValueError("n must be positive")
        self.n = int(n)

    def sample(self, rng: np.random.Generator | None = None) -> int:
        if rng is None:
            return int(np.random.randint(0, self.n))
        return int(rng.integers(0, self.n))

    def contains(self, x: int) -> bool:
        return isinstance(x, (int, np.integer)) and 0 <= int(x) < self.n


class Box:
    """Continuous n-dimensional box space."""

    def __init__(self, low: float, high: float, shape: tuple[int, ...], dtype=np.float32):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.low = np.full(self.shape, low, dtype=self.dtype)
        self.high = np.full(self.shape, high, dtype=self.dtype)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        if rng is None:
            return np.random.uniform(self.low, self.high).astype(self.dtype)
        return rng.uniform(self.low, self.high).astype(self.dtype)

    def contains(self, x: np.ndarray) -> bool:
        arr = np.asarray(x)
        return arr.shape == self.shape and bool(np.all(arr >= self.low) and np.all(arr <= self.high))
