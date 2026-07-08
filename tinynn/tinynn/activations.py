import numpy as np

class ReLU:
    def __init__(self) -> None:
        self.input: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.input = x
        return np.maximum(0, x)
        
    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.input is None: raise ValueError("Call forward() first")
        return gradient * (self.input > 0)

class Sigmoid:
    def __init__(self) -> None:
        self.output: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.output = 1 / (1 + np.exp(-x))
        return self.output
        
    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.output is None: raise ValueError("Call forward() first")
        return gradient * self.output * (1 - self.output)