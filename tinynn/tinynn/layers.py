import numpy as np
from typing import Any

class Dense:
    def __init__(self, input_size: int, neurons: int, activation: Any) -> None:
        self.weights = np.random.randn(input_size, neurons) * np.sqrt(2.0 / input_size)
        self.bias = np.zeros((1, neurons))
        self.activation = activation 
        self.input: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.input = x
        return self.activation.forward(x @ self.weights + self.bias)
    
    def backward(self, gradient: np.ndarray, learning_rate: float) -> np.ndarray:
        if self.input is None: raise ValueError("Call forward() first")
        
        gradient = self.activation.backward(gradient)
        d_weights = self.input.T @ gradient
        d_bias = np.sum(gradient, axis=0, keepdims=True)
        
        gradient_input = gradient @ self.weights.T
        self.weights -= learning_rate * d_weights
        self.bias -= learning_rate * d_bias
        
        return gradient_input