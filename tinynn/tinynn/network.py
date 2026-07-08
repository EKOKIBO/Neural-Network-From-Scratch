import numpy as np
from typing import List, Any

class Network:
    def __init__(self) -> None:
        self.layers: List[Any] = []

    def add(self, layer: Any) -> None:
        self.layers.append(layer)

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x
    
    def backward(self, gradient: np.ndarray, learning_rate: float) -> None:
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient, learning_rate)
    
    def train(self, loss_fn: Any, x: np.ndarray, y: np.ndarray, epochs: int, learning_rate: float, batch_size: int = 32) -> None:
        samples = len(x)
        
        for epoch in range(epochs):
            indices = np.random.permutation(samples)
            x_shuffled, y_shuffled = x[indices], y[indices]
            
            for i in range(0, samples, batch_size):
                x_batch = x_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]
                
                out = self.forward(x_batch)
                
                gradient = loss_fn.backward(y_batch, out)
                self.backward(gradient, learning_rate)
                
            if epoch % 1000 == 0:
                out = self.forward(x)
                loss = loss_fn.forward(y, out)
                print(f"Epoch {epoch} | Loss: {loss:.4f}")