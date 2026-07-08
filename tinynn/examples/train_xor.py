import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinynn import Network, Dense, ReLU, Sigmoid, MSE

def main():
    np.random.seed(42)
    
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    y = np.array([
        [0],
        [1],
        [1],
        [0]
    ])

    network = Network()
    network.add(Dense(2, 8, ReLU()))
    network.add(Dense(8, 1, Sigmoid()))

    mse = MSE()
    
    print("Training started...\n")
    network.train(loss_fn=mse, x=X, y=y, epochs=15000, learning_rate=0.05, batch_size=4)

    print("\nFinal Predictions:")
    print(np.round(network.forward(X), 3))

if __name__ == "__main__":
    main()