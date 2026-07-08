import numpy as np
from tinynn.layers import Dense
from tinynn.activations import ReLU

def test_dense_forward_shape():
    layer = Dense(input_size=3, neurons=4, activation=ReLU())
    x = np.random.randn(5, 3)
    out = layer.forward(x)
    assert out.shape == (5, 4)

def test_dense_backward_shape():
    layer = Dense(input_size=3, neurons=4, activation=ReLU())
    x = np.random.randn(5, 3)
    layer.forward(x)
    
    grad = np.random.randn(5, 4)
    grad_input = layer.backward(grad, learning_rate=0.01)
    
    assert grad_input.shape == (5, 3)
    assert layer.weights.shape == (3, 4)
    assert layer.bias.shape == (1, 4)