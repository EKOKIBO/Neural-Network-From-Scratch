import numpy as np
from tinynn.activations import ReLU, Sigmoid

def test_relu_forward():
    relu = ReLU()
    x = np.array([[-1.0, 0.0, 1.0, 2.0]])
    expected = np.array([[0.0, 0.0, 1.0, 2.0]])
    out = relu.forward(x)
    np.testing.assert_array_equal(out, expected)

def test_relu_backward():
    relu = ReLU()
    x = np.array([[-1.0, 0.0, 1.0]])
    grad = np.array([[0.5, 0.5, 0.5]])
    relu.forward(x)
    expected_grad = np.array([[0.0, 0.0, 0.5]])
    out_grad = relu.backward(grad)
    np.testing.assert_array_equal(out_grad, expected_grad)

def test_sigmoid_forward():
    sigmoid = Sigmoid()
    x = np.array([[0.0]])
    expected = np.array([[0.5]])
    out = sigmoid.forward(x)
    np.testing.assert_array_almost_equal(out, expected)