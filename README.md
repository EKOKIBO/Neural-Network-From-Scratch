# TinyNN 

![Build Status](https://img.shields.io/badge/build-passing-brightgreen) ![Python](https://img.shields.io/badge/python-3.9+-blue) ![NumPy](https://img.shields.io/badge/NumPy-Strict-lightblue)

A micro, dependency-free deep learning framework built from scratch in pure Python and NumPy. 

I created this project to understand the calculus, linear algebra, and software architecture behind frameworks like PyTorch. 

## Features
* **Pure Math & NumPy:** No automated differentiation libraries used. All forward passes and backpropagation algorithms are derived and implemented by hand.
* **Modular Architecture:** Designed with scalable OOP principles. Custom layers (`Dense`), activations (`ReLU`, `Sigmoid`), and loss functions (`MSE`) can be chained together dynamically.
* **Mini-Batch Gradient Descent:** Fully supports batched dataset training.
* **Tested & Reliable:** High test coverage using `pytest` to handle floating-point precision edge cases.
* **Interactive UI:** Includes a Streamlit web application to test the model's predictions and tune hyperparameters in real-time.