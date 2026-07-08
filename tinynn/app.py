import streamlit as st
import numpy as np
from tinynn import Network, Dense, ReLU, Sigmoid, MSE

st.set_page_config(page_title="TinyNN Dashboard", page_icon="🧠")

st.title("TinyNN: Training Project")
st.write("A deep learning framework built from scratch in pure NumPy. Watch it solve the XOR problem in real-time.")

st.sidebar.header("Tune Hyperparameters")
epochs = st.sidebar.slider("Epochs", 1000, 20000, 5000, step=1000)
lr = st.sidebar.number_input("Learning Rate", 0.01, 1.0, 0.1)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

if st.button("Train Network"):
    net = Network()
    net.add(Dense(2, 8, ReLU()))
    net.add(Dense(8, 1, Sigmoid()))
    mse = MSE()
    
    # UI Elements
    progress_bar = st.progress(0)
    status_text = st.empty()
    chart_placeholder = st.empty()
    loss_history = []
    
    for epoch in range(epochs):
        out = net.forward(X)
        grad = mse.backward(y, out)
        net.backward(grad, lr)
        
        if epoch % (epochs // 100) == 0:
            loss = mse.forward(y, out)
            loss_history.append(loss)
            
            progress_bar.progress(epoch / epochs)
            status_text.text(f"Epoch: {epoch} | Loss: {loss:.4f}")
            chart_placeholder.line_chart(loss_history)
            
    progress_bar.progress(1.0)
    st.success("Training Complete!")
    
    st.subheader("Final Predictions")
    cols = st.columns(4)
    for i in range(4):
        pred = net.forward(X[i])
        cols[i].metric(
            label=f"Input: {X[i].tolist()}",
            value=f"{pred[0][0]:.3f}",
            delta=f"Expected: {y[i][0]}"
        )