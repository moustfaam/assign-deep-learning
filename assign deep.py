import numpy as np

x = [1, 2, 3]

h = 0.0
c = 0.0

Wf, Wi, Wo, Wc = 0.7, 0.6, 0.5, 0.9
Uf, Ui, Uo, Uc = 0.4, 0.3, 0.2, 0.8
bf, bi, bo, bc = 0.1, 0.1, 0.1, 0.0


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def tanh(z):
    return np.tanh(z)


for xt in x:

    f = sigmoid(Wf*xt + Uf*h + bf)

    i = sigmoid(Wi*xt + Ui*h + bi)

    c_bar = tanh(Wc*xt + Uc*h + bc)

    c = f*c + i*c_bar

    o = sigmoid(Wo*xt + Uo*h + bo)

    h = o * tanh(c)

W_y = 1.2
b_y = 0.3

y_pred = W_y * h + b_y

print("Predicted next value:", round(y_pred, 2))
