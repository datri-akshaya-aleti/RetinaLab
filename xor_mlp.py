import numpy as np
import torch
import torch.nn as nn

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])              # XOR truth table

# ---- Part 1: a single perceptron (same code as AND / OR) ----
rng = np.random.default_rng(42)
w = rng.normal(size=2)
b = 0.0
lr = 0.1


def predict(x):
    return int(x @ w + b >= 0)


print("PART 1: single perceptron")
for epoch in range(1, 101):
    errors = 0
    for xi, t in zip(X, y):
        err = t - predict(xi)
        if err != 0:
            w += lr * err * xi
            b += lr * err
            errors += 1
    if epoch in (1, 10, 50, 100):
        print(f"epoch {epoch:3d} | errors: {errors}")
print("predicted:", [predict(xi) for xi in X], "| expected:", list(y))

# ---- Part 2: an MLP with one hidden layer ----
print("\nPART 2: MLP (2 -> 4 -> 1)")
torch.manual_seed(42)
Xt = torch.tensor(X, dtype=torch.float32)
yt = torch.tensor(y, dtype=torch.float32).view(-1, 1)

model = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1), nn.Sigmoid())
loss_fn = nn.BCELoss()
opt = torch.optim.Adam(model.parameters(), lr=0.05)

for epoch in range(1, 501):
    opt.zero_grad()
    loss = loss_fn(model(Xt), yt)
    loss.backward()
    opt.step()
    if epoch % 100 == 0:
        print(f"epoch {epoch:3d} | loss: {loss.item():.4f}")

with torch.no_grad():
    prob = model(Xt).view(-1)
print("\nx1 x2 | actual | probability | predicted")
for xi, t, p in zip(X, y, prob):
    print(f" {xi[0]}  {xi[1]} |   {t}    |   {p:.3f}     |    {int(p > 0.5)}")