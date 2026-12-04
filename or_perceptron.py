import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 1])              # AND truth table

rng = np.random.default_rng(42)
w = rng.normal(size=2)                   # one weight per input
b = 0.0                                  # bias
lr = 0.1                                 # learning rate


def predict(x):
    return int(x @ w + b >= 0)           # fires (1) if the weighted sum is 0 or more


for epoch in range(1, 21):
    errors = 0
    for xi, target in zip(X, y):
        err = target - predict(xi)
        if err != 0:                     # wrong answer, so nudge the weights
            w += lr * err * xi
            b += lr * err
            errors += 1
    print(f"epoch {epoch:2d} | errors: {errors} | w = {w.round(2)} | b = {round(b, 2)}")
    if errors == 0:
        break

print("\nx1 x2 | actual | predicted")
for xi, t in zip(X, y):
    print(f" {xi[0]}  {xi[1]} |   {t}    |    {predict(xi)}")