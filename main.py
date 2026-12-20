"""Backpropagation by hand on a tiny network, using numpy only.

Network: 2 inputs -> 2 tanh hidden units -> 1 linear output.

    z1 = W1 x + b1      (2,)
    h  = tanh(z1)       (2,)
    a  = W2 . h + b2    scalar, linear output (yhat = a)
    L  = 0.5 * (a - y)^2            for one example
    J  = mean of L over the batch   for training

Targets are 0/1. The output is linear, so predictions are read as class 1
when yhat > 0.5. Everything is deterministic (fixed seed).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# A 2-2-1 net can stall in a local minimum on XOR (loss near 0.0625);
# seeds 1 and 2 do with these settings. Seed 3 converges.
SEED = 3
LR = 0.1
EPOCHS = 2000
EPS = 1e-6

X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = np.array([0.0, 1.0, 1.0, 0.0])


def init_params(seed):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.uniform(-1.0, 1.0, (2, 2)),
        "b1": rng.uniform(-1.0, 1.0, 2),
        "W2": rng.uniform(-1.0, 1.0, 2),
        "b2": rng.uniform(-1.0, 1.0, 1),
    }


def forward(p, x):
    z1 = p["W1"] @ x + p["b1"]
    h = np.tanh(z1)
    a = p["W2"] @ h + p["b2"][0]
    return z1, h, a


def loss_one(p, x, y):
    return 0.5 * (forward(p, x)[2] - y) ** 2


def step1_forward(p, x, y):
    print("=== Step 1: forward pass on one example ===")
    print(f"x = {x}, y = {y}")
    for name in ("W1", "b1", "W2", "b2"):
        print(f"{name} =\n{p[name]}")
    z1, h, a = forward(p, x)
    for i in range(2):
        print(
            f"z{i + 1} = W1[{i},0]*x0 + W1[{i},1]*x1 + b1[{i}] = "
            f"({p['W1'][i, 0]:.6f})*{x[0]} + ({p['W1'][i, 1]:.6f})*{x[1]} "
            f"+ ({p['b1'][i]:.6f}) = {z1[i]:.6f}"
        )
    for i in range(2):
        print(f"h{i + 1} = tanh(z{i + 1}) = {h[i]:.6f}")
    print(
        f"a = W2[0]*h1 + W2[1]*h2 + b2 = ({p['W2'][0]:.6f})*({h[0]:.6f}) "
        f"+ ({p['W2'][1]:.6f})*({h[1]:.6f}) + ({p['b2'][0]:.6f}) = {a:.6f}"
    )
    print(f"yhat = a = {a:.6f}  (linear output)")
    print(f"L = 0.5*(a - y)^2 = {0.5 * (a - y) ** 2:.6f}")


def step2_backward(p, x, y):
    print("\n=== Step 2: analytic gradients by the chain rule ===")
    z1, h, a = forward(p, x)
    g = {k: np.zeros_like(v) for k, v in p.items()}

    dL_da = a - y
    print(f"dL/da = a - y = {a:.6f} - {y} = {dL_da:.6f}")

    print("\nOutput layer:")
    for i in range(2):
        da_dw = h[i]
        g["W2"][i] = dL_da * da_dw
        print(
            f"dL/dW2[{i}] = dL/da * da/dW2[{i}] = {dL_da:.6f} * h{i + 1} "
            f"({da_dw:.6f}) = {g['W2'][i]:.6f}"
        )
    g["b2"][0] = dL_da * 1.0
    print(f"dL/db2 = dL/da * da/db2 = {dL_da:.6f} * 1 = {g['b2'][0]:.6f}")

    print("\nHidden layer:")
    for i in range(2):
        da_dh = p["W2"][i]
        dh_dz = 1.0 - h[i] ** 2
        dL_dh = dL_da * da_dh
        dL_dz = dL_dh * dh_dz
        k = i + 1
        print(f"Unit {k}:")
        print(f"  da/dh{k} = W2[{i}] = {da_dh:.6f}")
        print(f"  dL/dh{k} = dL/da * da/dh{k} = {dL_dh:.6f}")
        print(f"  dh{k}/dz{k} = 1 - h{k}^2 = {dh_dz:.6f}")
        print(f"  dL/dz{k} = dL/dh{k} * dh{k}/dz{k} = {dL_dz:.6f}")
        for j in range(2):
            dz_dw = x[j]
            g["W1"][i, j] = dL_dz * dz_dw
            print(
                f"  dL/dW1[{i},{j}] = dL/dz{k} * dz{k}/dW1[{i},{j}] = "
                f"{dL_dz:.6f} * x{j} ({dz_dw}) = {g['W1'][i, j]:.6f}"
            )
        g["b1"][i] = dL_dz * 1.0
        print(f"  dL/db1[{i}] = dL/dz{k} * dz{k}/db1[{i}] = {dL_dz:.6f} * 1 = {g['b1'][i]:.6f}")
    return g


def step3_gradcheck(p, x, y, g):
    print("\n=== Step 3: numerical gradient check (central difference, eps=1e-6) ===")
    print(f"{'parameter':<10} {'analytic':>18} {'numerical':>18} {'abs diff':>12}")
    max_diff = 0.0
    for name, value in p.items():
        for idx in np.ndindex(value.shape):
            old = value[idx]
            value[idx] = old + EPS
            plus = loss_one(p, x, y)
            value[idx] = old - EPS
            minus = loss_one(p, x, y)
            value[idx] = old
            num = (plus - minus) / (2 * EPS)
            diff = abs(g[name][idx] - num)
            max_diff = max(max_diff, diff)
            label = f"{name}[{','.join(map(str, idx))}]"
            print(f"{label:<10} {g[name][idx]:>18.12f} {num:>18.12f} {diff:>12.3e}")
    assert max_diff < 1e-6, f"gradient check FAILED, max diff {max_diff:.3e}"
    print(f"max abs diff = {max_diff:.3e} < 1e-6 : PASS")


def batch_loss_and_grads(p, X, Y):
    n = len(X)
    Z = X @ p["W1"].T + p["b1"]            # (n, 2)
    H = np.tanh(Z)                         # (n, 2)
    A = H @ p["W2"] + p["b2"][0]           # (n,)
    loss = 0.5 * np.mean((A - Y) ** 2)
    dA = (A - Y) / n                       # dJ/da for each example
    dZ = np.outer(dA, p["W2"]) * (1 - H ** 2)
    grads = {
        "W1": dZ.T @ X,
        "b1": dZ.sum(axis=0),
        "W2": H.T @ dA,
        "b2": np.array([dA.sum()]),
    }
    return loss, grads, A


def step4_train(p):
    print("\n=== Step 4: full batch gradient descent on XOR ===")
    print(f"learning rate = {LR}, epochs = {EPOCHS}")
    checkpoints = {1, 10, 50, 100, 250, 500, 1000, 1500}
    history = []
    for epoch in range(EPOCHS):
        loss, grads, _ = batch_loss_and_grads(p, X, Y)
        history.append(loss)
        if epoch == 0:
            print(f"start      loss = {loss:.6e}")
        elif epoch in checkpoints:
            print(f"epoch {epoch:<4} loss = {loss:.6e}")
        for name in p:
            p[name] -= LR * grads[name]
    final_loss, _, preds = batch_loss_and_grads(p, X, Y)
    history.append(final_loss)
    print(f"final      loss = {final_loss:.6e}  (after {EPOCHS} epochs)")

    print("\nFinal predictions vs targets:")
    for x, y, yhat in zip(X, Y, preds):
        print(f"x = ({x[0]:.0f}, {x[1]:.0f})  target = {y:.0f}  prediction = {yhat:.6f}  class = {int(yhat > 0.5)}")
    assert np.all(np.abs(preds - Y) < 0.05), "XOR predictions are not close enough to targets"
    print("All 4 XOR patterns correct: PASS")
    return history


def step5_plot(history):
    bg, gold, fg = "#111111", "#d4a017", "#e8e8e8"
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.plot(np.arange(len(history)), history, color=gold, linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch", color=fg)
    ax.set_ylabel("Mean loss, 0.5 * squared error (log scale)", color=fg)
    ax.set_title("XOR training loss: 2-2-1 network, backprop by hand", color=fg)
    ax.tick_params(colors=fg, which="both")
    for spine in ax.spines.values():
        spine.set_color("#555555")
    ax.grid(True, color="#333333", linewidth=0.6)
    fig.tight_layout()
    fig.savefig("results.png", facecolor=bg)
    plt.close(fig)
    print("\n=== Step 5 ===")
    print("saved loss curve to results.png")


def main():
    np.set_printoptions(precision=6, suppress=True)
    p = init_params(SEED)
    # x = (1, 1): both inputs are nonzero, so no W1 gradient is trivially zero.
    x, y = X[3], Y[3]
    step1_forward(p, x, y)
    g = step2_backward(p, x, y)
    step3_gradcheck(p, x, y, g)
    history = step4_train(p)
    step5_plot(history)


if __name__ == "__main__":
    main()
