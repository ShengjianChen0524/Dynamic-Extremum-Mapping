import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import null_space
from scipy.optimize import linprog
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

os.makedirs("img", exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "stix",
    "font.size": 10.5, "axes.linewidth": 1.1, "pdf.fonttype": 42
})

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

def compute_hes_init(X_anc, y_anc, W1, l2):
    """利用少量锚点样本一步解析求解输出层 W2 的 HES 零空间初始化"""
    M, m = X_anc.shape
    l1 = W1.shape[0]
    X_aug = np.hstack([X_anc, np.ones((M, 1))])
    H1 = sigmoid(X_aug @ W1.T)          # (M, l1)
    c1 = H1 * (1.0 - H1)                # (M, l1)
    Wx = W1[:, :m]                      # (l1, m)
    # 构建一阶驻点齐次方程组系数矩阵 J: (M*m, l1)
    J = (c1[:, :, None] * Wx[None, :, :]).transpose(0, 2, 1).reshape(M * m, l1)
    B = null_space(J, rcond=1e-12)
    d = B.shape[1]
    HB = H1 @ B

    W2_hes = np.zeros((l2, l1))
    for v in range(l2):
        A_ub, b_ub = [], []
        for i in range(M):
            sgn = -1.0 if y_anc[i] == v else 1.0
            A_ub.append(np.hstack([sgn * HB[i], np.zeros(d)])); b_ub.append(-1.2)
        for j in range(d):
            r1 = np.zeros(2 * d); r1[j] = 1.0; r1[d + j] = -1.0
            r2 = np.zeros(2 * d); r2[j] = -1.0; r2[d + j] = -1.0
            A_ub.extend([r1, r2]); b_ub.extend([0.0, 0.0])
        res = linprog(np.hstack([np.zeros(d), np.ones(d)]), A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                      bounds=[(-30.0, 30.0)] * d + [(0.0, 30.0)] * d, method="highs")
        W2_hes[v] = B @ res.x[:d]
    return W2_hes

def train_bp(X_tr, y_tr, X_te, y_te, W1_init, W2_init, epochs=150, lr=0.01):
    """标准 Adam 优化器训练单隐藏层 Sigmoid 网络"""
    W1, W2 = W1_init.copy(), W2_init.copy()
    m1, v1 = np.zeros_like(W1), np.zeros_like(W1)
    m2, v2 = np.zeros_like(W2), np.zeros_like(W2)
    b1, b2, eps = 0.9, 0.999, 1e-8

    M, m = X_tr.shape
    l2 = W2.shape[0]
    Y_oh = np.eye(l2)[y_tr]
    X_tr_aug = np.hstack([X_tr, np.ones((M, 1))])
    X_te_aug = np.hstack([X_te, np.ones((X_te.shape[0], 1))])

    loss_hist, acc_hist = [], []
    for t in range(1, epochs + 1):
        H1 = sigmoid(X_tr_aug @ W1.T)
        H2 = sigmoid(H1 @ W2.T)
        loss = 0.5 * np.mean(np.sum((H2 - Y_oh) ** 2, axis=1))
        loss_hist.append(loss)

        H2_te = sigmoid(sigmoid(X_te_aug @ W1.T) @ W2.T)
        acc_hist.append(np.mean(np.argmax(H2_te, axis=1) == y_te) * 100.0)

        dZ2 = (H2 - Y_oh) * H2 * (1.0 - H2) / M
        dW2 = dZ2.T @ H1
        dZ1 = (dZ2 @ W2) * H1 * (1.0 - H1)
        dW1 = dZ1.T @ X_tr_aug

        for W, dW, mw, vw in [(W1, dW1, m1, v1), (W2, dW2, m2, v2)]:
            mw[:] = b1 * mw + (1.0 - b1) * dW
            vw[:] = b2 * vw + (1.0 - b2) * (dW ** 2)
            m_hat = mw / (1.0 - b1 ** t)
            v_hat = vw / (1.0 - b2 ** t)
            W -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return np.array(loss_hist), np.array(acc_hist)



def run_experiment_3():
    digits = load_digits()
    X = StandardScaler().fit_transform(digits.data)
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    m, l1, l2 = X_tr.shape[1], 720, 10  # l1 = 720 > M_anc * m = 10 * 64 = 640

    seeds = [10, 20, 30, 40, 50]
    epochs = 150
    loss_rand, acc_rand, loss_hes, acc_hes = [], [], [], []

    for sd in seeds:
        rng = np.random.RandomState(sd)
        W1_0 = rng.randn(l1, m + 1) * np.sqrt(1.0 / (m + 1))
        W2_rand0 = rng.randn(l2, l1) * np.sqrt(1.0 / l1)

        # 每类抽取 1 个代表锚点 (M_anc = 10, 仅占训练集 0.7%)
        anc_idx = [rng.choice(np.where(y_tr == c)[0]) for c in range(l2)]
        W2_hes0 = compute_hes_init(X_tr[anc_idx], y_tr[anc_idx], W1_0, l2)

        lr_i, ac_i = train_bp(X_tr, y_tr, X_te, y_te, W1_0, W2_rand0, epochs=epochs, lr=0.01)
        lh_i, ah_i = train_bp(X_tr, y_tr, X_te, y_te, W1_0, W2_hes0, epochs=epochs, lr=0.01)
        loss_rand.append(lr_i); acc_rand.append(ac_i)
        loss_hes.append(lh_i); acc_hes.append(ah_i)

    loss_rand, acc_rand = np.array(loss_rand), np.array(acc_rand)
    loss_hes, acc_hes = np.array(loss_hes), np.array(acc_hes)

    print(f"Initial Test Acc -> Random Init: {acc_rand[:, 0].mean():.2f}% vs. HES Init: {acc_hes[:, 0].mean():.2f}%")
    print(f"Epoch 30 Test Acc -> Random + BP: {acc_rand[:, 30].mean():.2f}% vs. HES + BP: {acc_hes[:, 30].mean():.2f}%")
    print(f"Final Test Acc    -> Random + BP: {acc_rand[:, -1].mean():.2f}% ± {acc_rand[:, -1].std():.2f}% "
          f"vs. HES + BP: {acc_hes[:, -1].mean():.2f}% ± {acc_hes[:, -1].std():.2f}%")

    ep = np.arange(epochs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    for arr, col, ls, lbl in [(loss_rand, "#457B9D", "--", "Xavier Random Init + BP"),
                              (loss_hes, "#D90429", "-", "HES Null-Space Init + BP (Ours)")]:
        mu, sd_v = arr.mean(axis=0), arr.std(axis=0)
        ax1.plot(ep, mu, color=col, ls=ls, lw=2.0, label=lbl)
        ax1.fill_between(ep, mu - sd_v, mu + sd_v, color=col, alpha=0.18)
    ax1.set_xlabel("Backpropagation Epochs"); ax1.set_ylabel("Training MSE Loss")
    ax1.set_title("(a) Training Loss Convergence on UCI Digits")
    ax1.grid(True, ls=":", alpha=0.45); ax1.legend(loc="upper right", fontsize=9.2)

    for arr, col, ls, lbl in [(acc_rand, "#457B9D", "--", "Xavier Random Init + BP"),
                              (acc_hes, "#D90429", "-", "HES Null-Space Init + BP (Ours)")]:
        mu, sd_v = arr.mean(axis=0), arr.std(axis=0)
        ax2.plot(ep, mu, color=col, ls=ls, lw=2.0, label=lbl)
        ax2.fill_between(ep, mu - sd_v, mu + sd_v, color=col, alpha=0.18)
    ax2.set_xlabel("Backpropagation Epochs"); ax2.set_ylabel("Test Classification Accuracy (%)")
    ax2.set_title("(b) Test Generalization Trajectory (5 Seeds)")
    ax2.grid(True, ls=":", alpha=0.45); ax2.legend(loc="lower right", fontsize=9.2)

    plt.tight_layout()
    plt.savefig("img/exp3_hes_init_bp.pdf", bbox_inches="tight")
    plt.savefig("assets/exp3_hes_init_bp.png", dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved ./img/exp3_hes_init_bp.pdf")

if __name__ == "__main__":
    run_experiment_3()
