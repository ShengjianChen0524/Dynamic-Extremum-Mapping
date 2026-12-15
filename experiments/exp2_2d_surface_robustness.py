import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import null_space
from scipy.optimize import linprog, minimize
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

os.makedirs("img", exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "stix",
    "font.size": 10.5, "axes.linewidth": 1.1, "pdf.fonttype": 42
})

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

def run_experiment_2():
    # 1. 生成二维双月形非线性数据集 (M = 16 代表样本, m = 2)
    X_raw, y = make_moons(n_samples=16, noise=0.05, random_state=42)
    X = StandardScaler().fit_transform(X_raw)
    M, m = X.shape

    # 2. 单隐藏层网络 (m=2 -> l1=96 -> 1), 齐次增广输入吸收偏置
    rng = np.random.RandomState(42)
    l1 = 96
    W1 = rng.randn(l1, m + 1) * 1.6

    def hidden_features(pts):
        X_aug = np.hstack([pts, np.ones((pts.shape[0], 1))])
        H = sigmoid(X_aug @ W1.T)
        c = H * (1.0 - H)
        cp = c * (1.0 - 2.0 * H)
        Wx = W1[:, :m]  # (l1, 2)
        dH_dx1 = c * Wx[:, 0]
        dH_dx2 = c * Wx[:, 1]
        lap_H = cp * (Wx[:, 0] ** 2 + Wx[:, 1] ** 2)
        return H, dH_dx1, dH_dx2, lap_H

    H_tr, dH1, dH2, lap_H = hidden_features(X)

    # 3. SVD 求正交零空间 + HiGHS 线性规划锁定“前三步实用范式”特解 (HES)
    J = np.vstack([dH1, dH2])  # (2M, l1) = (32, 96)
    B = null_space(J, rcond=1e-12)
    d = B.shape[1]
    HB, lap_HB = H_tr @ B, lap_H @ B

    A_ub, b_ub = [], []
    for i in range(M):
        sgn = -1.0 if y[i] == 1 else 1.0
        # 阈值分离: logit >= 1.2 (h > 0.768) 或 <= -1.2 (h < 0.232)
        A_ub.append(np.hstack([sgn * HB[i], np.zeros(d)])); b_ub.append(-1.2)
        # 局部极值曲率: 正类局部极大 (lap <= -0.4), 负类局部极小 (lap >= 0.4)
        A_ub.append(np.hstack([-sgn * lap_HB[i], np.zeros(d)])); b_ub.append(-0.4)
    for j in range(d):
        r1 = np.zeros(2 * d); r1[j] = 1.0; r1[d + j] = -1.0
        r2 = np.zeros(2 * d); r2[j] = -1.0; r2[d + j] = -1.0
        A_ub.extend([r1, r2]); b_ub.extend([0.0, 0.0])

    res = linprog(np.hstack([np.zeros(d), np.ones(d)]), A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  bounds=[(-50.0, 50.0)] * d + [(0.0, 50.0)] * d, method="highs")
    assert res.success, f"HES LP failed: {res.message}"
    w2_hes = B @ res.x[:d]

    # 验证 HES 驻点精度
    h_hes_tr = sigmoid(H_tr @ w2_hes)
    c2 = h_hes_tr * (1.0 - h_hes_tr)
    grad_err = np.max(np.hypot(c2 * (dH1 @ w2_hes), c2 * (dH2 @ w2_hes)))
    print(f"HES Max Stationarity Error ||grad_x h||: {grad_err:.3e}")

    # 4. 训练同等输出幅值的常规斜坡插值模型 (Standard Slope Baseline, 无驻点约束)
    y_target = np.where(y == 1, 0.85, 0.15)
    res_base = minimize(lambda w: np.sum((sigmoid(H_tr @ w) - y_target) ** 2) + 1e-3 * np.sum(w ** 2),
                        x0=np.zeros(l1), method="BFGS")
    w2_base = res_base.x

    # 5. 各向同性输入微扰敏感度测试 & 双对数斜率拟合
    sigmas = np.logspace(-3, -0.6, 12)
    err_hes, err_base = [], []
    for sig in sigmas:
        noise = rng.randn(200, M, m) * sig
        X_pert = (X[None, :, :] + noise).reshape(-1, m)
        H_p, _, _, _ = hidden_features(X_pert)
        dh_hes = np.abs(sigmoid(H_p @ w2_hes).reshape(200, M) - h_hes_tr[None, :])
        dh_base = np.abs(sigmoid(H_p @ w2_base).reshape(200, M) - sigmoid(H_tr @ w2_base)[None, :])
        err_hes.append(np.mean(dh_hes))
        err_base.append(np.mean(dh_base))

    slope_hes = np.polyfit(np.log10(sigmas[:7]), np.log10(err_hes[:7]), 1)[0]
    slope_base = np.polyfit(np.log10(sigmas[:7]), np.log10(err_base[:7]), 1)[0]
    print(f"Log-Log Perturbation Decay Slope -> HES: {slope_hes:.2f} (O(||dx||^2)) vs. Standard: {slope_base:.2f} (O(||dx||))")

    # 绘制双栏出版级插图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    gx = np.linspace(-2.1, 2.1, 180)
    GX, GY = np.meshgrid(gx, gx)
    H_grid, _, _, _ = hidden_features(np.column_stack([GX.ravel(), GY.ravel()]))
    Z_grid = sigmoid(H_grid @ w2_hes).reshape(GX.shape)

    cf = ax1.contourf(GX, GY, Z_grid, levels=20, cmap="RdBu_r", alpha=0.88)
    ax1.contour(GX, GY, Z_grid, levels=[0.5], colors="black", linestyles="--", linewidths=1.3)
    plt.colorbar(cf, ax=ax1, fraction=0.046, pad=0.04, label="$h^{[2]}(x_1, x_2)$")
    ax1.scatter(X[y == 1, 0], X[y == 1, 1], c="#D90429", s=60, edgecolors="white", lw=0.9, label="Class 1 (Local Maxima)")
    ax1.scatter(X[y == 0, 0], X[y == 0, 1], c="#1D3557", s=55, marker="s", edgecolors="white", lw=0.9, label="Class 0 (Local Minima)")
    ax1.set_xlabel("Input Surface $x_1$"); ax1.set_ylabel("Input Surface $x_2$")
    ax1.set_title("(a) 2D Extremum Plateaus via HES"); ax1.legend(loc="lower left", fontsize=8.8)

    ax2.loglog(sigmas, err_base, "s--", color="#457B9D", lw=1.8, ms=5, label=f"Standard Model (Slope = {slope_base:.2f})")
    ax2.loglog(sigmas, err_hes, "o-", color="#D90429", lw=2.0, ms=5.5, label=f"HES Extremum Model (Slope = {slope_hes:.2f})")
    ax2.set_xlabel(r"Input Perturbation Radius $\sigma$ ($\Delta x \sim \mathcal{N}(0, \sigma^2 I)$)")
    ax2.set_ylabel(r"Mean Output Shift $\mathbb{E}[|h(x+\Delta x) - h(x)|]$")
    ax2.set_title("(b) Second-Order Flatness Robustness")
    ax2.grid(True, which="both", ls=":", alpha=0.45); ax2.legend(loc="upper left", fontsize=9.2)

    plt.tight_layout()
    plt.savefig("img/exp2_2d_robustness.pdf", bbox_inches="tight")
    plt.savefig("assets/exp2_2d_robustness.png", dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved ./img/exp2_2d_robustness.pdf")

if __name__ == "__main__":
    run_experiment_2()
