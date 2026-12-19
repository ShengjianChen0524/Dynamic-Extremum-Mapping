import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src import get_activation_and_derivs, compute_hidden_derivatives, solve_hes_output_stage

os.makedirs(os.path.join(ROOT_DIR, "assets", "paper1"), exist_ok=True)
os.makedirs(os.path.join(ROOT_DIR, "img", "paper1"), exist_ok=True)
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.linewidth": 1.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def run_experiment_2():
    # 1. 生成二维双月形非线性数据集 (M = 16 代表样本, m = 2)
    X_raw, y = make_moons(n_samples=16, noise=0.05, random_state=42)
    X = StandardScaler().fit_transform(X_raw)
    M, m = X.shape

    # 2. 单隐藏层网络 (m=2 -> l1=96 -> 1), 齐次增广输入吸收偏置
    rng = np.random.RandomState(42)
    l1 = 96
    W1 = rng.randn(l1, m + 1) * 1.6

    # 3. 直接调用统一核心求解器获取“前三步实用范式”特解 (HES)
    W2_hes, info = solve_hes_output_stage(
        X, y, W1,
        num_classes=2,
        act="sigmoid",
        logit_margin=1.2,
        curvature_margin=0.4,
        weight_bound=50.0,
    )
    w2_hes = W2_hes[1]  # 取正类输出权重向量 (l1,)
    H_tr, _, _ = compute_hidden_derivatives(X, W1, act="sigmoid")
    h_hes_tr, _, _ = get_activation_and_derivs(H_tr @ w2_hes, act="sigmoid")
    print(f"HES Max Stationarity Error ||grad_x h||: {info['max_grad_err']:.3e}")

    # 4. 训练同等输出幅值的常规斜坡插值模型 (Standard Slope Baseline, 无驻点约束)
    y_target = np.where(y == 1, 0.85, 0.15)
    res_base = minimize(
        lambda w: np.sum((get_activation_and_derivs(H_tr @ w, act="sigmoid")[0] - y_target) ** 2) + 1e-3 * np.sum(w ** 2),
        x0=np.zeros(l1),
        method="BFGS",
    )
    w2_base = res_base.x
    h_base_tr, _, _ = get_activation_and_derivs(H_tr @ w2_base, act="sigmoid")

    # 5. 各向同性输入微扰敏感度测试 & 双对数斜率拟合
    sigmas = np.logspace(-3, -0.6, 12)
    err_hes, err_base = [], []
    for sig in sigmas:
        noise = rng.randn(200, M, m) * sig
        X_pert = (X[None, :, :] + noise).reshape(-1, m)
        H_p, _, _ = compute_hidden_derivatives(X_pert, W1, act="sigmoid")
        h_p_hes, _, _ = get_activation_and_derivs(H_p @ w2_hes, act="sigmoid")
        h_p_base, _, _ = get_activation_and_derivs(H_p @ w2_base, act="sigmoid")
        err_hes.append(np.mean(np.abs(h_p_hes.reshape(200, M) - h_hes_tr[None, :])))
        err_base.append(np.mean(np.abs(h_p_base.reshape(200, M) - h_base_tr[None, :])))

    slope_hes = np.polyfit(np.log10(sigmas[:7]), np.log10(err_hes[:7]), 1)[0]
    slope_base = np.polyfit(np.log10(sigmas[:7]), np.log10(err_base[:7]), 1)[0]
    print(f"Log-Log Perturbation Decay Slope -> HES: {slope_hes:.2f} (O(||dx||^2)) vs. Standard: {slope_base:.2f} (O(||dx||))")

    # 6. 绘制双栏出版级插图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    gx = np.linspace(-2.1, 2.1, 180)
    GX, GY = np.meshgrid(gx, gx)
    H_grid, _, _ = compute_hidden_derivatives(np.column_stack([GX.ravel(), GY.ravel()]), W1, act="sigmoid")
    Z_grid = get_activation_and_derivs(H_grid @ w2_hes, act="sigmoid")[0].reshape(GX.shape)

    cf = ax1.contourf(GX, GY, Z_grid, levels=20, cmap="RdBu_r", alpha=0.88)
    ax1.contour(GX, GY, Z_grid, levels=[0.5], colors="black", linestyles="--", linewidths=1.3)
    plt.colorbar(cf, ax=ax1, fraction=0.046, pad=0.04, label="$h^{[2]}(x_1, x_2)$")
    ax1.scatter(X[y == 1, 0], X[y == 1, 1], c="#D90429", s=60, edgecolors="white", lw=0.9, label="Class 1 (Local Maxima)")
    ax1.scatter(X[y == 0, 0], X[y == 0, 1], c="#1D3557", s=55, marker="s", edgecolors="white", lw=0.9, label="Class 0 (Local Minima)")
    ax1.set_xlabel("Input Surface $x_1$")
    ax1.set_ylabel("Input Surface $x_2$")
    ax1.set_title("(a) 2D Extremum Plateaus via HES")
    ax1.legend(loc="lower left", fontsize=8.8)

    ax2.loglog(sigmas, err_base, "s--", color="#457B9D", lw=1.8, ms=5, label=f"Standard Model (Slope = {slope_base:.2f})")
    ax2.loglog(sigmas, err_hes, "o-", color="#D90429", lw=2.0, ms=5.5, label=f"HES Extremum Model (Slope = {slope_hes:.2f})")
    ax2.set_xlabel(r"Input Perturbation Radius $\sigma$ ($\Delta x \sim \mathcal{N}(0, \sigma^2 I)$)")
    ax2.set_ylabel(r"Mean Output Shift $\mathbb{E}[|h(x+\Delta x) - h(x)|]$")
    ax2.set_title("(b) Second-Order Flatness Robustness")
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=9.2)

    plt.tight_layout()
    out_png = os.path.join(ROOT_DIR, "assets", "exp2_2d_robustness.png")
    out_pdf = os.path.join(ROOT_DIR, "img", "exp2_2d_robustness.pdf")
    plt.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    run_experiment_2()
