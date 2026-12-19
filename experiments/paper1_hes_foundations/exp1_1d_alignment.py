import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import null_space
from scipy.optimize import linprog

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src import get_activation_and_derivs

os.makedirs(os.path.join(ROOT_DIR, "assets", "paper1"), exist_ok=True)
os.makedirs(os.path.join(ROOT_DIR, "img", "paper1"), exist_ok=True)
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.linewidth": 1.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def run_experiment_1():
    np.random.seed(42)

    # 1. 构造 1D 多分类合成数据集 (M = 9 个样本, N = 3 个类别)
    x_samples = np.array([-3.6, -2.7, -1.8, -0.9, 0.0, 0.9, 1.8, 2.7, 3.6])
    y_samples = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    M = len(x_samples)
    N = 3

    # 2. 网络配置: 单隐藏层 (n = 2), l1 = 64 确保充足的零空间自由度
    l1 = 64
    slopes = np.random.choice([-1.0, 1.0], size=l1) * np.random.uniform(1.5, 4.0, size=l1)
    centers = np.linspace(-4.0, 4.0, l1)
    W1 = np.column_stack([slopes, -slopes * centers])

    def forward_hidden(x_arr):
        X_aug = np.vstack([x_arr, np.ones_like(x_arr)])
        H1, c1, cp1 = get_activation_and_derivs(W1 @ X_aug, act="sigmoid")
        w_x = W1[:, 0:1]
        dH1_dx = c1 * w_x
        d2H1_dx2 = cp1 * (w_x ** 2)
        return H1, dH1_dx, d2H1_dx2

    # 3. 预计算训练样本处的隐藏层激活与偏导数，构建齐次方程组系数矩阵 J
    H1_tr, dH1_tr, d2H1_tr = forward_hidden(x_samples)
    J = dH1_tr.T  # (M, l1)

    # 4. SVD 求解齐次线性方程组 L(2, -, D) 的正交零空间基 B
    B = null_space(J, rcond=1e-12)
    nullity = B.shape[1]
    print(f"Coefficient matrix J shape: {J.shape}, Null space dimension (nullity): {nullity}")

    # 5. 在零空间内用 HiGHS 线性规划求解最小 L1 范数 + 强曲率特解
    W2 = np.zeros((N, l1))
    margin_z = 1.5
    curv_min = 1.20

    HB = H1_tr.T @ B
    d2HB = d2H1_tr.T @ B

    for v in range(N):
        is_target = (y_samples == v)
        A_ub_list, b_ub_list = [], []
        for i in range(M):
            if is_target[i]:
                A_ub_list.append(np.hstack([-HB[i], np.zeros(nullity)]))
                b_ub_list.append(-margin_z)
                A_ub_list.append(np.hstack([d2HB[i], np.zeros(nullity)]))
                b_ub_list.append(-curv_min)
            else:
                A_ub_list.append(np.hstack([HB[i], np.zeros(nullity)]))
                b_ub_list.append(-margin_z)
                A_ub_list.append(np.hstack([-d2HB[i], np.zeros(nullity)]))
                b_ub_list.append(-curv_min)

        eye_d = np.eye(nullity)
        A_ub_list.append(np.hstack([eye_d, -eye_d]))
        b_ub_list.append(np.zeros(nullity))
        A_ub_list.append(np.hstack([-eye_d, -eye_d]))
        b_ub_list.append(np.zeros(nullity))

        c_obj = np.hstack([np.zeros(nullity), np.ones(nullity)])
        bounds = [(-50.0, 50.0)] * nullity + [(0.0, 50.0)] * nullity

        res = linprog(c=c_obj, A_ub=np.vstack(A_ub_list), b_ub=np.hstack(b_ub_list), bounds=bounds, method="highs")
        assert res.success, f"LP failed for class {v}: {res.message}"
        W2[v] = B @ res.x[:nullity]

    # 6. 数值精度验证
    H2_tr, c2_tr, _ = get_activation_and_derivs(W2 @ H1_tr, act="sigmoid")
    dH2_tr = c2_tr * (W2 @ dH1_tr)
    max_grad_err = float(np.max(np.abs(dH2_tr)))
    acc = float(np.mean(np.argmax(H2_tr, axis=0) == y_samples) * 100.0)
    print(f"Max first-order derivative |dh/dx| at training samples: {max_grad_err:.3e}")
    print(f"Training classification accuracy: {acc:.2f}%")

    # 7. 绘制三张耦合二分类子函数曲线图
    x_grid = np.linspace(-4.2, 4.2, 1000)
    H1_g, _, _ = forward_hidden(x_grid)
    H2_g, _, _ = get_activation_and_derivs(W2 @ H1_g, act="sigmoid")

    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.8), sharex=True)
    colors = ["#1D5B9B", "#2A9D8F", "#C84B31"]

    for v in range(N):
        ax = axes[v]
        ax.plot(x_grid, H2_g[v], color=colors[v], linewidth=2.2, label=f"$y = h_{v+1}^{{[2]}}(x)$")
        ax.axhline(0.5, color="#8D99AE", linestyle="--", linewidth=1.0, label="Decision boundary ($0.5$)")

        pos_mask = (y_samples == v)
        neg_mask = ~pos_mask

        ax.scatter(x_samples[pos_mask], H2_tr[v, pos_mask], color="#D90429", s=55, zorder=5,
                   edgecolors="white", linewidth=0.8, label=f"Class {v+1} (Local Maxima)")
        ax.scatter(x_samples[neg_mask], H2_tr[v, neg_mask], color="#2B2D42", s=45, marker="s", zorder=5,
                   edgecolors="white", linewidth=0.8, label=f"Non-Class {v+1} (Local Minima)")

        ax.set_ylim(-0.08, 1.12)
        ax.set_ylabel(f"$h_{v+1}^{{[2]}}(x)$", fontsize=12)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9.5)

    axes[-1].set_xlabel("Input Surface $x$", fontsize=12)
    fig.suptitle("Exact Extremum Alignment via HES Null-Space Selection ($M=9, l_1=64$)", fontsize=13, y=0.98)
    plt.tight_layout()

    out_png = os.path.join(ROOT_DIR, "assets", "exp1_1d_extremum_alignment.png")
    out_pdf = os.path.join(ROOT_DIR, "img", "exp1_1d_extremum_alignment.pdf")
    plt.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    run_experiment_1()
