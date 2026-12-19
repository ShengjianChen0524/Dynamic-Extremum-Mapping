import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# 确保能直接导入项目根目录下的 src 核心模块
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src import solve_hes_output_stage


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


def run_experiment_4():
    # 1. 加载真实多分类数据集 (Iris: m = 4 维特征, N = 3 个类别, 每类取 5 个代表样本共 M = 15)
    iris = load_iris()
    X_raw, y_raw = iris.data, iris.target
    idx = np.hstack([np.where(y_raw == c)[0][:5] for c in range(3)])
    X = StandardScaler().fit_transform(X_raw[idx])
    y = y_raw[idx]
    M, m = X.shape
    N = 3

    # 2. 固定同一组随机初始化的隐层权重 W1 (m=4 -> l1=192 > M*m=60，提供充足零空间自由度)
    rng = np.random.RandomState(42)
    l1 = 192
    W1 = rng.randn(l1, m + 1) * 0.7

    activations = ["sigmoid", "silu", "gelu"]
    display_names = ["Sigmoid\n(Classical)", "SiLU / Swish\n(LLaMA / Qwen)", "GELU\n(GPT / Transformer)"]
    results = {}

    print("=== Experiment 4: HES Verification on Modern Smooth LLM Activations ===")
    for act in activations:
        W2, info = solve_hes_output_stage(
            X, y, W1,
            num_classes=N,
            act=act,
            logit_margin=1.2,
            curvature_margin=0.05,
            weight_bound=150.0,
        )
        results[act] = info
        print(f"Activation: {act.upper():<8} | Nullity: {info['nullity']} | "
              f"Train Acc: {info['train_acc']:.1f}% | Max ||grad_x h||: {info['max_grad_err']:.3e}")

    # 3. 绘制双栏对比图: (a) 驻点一阶梯度残差 (机器精度)  (b) 正交零空间有效自由度
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    colors = ["#457B9D", "#E63946", "#2A9D8F"]

    grad_errs = [results[a]["max_grad_err"] for a in activations]
    nullities = [results[a]["nullity"] for a in activations]

    bars1 = ax1.bar(display_names, grad_errs, color=colors, width=0.48, edgecolor="black", linewidth=0.8)
    ax1.set_yscale("log")
    ax1.set_ylim(1e-17, 1e-12)
    ax1.set_ylabel(r"Max Stationarity Residual $\max |\partial h_v^{[2]}/\partial x_t|$")
    ax1.set_title("(a) Exact Stationarity Across Smooth Activations")
    ax1.grid(True, axis="y", ls=":", alpha=0.5)
    for bar, val in zip(bars1, grad_errs):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.6, f"{val:.2e}",
                 ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    bars2 = ax2.bar(display_names, nullities, color=colors, width=0.48, edgecolor="black", linewidth=0.8)
    ax2.set_ylim(0, l1)
    ax2.axhline(l1 - M * m, color="#6C757D", ls="--", lw=1.2, label=f"Theoretical Lower Bound ($l_1 - Mm = {l1 - M * m}$)")
    ax2.set_ylabel("Orthogonal Null-Space Dimension (Nullity)")
    ax2.set_title("(b) Preserved Degrees of Freedom")
    ax2.grid(True, axis="y", ls=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=9.0)
    for bar, val in zip(bars2, nullities):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val}",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    out_png = os.path.join(ROOT_DIR, "assets", "exp4_smooth_llm_activations.png")
    out_pdf = os.path.join(ROOT_DIR, "img", "exp4_smooth_llm_activations.pdf")
    plt.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png} and {out_pdf}")

if __name__ == "__main__":
    run_experiment_4()
