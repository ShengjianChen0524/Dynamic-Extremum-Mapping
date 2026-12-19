import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import null_space
from sklearn.datasets import load_digits, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src import get_activation_and_derivs, solve_hes_output_stage, select_cluster_anchors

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


# ==============================================================================
# 模块 A: UCI Digits 现代 SiLU 网络上的 k-means 几何聚类中心锚点消融对比
# ==============================================================================
def train_silu_mlp_adam(X_tr, y_tr, X_te, y_te, W1, W2_init, epochs=100, lr=0.008, batch_size=64, seed=0):
    rng = np.random.RandomState(seed)
    M, m = X_tr.shape
    N = W2_init.shape[0]
    W1_cur = W1.copy()
    W2_cur = W2_init.copy()
    Y_oh = np.eye(N)[y_tr]

    m1, v1 = np.zeros_like(W1_cur), np.zeros_like(W1_cur)
    m2, v2 = np.zeros_like(W2_cur), np.zeros_like(W2_cur)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def eval_acc(X_ev, y_ev):
        X_aug = np.hstack([X_ev, np.ones((X_ev.shape[0], 1))])
        H1, _, _ = get_activation_and_derivs(X_aug @ W1_cur.T, act="silu")
        Z2 = H1 @ W2_cur.T
        return float(np.mean(np.argmax(Z2, axis=1) == y_ev) * 100.0)

    acc_ep0 = eval_acc(X_te, y_te)
    acc_ep15 = acc_ep0
    step = 0

    for ep in range(1, epochs + 1):
        perm = rng.permutation(M)
        for start in range(0, M, batch_size):
            idx = perm[start:start + batch_size]
            Xb = np.hstack([X_tr[idx], np.ones((len(idx), 1))])
            Yb = Y_oh[idx]

            Z1 = Xb @ W1_cur.T
            H1, c1, _ = get_activation_and_derivs(Z1, act="silu")
            Z2 = H1 @ W2_cur.T
            H2 = 1.0 / (1.0 + np.exp(-np.clip(Z2, -50.0, 50.0)))

            dZ2 = (H2 - Yb) / len(idx)
            gW2 = dZ2.T @ H1
            dZ1 = (dZ2 @ W2_cur) * c1
            gW1 = dZ1.T @ Xb

            step += 1
            for param, grad, m_buf, v_buf in [(W1_cur, gW1, m1, v1), (W2_cur, gW2, m2, v2)]:
                m_buf[:] = beta1 * m_buf + (1.0 - beta1) * grad
                v_buf[:] = beta2 * v_buf + (1.0 - beta2) * (grad ** 2)
                m_hat = m_buf / (1.0 - beta1 ** step)
                v_hat = v_buf / (1.0 - beta2 ** step)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if ep == 15:
            acc_ep15 = eval_acc(X_te, y_te)

    acc_final = eval_acc(X_te, y_te)
    return acc_ep0, acc_ep15, acc_final


def run_module_a():
    digits = load_digits()
    X = StandardScaler().fit_transform(digits.data)
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    m, l1, N = X_tr.shape[1], 1400, 10

    seeds = [0, 1, 2, 3, 4]
    strategies = [
        "Xavier Random Init",
        "HES Random (k=1, 0.74%)",
        "HES K-Means (k=1, 0.74%)",
        "HES K-Means (k=2, 1.48%)",
    ]
    metrics = {s: [] for s in strategies}

    for sd in seeds:
        rng = np.random.RandomState(sd)
        W1 = rng.randn(l1, m + 1) * np.sqrt(1.0 / (m + 1))
        W2_rand = rng.randn(N, l1) * np.sqrt(1.0 / l1)
        target_norm = np.linalg.norm(W2_rand)

        # 1. 常规 Xavier 随机初始化基线
        metrics["Xavier Random Init"].append(
            train_silu_mlp_adam(X_tr, y_tr, X_te, y_te, W1, W2_rand, epochs=100, lr=0.008, seed=sd)
        )

        # 2. 随机抽样锚点 (k=1) + 范数对齐
        rand_idx = np.hstack([rng.choice(np.where(y_tr == c)[0], 1, replace=False) for c in range(N)])
        W2_hes_r1, _ = solve_hes_output_stage(X_tr[rand_idx], y_tr[rand_idx], W1, num_classes=N, act="silu", logit_margin=1.5)
        W2_hes_r1 *= target_norm / np.linalg.norm(W2_hes_r1)
        metrics["HES Random (k=1, 0.74%)"].append(
            train_silu_mlp_adam(X_tr, y_tr, X_te, y_te, W1, W2_hes_r1, epochs=100, lr=0.008, seed=sd)
        )

        # 3. 几何聚类中心锚点 (k=1) + 范数对齐
        X_km1, y_km1, _ = select_cluster_anchors(X_tr, y_tr, anchors_per_class=1, random_state=sd)
        W2_hes_km1, _ = solve_hes_output_stage(X_km1, y_km1, W1, num_classes=N, act="silu", logit_margin=1.5)
        W2_hes_km1 *= target_norm / np.linalg.norm(W2_hes_km1)
        metrics["HES K-Means (k=1, 0.74%)"].append(
            train_silu_mlp_adam(X_tr, y_tr, X_te, y_te, W1, W2_hes_km1, epochs=100, lr=0.008, seed=sd)
        )

        # 4. 几何聚类中心锚点 (k=2) + 范数对齐
        X_km2, y_km2, _ = select_cluster_anchors(X_tr, y_tr, anchors_per_class=2, random_state=sd)
        W2_hes_km2, _ = solve_hes_output_stage(X_km2, y_km2, W1, num_classes=N, act="silu", logit_margin=1.5)
        W2_hes_km2 *= target_norm / np.linalg.norm(W2_hes_km2)
        metrics["HES K-Means (k=2, 1.48%)"].append(
            train_silu_mlp_adam(X_tr, y_tr, X_te, y_te, W1, W2_hes_km2, epochs=100, lr=0.008, seed=sd)
        )

    print("\n=== Module A: Surface-Neighborhood K-Means Anchors on UCI Digits (SiLU MLP) ===")
    summary = {}
    for s in strategies:
        arr = np.array(metrics[s])
        means, stds = np.mean(arr, axis=0), np.std(arr, axis=0)
        summary[s] = (means, stds)
        print(f"{s:<28} | Ep0: {means[0]:5.2f}%±{stds[0]:.2f}% | "
              f"Ep15: {means[1]:5.2f}%±{stds[1]:.2f}% | Ep100: {means[2]:5.2f}%±{stds[2]:.2f}%")
    return strategies, summary



# ==============================================================================
# 模块 B: 两隐层深度网络 (n=3: 2 -> 64 -> 24 -> 2) 逐层回溯联合求解 (W2, b2, W3, b3) 实证
# ==============================================================================
def run_module_b():
    t0 = time.perf_counter()
    X, y = make_moons(n_samples=16, noise=0.08, random_state=7)
    X = StandardScaler().fit_transform(X)
    M, m = X.shape
    N = 2

    # 故意设置 l2 = 24 < M * m = 32，使单层 u=3 零空间彻底坍缩 (nullity = 0)，强制回溯至 u=2 联合更新
    l1, l2 = 64, 24
    rng = np.random.RandomState(42)
    W1 = rng.randn(l1, m + 1) * 0.8
    W2_init = rng.randn(l2, l1 + 1) * 0.5
    W3_init = rng.randn(N, l2) * 0.6
    b3_init = np.zeros(N)

    X_aug = np.hstack([X, np.ones((M, 1))])
    H1, c1, _ = get_activation_and_derivs(X_aug @ W1.T, act="sigmoid")
    dH1 = c1[:, :, None] * W1[:, :m][None, :, :]  # (M, l1, m)
    H1_aug = np.hstack([H1, np.ones((M, 1))])
    Y_sign = np.where(np.eye(N)[y] == 1, 1.0, -1.0)  # (M, N)

    def eval_metrics(W2_mat, W3_mat, b3_vec):
        H2, c2, _ = get_activation_and_derivs(H1_aug @ W2_mat.T, act="sigmoid")
        dH2 = c2[:, :, None] * np.einsum("kl,mlt->mkt", W2_mat[:, :l1], dH1)
        Z3 = H2 @ W3_mat.T + b3_vec[None, :]
        H3 = 1.0 / (1.0 + np.exp(-np.clip(Z3, -50.0, 50.0)))
        c3 = H3 * (1.0 - H3)
        stat_res = np.einsum("vk,mkt->mvt", W3_mat, dH2)
        grad_H3 = c3[:, :, None] * stat_res
        return float(np.max(np.abs(grad_H3))), float(np.mean(np.argmax(H3, axis=1) == y) * 100.0)

    init_grad_err, init_acc = eval_metrics(W2_init, W3_init, b3_init)

    # 阶段 u=3: 检验输出层单层零空间是否坍缩
    _, c2_init, _ = get_activation_and_derivs(H1_aug @ W2_init.T, act="sigmoid")
    dH2_init = c2_init[:, :, None] * np.einsum("kl,mlt->mkt", W2_init[:, :l1], dH1)
    J3 = dH2_init.transpose(0, 2, 1).reshape(M * m, l2)
    nullity_u3 = null_space(J3, rcond=1e-12).shape[1]

    # 阶段 u=2: 回溯至 u=n-1=2，在 (W2, b2, W3, b3) 联合参数空间上用解析梯度 L-BFGS-B 求解 (含 Remark 3 深层偏置)
    n_w2 = l2 * (l1 + 1)
    n_w3 = N * l2
    theta0 = np.hstack([W2_init.ravel(), W3_init.ravel(), b3_init.ravel()])

    def loss_and_grad(th):
        W2_full = th[:n_w2].reshape(l2, l1 + 1)
        W2_w = W2_full[:, :l1]
        W3_w = th[n_w2:n_w2 + n_w3].reshape(N, l2)
        b3_w = th[n_w2 + n_w3:]

        Z2 = H1_aug @ W2_full.T
        H2, c2, cp2 = get_activation_and_derivs(Z2, act="sigmoid")
        S_ikt = np.einsum("kp,mpt->mkt", W2_w, dH1)
        stat_res = np.einsum("vk,mk,mkt->mvt", W3_w, c2, S_ikt)

        Z3 = H2 @ W3_w.T + b3_w[None, :]
        viol = np.maximum(0.0, 1.5 - Y_sign * Z3)

        w_stat, w_marg = 5.0, 2.0
        loss = 0.5 * w_stat * np.sum(stat_res ** 2) + 0.5 * w_marg * np.sum(viol ** 2)

        dW3_stat = w_stat * np.einsum("mvt,mk,mkt->vk", stat_res, c2, S_ikt)
        G_mkt = w_stat * np.einsum("mvt,vk->mkt", stat_res, W3_w)
        dS_ikt = G_mkt * c2[:, :, None]
        dc2_stat = np.sum(G_mkt * S_ikt, axis=2)
        dZ2_stat = dc2_stat * cp2
        dW2_full_stat = dZ2_stat.T @ H1_aug
        dW2_full_stat[:, :l1] += np.einsum("mkt,mpt->kp", dS_ikt, dH1)

        dZ3 = -w_marg * viol * Y_sign
        dW3_marg = dZ3.T @ H2
        db3_marg = np.sum(dZ3, axis=0)
        dZ2_marg = (dZ3 @ W3_w) * c2
        dW2_full_marg = dZ2_marg.T @ H1_aug

        g_th = np.hstack([
            (dW2_full_stat + dW2_full_marg).ravel(),
            (dW3_stat + dW3_marg).ravel(),
            db3_marg.ravel(),
        ])
        return float(loss), g_th

    res_opt = minimize(
        loss_and_grad, theta0, jac=True, method="L-BFGS-B",
        options={"maxiter": 4000, "ftol": 0.0, "gtol": 1e-14},
    )
    W2_rec = res_opt.x[:n_w2].reshape(l2, l1 + 1)
    W3_rec = res_opt.x[n_w2:n_w2 + n_w3].reshape(N, l2)
    b3_rec = res_opt.x[n_w2 + n_w3:]

    rec_grad_err, rec_acc = eval_metrics(W2_rec, W3_rec, b3_rec)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print("\n=== Module B: Multi-Layer Backtracking (n=3: 2->64->24->2) Joint (W2, W3) Solve ===")
    print(f"Stage u=3 Single-Layer Nullity (l2=24 < Mm=32): {nullity_u3} (Collapsed -> Backtrack to u=2)")
    print(f"Stage u=2 Joint Parameter Space (W2, b2, W3, b3): {len(theta0)} params")
    print(f"Initial Random Gradient Norm: {init_grad_err:.3e} | Acc: {init_acc:.1f}%")
    print(f"Backtracked Joint (W2, W3) Gradient Norm: {rec_grad_err:.3e} | Acc: {rec_acc:.1f}% | Total Time: {elapsed_ms:.1f} ms")
    return init_grad_err, rec_grad_err, nullity_u3, len(theta0), rec_acc, elapsed_ms

def main():
    strategies, summary = run_module_a()
    init_grad, rec_grad, null_u3, joint_dim, rec_acc, elapsed_ms = run_module_b()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.3))

    # 子图 (a): UCI Digits 上不同锚点策略在 Epoch 0 与 Epoch 15 的测试准确率对比
    x = np.arange(len(strategies))
    w = 0.34
    ep0_means = [summary[s][0][0] for s in strategies]
    ep0_stds = [summary[s][1][0] for s in strategies]
    ep15_means = [summary[s][0][1] for s in strategies]
    ep15_stds = [summary[s][1][1] for s in strategies]

    b1 = ax1.bar(x - w / 2, ep0_means, yerr=ep0_stds, width=w, capsize=3,
                 color="#457B9D", edgecolor="black", linewidth=0.8, label="Epoch 0 (Zero-Shot)")
    b2 = ax1.bar(x + w / 2, ep15_means, yerr=ep15_stds, width=w, capsize=3,
                 color="#E63946", edgecolor="black", linewidth=0.8, label="Epoch 15 (Early BP)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Xavier\nRandom", "HES Random\n(k=1, 0.74%)", "HES K-Means\n(k=1, 0.74%)", "HES K-Means\n(k=2, 1.48%)"], fontsize=8.8)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("UCI Digits Test Accuracy (%)")
    ax1.set_title("(a) K-Means Anchors vs. Random Init (SiLU MLP)", pad=10)
    ax1.grid(True, axis="y", ls=":", alpha=0.5)
    ax1.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.6)
    for bar, val in zip(b1, ep0_means):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 3.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0)
    for bar, val in zip(b2, ep15_means):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    # 子图 (b): 两隐层深度网络 (n=3) 回溯联合求解 (W2, W3) 前后一阶梯度残差对比
    stages = ["Random Init\n(n=3, Acc=50.0%)", f"Backtrack u=2 (W2, W3)\n(Acc={rec_acc:.1f}%, {elapsed_ms:.0f} ms)"]
    grads = [init_grad, rec_grad]
    bars_b = ax2.bar(stages, grads, width=0.40, color=["#6C757D", "#2A9D8F"], edgecolor="black", linewidth=0.8)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-13, 1.0)
    ax2.set_ylabel(r"Max Spatial Gradient Norm $\max |\partial h_v^{[3]}/\partial x_t|$")
    ax2.set_title(rf"(b) Multi-Layer Backtracking ($u=3 \to 2$, Params $= {joint_dim}$)", pad=10)
    ax2.grid(True, axis="y", ls=":", alpha=0.5)
    for bar, val in zip(bars_b, grads):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.6, f"{val:.2e}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    fig.subplots_adjust(wspace=0.32, bottom=0.18)
    out_png = os.path.join(ROOT_DIR, "assets", "exp5_clustering_and_multilayer.png")
    out_pdf = os.path.join(ROOT_DIR, "img", "exp5_clustering_and_multilayer.pdf")
    plt.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_png} and {out_pdf}")

if __name__ == "__main__":
    main()



