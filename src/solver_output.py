import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog
from scipy.special import erf


def get_activation_and_derivs(z, act="sigmoid"):
    """返回光滑激活函数值 h、一阶导数 c=h' 以及二阶导数 cp=h''。"""
    if act == "sigmoid":
        h = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        c = h * (1.0 - h)
        cp = c * (1.0 - 2.0 * h)
        return h, c, cp
    elif act == "silu":
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        ds = s * (1.0 - s)
        h = z * s
        c = s + z * ds
        cp = 2.0 * ds + z * ds * (1.0 - 2.0 * s)
        return h, c, cp
    elif act == "gelu":
        inv_sqrt2 = 0.7071067811865475
        inv_sqrt2pi = 0.3989422804014327
        cdf = 0.5 * (1.0 + erf(z * inv_sqrt2))
        pdf = inv_sqrt2pi * np.exp(-0.5 * np.clip(z, -30.0, 30.0) ** 2)
        h = z * cdf
        c = cdf + z * pdf
        cp = pdf * (2.0 - z ** 2)
        return h, c, cp
    raise ValueError(f"Unsupported activation: {act}")


def compute_hidden_derivatives(X, W1, act="sigmoid"):
    """计算单隐层对输入坐标 x_1...x_m 的特征矩阵 H、一阶偏导 dH 及 Laplacian 曲率 lap_H。"""
    M, m = X.shape
    l1 = W1.shape[0]
    X_aug = np.hstack([X, np.ones((M, 1))])
    H, c, cp = get_activation_and_derivs(X_aug @ W1.T, act=act)
    Wx = W1[:, :m]  # (l1, m)
    # dH 形状: (M, l1, m)
    dH = c[:, :, None] * Wx[None, :, :]
    # lap_H 形状: (M, l1), 沿所有输入维度求和得到 Laplacian 迹
    lap_H = cp * np.sum(Wx ** 2, axis=1)[None, :]
    return H, dH, lap_H


def solve_hes_output_stage(
    X,
    y,
    W1,
    num_classes=None,
    act="sigmoid",
    logit_margin=1.2,
    curvature_margin=0.0,
    weight_bound=50.0,
    rcond=1e-12,
):
    """
    输出层 (u = n) 解析极值对齐求解器 (SVD 正交零空间 + HiGHS 最小 L1 范数线性规划)。

    参数:
        X: (M, m) 训练/锚点特征矩阵
        y: (M,) 类别标签 (0 .. N-1)
        W1: (l1, m+1) 隐层权重矩阵 (含偏置列)
        num_classes: 输出类别数 N (默认自动推断)
        act: 隐藏层光滑激活函数 ("sigmoid" | "silu" | "gelu")
        logit_margin: 实用范式阈值间隔 (target logit >= margin, non-target <= -margin)
        curvature_margin: 二阶曲率防鞍点间隔 (>0 时严格强制局部极大/极小曲率)
        weight_bound: 零空间坐标搜索上下界
    返回:
        W2: (N, l1) 解析求解的输出层权重
        info: 包含 nullity、max_grad_err 等诊断指标的字典
    """
    M, m = X.shape
    l1 = W1.shape[0]
    N = int(np.max(y) + 1) if num_classes is None else num_classes

    H, dH, lap_H = compute_hidden_derivatives(X, W1, act=act)
    # 正确对齐维度: (M, l1, m) -> transpose(0, 2, 1) -> (M*m, l1)
    J = dH.transpose(0, 2, 1).reshape(M * m, l1)
    B = null_space(J, rcond=rcond)
    d = B.shape[1]
    if d == 0:
        raise RuntimeError(f"Null space collapsed (l1={l1} <= rank(J)). Increase hidden width l1.")

    HB = H @ B
    lap_HB = lap_H @ B
    W2 = np.zeros((N, l1))

    for v in range(N):
        A_ub, b_ub = [], []
        for i in range(M):
            sgn = -1.0 if y[i] == v else 1.0
            A_ub.append(np.hstack([sgn * HB[i], np.zeros(d)]))
            b_ub.append(-logit_margin)
            if curvature_margin > 0.0:
                A_ub.append(np.hstack([-sgn * lap_HB[i], np.zeros(d)]))
                b_ub.append(-curvature_margin)

        # 最小 L1 范数线性辅助变量约束: -t_j <= alpha_j <= t_j
        eye_d = np.eye(d)
        A_ub.append(np.hstack([eye_d, -eye_d]))
        b_ub.append(np.zeros(d))
        A_ub.append(np.hstack([-eye_d, -eye_d]))
        b_ub.append(np.zeros(d))

        c_obj = np.hstack([np.zeros(d), np.ones(d)])
        bounds = [(-weight_bound, weight_bound)] * d + [(0.0, weight_bound)] * d
        res = linprog(c_obj, A_ub=np.vstack(A_ub), b_ub=np.vstack(b_ub).ravel(), bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"LP infeasible for class {v}: {res.message}")
        W2[v] = B @ res.x[:d]

    # 计算输出层 Sigmoid 响应与一阶驻点最大梯度残差
    Z2 = H @ W2.T
    H2 = 1.0 / (1.0 + np.exp(-np.clip(Z2, -60.0, 60.0)))
    c2 = H2 * (1.0 - H2)
    # grad_x H2 形状: (M, N, m)
    grad_H2 = c2[:, :, None] * np.einsum("vl,mlt->mvt", W2, dH)
    max_grad_err = float(np.max(np.abs(grad_H2)))

    info = {
        "nullity": d,
        "max_grad_err": max_grad_err,
        "train_acc": float(np.mean(np.argmax(H2, axis=1) == y) * 100.0),
    }
    return W2, info
