import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min

def select_cluster_anchors(X, y, anchors_per_class=1, random_state=42):
    """
    基于表面邻域 k-means 聚类的几何代表锚点提取模块 (Section 4.3)。
    对每个类别运行 k-means，选取距离各聚类质心最近的真实样本作为代表锚点。

    参数:
        X: (M_train, m) 训练集特征矩阵
        y: (M_train,) 训练集类别标签
        anchors_per_class: 每个类别提取的聚类中心锚点数 k
        random_state: 随机种子
    返回:
        X_anc: (N * k, m) 几何代表锚点特征
        y_anc: (N * k,) 对应锚点类别标签
        anc_indices: 选中的原始训练集样本索引
    """
    classes = np.unique(y)
    anc_indices = []
    for c in classes:
        cls_idx = np.where(y == c)[0]
        X_cls = X[cls_idx]
        k = min(anchors_per_class, len(cls_idx))
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        km.fit(X_cls)
        closest_local, _ = pairwise_distances_argmin_min(km.cluster_centers_, X_cls)
        anc_indices.extend(cls_idx[closest_local])

    anc_indices = np.array(anc_indices, dtype=int)
    return X[anc_indices], y[anc_indices], anc_indices
