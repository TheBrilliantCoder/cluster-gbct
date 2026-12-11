import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering

from .utils import measure_runtime


_BASELINE_ESTIMATORS = {
    "kmeans": KMeans,
    "dbscan": DBSCAN,
    "spectral": SpectralClustering,
    "agglomerative": AgglomerativeClustering,
}


def run_baseline(
    X,
    method,
    n_clusters=None,
    random_state=42,
    **kwargs
):
    """
    Chạy thuật toán phân cụm đối chứng.

    Parameters:
        X: Ma trận đặc trưng.
        method: kmeans, dbscan, spectral,
                agglomerative.
        n_clusters: Số cụm mục tiêu, bắt buộc trừ DBSCAN.
        random_state: Seed nếu được hỗ trợ.
        kwargs: Tham số riêng của thuật toán.

    Returns:
        dict chứa:
            labels
            n_clusters: Số cụm tìm được, không tính nhãn nhiễu -1.
            runtime: Thời gian fit_predict tính bằng giây.
    """
    estimator_class = _BASELINE_ESTIMATORS.get(method)
    if estimator_class is None:
        raise ValueError(f"Unknown baseline method: {method!r}")

    if method != "dbscan":
        if n_clusters is None:
            raise ValueError(f"n_clusters is required for {method!r}.")
        kwargs["n_clusters"] = n_clusters
    if method in ("kmeans", "spectral"):
        kwargs["random_state"] = random_state

    estimator = estimator_class(**kwargs)
    labels, runtime = measure_runtime(estimator.fit_predict, X)
    unique_labels = np.unique(labels)
    return {
        "labels": labels,
        "n_clusters": int(np.count_nonzero(unique_labels != -1)),
        "runtime": runtime,
    }
