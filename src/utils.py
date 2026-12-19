"""Reproducibility, plotting, and integrity checks for GBCT experiments."""

from numbers import Integral
import random
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA

from .data import validate_dataset


def set_random_seed(random_state=42):
    """Seed Python and NumPy; pass random_state to sklearn estimators as well."""
    random.seed(random_state)
    np.random.seed(random_state)


def _fit_plot_projection(X):
    if X.shape[1] <= 2 or np.all(X == X[0]):
        return None
    return PCA(n_components=2, svd_solver="full").fit(X)


def _project_points(X, projection):
    if projection is not None:
        return projection.transform(X)
    if X.shape[1] <= 2:
        return np.pad(X, ((0, 0), (0, 2 - X.shape[1])))
    return np.zeros((len(X), 2))


def _axes(ax):
    if ax is None:
        from matplotlib import pyplot as plt

        _, ax = plt.subplots()
    return ax


def plot_dataset(X, y=None, title="Dataset", ax=None):
    """Plot samples in 2D, using PCA for higher-dimensional features."""
    X, y = validate_dataset(X, y)
    points = _project_points(X, _fit_plot_projection(X))
    ax = _axes(ax)
    if y is None:
        ax.scatter(*points.T, s=12, alpha=0.75)
    else:
        labels = np.unique(y)
        for label in labels:
            ax.scatter(*points[y == label].T, s=12, alpha=0.75, label=str(label))
        if len(labels) <= 12:
            ax.legend(title="Label")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    return ax


def _plot_balls(X, balls, noise_ball_ids, title, ax):
    from matplotlib.patches import Circle

    X, _ = validate_dataset(X)
    projection = _fit_plot_projection(X)
    points = _project_points(X, projection)
    ax = _axes(ax)
    ax.scatter(*points.T, s=9, color="0.65", alpha=0.6)
    if balls:
        centers = _project_points(np.stack([ball["center"] for ball in balls]), projection)
        for ball_id, (ball, center) in enumerate(zip(balls, centers)):
            is_noise = ball_id in noise_ball_ids
            color = "tab:red" if is_noise else "tab:blue"
            ax.add_patch(Circle(center, ball["radius"], fill=False, edgecolor=color,
                                linestyle="--" if is_noise else "-", alpha=0.7))
            ax.scatter(*center, s=14, color=color, marker="x")
    ax.autoscale_view()
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    return ax


def plot_granular_balls(X, balls, title="Granular-balls", ax=None):
    """Plot ball centers and radii in 2D or on a shared PCA plane."""
    return _plot_balls(X, balls, set(), title, ax)


def plot_noise_balls(X, balls, noise_ball_ids, title="Noise balls", ax=None):
    """Highlight detected noise balls using dashed red boundaries."""
    return _plot_balls(X, balls, set(noise_ball_ids), title, ax)


def plot_clustering(X, y_pred, title="Clustering", ax=None):
    """Plot samples grouped by predicted cluster label."""
    return plot_dataset(X, y_pred, title, ax)


def plot_gbct_pipeline(X, result):
    """Return a figure showing input, balls, noise detection, and labels."""
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    plot_dataset(X, ax=axes[0, 0])
    plot_granular_balls(X, result["balls"], ax=axes[0, 1])
    plot_noise_balls(X, result["balls"], result["noise_ball_ids"], ax=axes[1, 0])
    plot_clustering(X, result["labels"], ax=axes[1, 1])
    return fig


def plot_merge_history(merge_history, title="Merge history", ax=None):
    """Plot 1/distance (the merge-similarity scale) against cluster count."""
    ax = _axes(ax)
    steps = [
        step for step in merge_history
        if step.get("min_inter_cluster_distance") is not None
    ]
    similarities = []
    for step in steps:
        distance = float(step["min_inter_cluster_distance"])
        if np.isinf(distance):
            similarities.append(0.0)
        elif distance == 0:
            similarities.append(np.inf)
        else:
            similarities.append(1.0 / distance)
    ax.plot([step["n_clusters"] for step in steps], similarities, marker="o")
    ax.xaxis.set_inverted(True)
    ax.set(xlabel="Clusters", ylabel="Merge distance", title=title)
    return ax


def _is_partition(groups, size):
    if not isinstance(size, Integral) or size < 0:
        return False
    seen = set()
    for group in groups:
        if len(group) == 0:
            return False
        for index in group:
            if (isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral)
                    or not 0 <= index < size or index in seen):
                return False
            seen.add(index)
    return len(seen) == size


def validate_granular_balls(balls, n_samples):
    """Check ball geometry and verify that every sample occurs exactly once."""
    return all(
        np.isfinite(ball.get("radius", np.nan)) and ball["radius"] >= 0
        and 0 <= ball.get("consistency", np.nan) <= 1
        for ball in balls
    ) and _is_partition([ball.get("indices", []) for ball in balls], n_samples)


def validate_clusters(clusters, n_balls, n_clusters=None):
    """Check that clusters partition all ball IDs and optionally match K."""
    return (n_clusters is None or len(clusters) == n_clusters) and _is_partition(
        clusters, n_balls
    )


def measure_runtime(func, *args, **kwargs):
    """
    Đo thời gian thực thi bằng perf_counter.

    Parameters:
        func: Hàm cần thực thi.
        args: Tham số vị trí.
        kwargs: Tham số từ khóa.

    Returns:
        result: Kết quả thực thi.
        runtime: Thời gian tính bằng giây.
    """
    start = perf_counter()
    result = func(*args, **kwargs)
    return result, perf_counter() - start
