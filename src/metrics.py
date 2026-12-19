"""External and internal metrics for evaluating clustering results."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn import metrics
from sklearn.metrics.cluster import contingency_matrix


def _labels_for_metric(y_true, y_pred, metric_name, exclude_noise):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or not y_true.size:
        raise ValueError(f"{metric_name} requires two non-empty 1D label arrays of equal length.")
    keep = y_pred != -1 if exclude_noise else np.ones(len(y_pred), dtype=bool)
    return y_true[keep], y_pred[keep]

def clustering_accuracy(y_true, y_pred, exclude_noise=False):
    """Return ACC after matching labels.

    Set exclude_noise=True to ignore noise predictions (-1).
    """
    y_true, y_pred = _labels_for_metric(y_true, y_pred, "ACC", exclude_noise)
    if not y_true.size:
        return np.nan
    counts = contingency_matrix(y_true, y_pred)
    rows, columns = linear_sum_assignment(counts, maximize=True)
    return float(counts[rows, columns].sum() / len(y_true))


def normalized_mutual_information(y_true, y_pred, exclude_noise=False):
    """Return NMI.

    Set exclude_noise=True to ignore noise predictions (-1).
    """
    y_true, y_pred = _labels_for_metric(y_true, y_pred, "NMI", exclude_noise)
    if not y_true.size:
        return np.nan
    return float(metrics.normalized_mutual_info_score(
        y_true, y_pred, average_method="arithmetic"
    ))


def adjusted_rand_index(y_true, y_pred):
    """Return the adjusted Rand index (ARI)."""
    return float(metrics.adjusted_rand_score(y_true, y_pred))


def _internal_score(metric, X, y_pred):
    X, labels = np.asarray(X), np.asarray(y_pred)
    if X.ndim != 2 or labels.shape != (len(X),):
        raise ValueError("Expected X of shape (n, d) and y_pred of shape (n,).")
    if not 2 <= len(np.unique(labels)) < len(X):
        return np.nan
    return float(metric(X, labels))


def silhouette_score(X, y_pred):
    """Return the silhouette score, or NaN for an invalid cluster count."""
    return _internal_score(metrics.silhouette_score, X, y_pred)


def davies_bouldin_index(X, y_pred):
    """Return the Davies-Bouldin index, or NaN for an invalid cluster count."""
    return _internal_score(metrics.davies_bouldin_score, X, y_pred)


def calinski_harabasz_index(X, y_pred):
    """Return the Calinski-Harabasz index, or NaN for an invalid cluster count."""
    return _internal_score(metrics.calinski_harabasz_score, X, y_pred)


def evaluate_clustering(
    X, y_pred, y_true=None, include_internal=True, exclude_noise=False,
):
    """Return external metrics when labels are given and optional internal metrics.

    ACC and NMI include noise predictions (-1) by default. Set exclude_noise=True
    to match the noise-exclusion convention.
    """
    scores = {}
    if y_true is not None:
        scores.update(
            acc=clustering_accuracy(y_true, y_pred, exclude_noise),
            nmi=normalized_mutual_information(y_true, y_pred, exclude_noise),
            ari=adjusted_rand_index(y_true, y_pred),
        )
    if include_internal:
        scores.update(
            silhouette=silhouette_score(X, y_pred),
            davies_bouldin=davies_bouldin_index(X, y_pred),
            calinski_harabasz=calinski_harabasz_index(X, y_pred),
        )
    return scores


def relative_deviation(actual_value, reference_value):
    """Return absolute relative error as a fraction, or NaN for zero reference."""
    if reference_value == 0:
        return np.nan
    return float(abs(actual_value - reference_value) / abs(reference_value))


def compare_with_reference(scores, reference_scores):
    """Compare shared metric names, retaining original values and deviations."""
    return {
        name: {
            "actual": actual,
            "reference": reference_scores[name],
            "relative_deviation": relative_deviation(actual, reference_scores[name]),
        }
        for name, actual in scores.items()
        if name in reference_scores
    }
