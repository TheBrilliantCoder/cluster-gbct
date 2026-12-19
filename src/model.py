"""GBCT: granular-ball splitting and boundary-similarity merging."""

from math import isqrt
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .data import validate_dataset


def compute_center(X):
    """Return the mean of the samples (Eq. 4)."""
    points = np.asarray(X, dtype=float)
    if len(points) and np.all(points == points[0]):
        return points[0].copy()
    return points.mean(axis=0)


def compute_radius(X, center):
    """Return the maximum Euclidean distance to center (Eq. 3)."""
    return float(np.linalg.norm(X - center, axis=1).max())


def compute_average_radius(X, center):
    """Return the mean Euclidean distance to center (Eq. 6)."""
    return float(np.linalg.norm(X - center, axis=1).mean())


def compute_density(n_samples, radius, n_features):
    """Return density (Eqs. 2 and 7); coincident points have infinite density."""
    return _density_from_log(_compute_log_density(n_samples, radius, n_features))


def _compute_log_density(n_samples, radius, n_features):
    if not n_samples:
        return -np.inf
    if radius == 0:
        return np.inf
    return float(np.log(n_samples) - n_features * np.log(radius))


def _density_from_log(log_density):
    with np.errstate(over="ignore", under="ignore"):
        return float(np.exp(log_density))


def compute_average_density(X, center, average_radius):
    """Return density of samples inside or on the average radius (Eq. 5)."""
    inner_count = np.count_nonzero(np.linalg.norm(X - center, axis=1) <= average_radius)
    return compute_density(inner_count, average_radius, X.shape[1])


def compute_center_consistency(density, average_density):
    """Return the smaller-to-larger density ratio (Eq. 8)."""
    if density == average_density:
        return 1.0
    return float(min(density, average_density) / max(density, average_density))


def _make_ball(X, indices):
    points = X[indices]
    center = compute_center(points)
    distances = np.linalg.norm(points - center, axis=1)
    radius = float(distances.max())
    average_radius = float(distances.mean())
    n_samples, n_features = points.shape
    inner_count = np.count_nonzero(distances <= average_radius)
    log_density = _compute_log_density(n_samples, radius, n_features)
    # Compute the ratio in log space so both densities can overflow or underflow
    # without erasing their difference in high-dimensional datasets.
    if radius == 0:
        consistency = 1.0
    elif inner_count == 0:
        consistency = 0.0
    else:
        log_ratio = np.log(inner_count / n_samples) + n_features * (
            np.log(radius) - np.log(average_radius)
        )
        consistency = float(np.exp(-abs(log_ratio)))
    return {
        "indices": indices,
        "center": center,
        "radius": radius,
        "average_radius": average_radius,
        "density": _density_from_log(log_density),
        "log_density": log_density,
        "average_density": compute_density(inner_count, average_radius, n_features),
        "consistency": consistency,
        "n_samples": n_samples,
    }


def _kmeans_labels(X, k, random_state):
    # Ball splits are small; avoid starting many native threads per K-means.
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)


def coarse_split(X, n_initial_balls=None, random_state=42):
    """Run coarse K-means; default to floor(sqrt(n)) nonempty balls if possible."""
    X, _ = validate_dataset(X)
    k = isqrt(len(X)) if n_initial_balls is None else n_initial_balls
    if not isinstance(k, Integral) or not 1 <= k <= len(X):
        raise ValueError("n_initial_balls must be between 1 and the sample count.")
    indices = np.arange(len(X))
    if k == 1:
        return [_make_ball(X, indices)]
    k = min(k, len(np.unique(X, axis=0)))
    labels = _kmeans_labels(X, k, random_state)
    return [_make_ball(X, indices[labels == label]) for label in np.unique(labels)]


def binary_split(X, ball, random_state=42):
    """Split a ball with 2-means, or return (None, None) if indivisible."""
    indices = ball["indices"]
    points = X[indices]
    if len(points) < 2 or np.all(points == points[0]):
        return None, None
    labels = _kmeans_labels(points, 2, random_state)
    left, right = indices[labels == 0], indices[labels == 1]
    if not len(left) or not len(right):
        return None, None
    return _make_ball(X, left), _make_ball(X, right)

def split_granular_balls(
    X, n_initial_balls=None, consistency_threshold=0.7, min_ball_size=2,
    random_state=42,
):
    """Repeat splitting rounds until the ball count stops increasing."""
    balls = coarse_split(X, n_initial_balls, random_state)
    min_parent_size = 2 * min_ball_size
    while True:
        next_balls = []
        for ball in balls:
            if (ball["consistency"] < consistency_threshold
                    and ball["n_samples"] >= min_parent_size):
                left, right = binary_split(X, ball, random_state)
                if left is not None and all(
                    child["n_samples"] >= min_ball_size
                    and child["consistency"] >= consistency_threshold
                    for child in (left, right)
                ):
                    next_balls.extend((left, right))
                    continue
            next_balls.append(ball)
        if len(next_balls) == len(balls):
            return next_balls
        balls = next_balls


def detect_noise_balls(
    balls, noise_threshold=0.2,
    density_mode="spherical", mark_singletons=True,
):
    """Flag balls below the density cutoff.

    density_mode="spherical" uses |GB| / r^d (the paper pseudocode).
    density_mode="linear" uses |GB| / r for direct comparison.
    """
    if not balls or noise_threshold <= 0:
        return list(range(len(balls))), []
    if density_mode not in {"spherical", "linear"}:
        raise ValueError("density_mode must be 'spherical' or 'linear'.")
    if density_mode == "linear":
        log_densities = np.fromiter(
            (np.log(ball["n_samples"]) - np.log(ball["radius"])
             if ball["radius"] > 0 else np.inf
             for ball in balls),
            dtype=float,
            count=len(balls),
        )
    else:
        with np.errstate(divide="ignore"):
            log_densities = np.fromiter(
                (ball["log_density"] if "log_density" in ball else np.log(ball["density"])
                 for ball in balls),
                dtype=float,
                count=len(balls),
            )
    finite = log_densities != np.inf  # Include zero densities (log density -inf).
    finite_log_densities = log_densities[finite]
    maximum = finite_log_densities.max(initial=-np.inf)
    noise = np.fromiter(
        (mark_singletons and ball.get("n_samples") == 1 for ball in balls),
        dtype=bool,
        count=len(balls),
    )
    if maximum != -np.inf:
        # Compute the log mean and cutoff relative to the largest finite density.
        finite_log_densities -= maximum
        log_mean = np.log(np.exp(finite_log_densities).mean())
        log_cutoff = np.log(noise_threshold) + log_mean
        noise[finite] |= finite_log_densities < log_cutoff
    return np.flatnonzero(~noise).tolist(), np.flatnonzero(noise).tolist()


def assign_noise_balls(balls, clusters, noise_ball_ids):
    """Assign noise by minimum boundary distance to a non-noise ball."""
    result = [list(cluster) for cluster in clusters]
    if noise_ball_ids and not clusters:
        raise ValueError("Assigning noise requires at least one non-noise cluster.")
    for ball_id in noise_ball_ids:
        nearest = min(
            range(len(clusters)),
            key=lambda i: min(
                compute_boundary_distance(balls[ball_id], balls[other])
                for other in clusters[i]
            ),
        )
        result[nearest].append(ball_id)
    return result


def compute_boundary_distance(ball_a, ball_b):
    """Return the signed distance between ball boundaries (Eq. 9)."""
    return float(np.linalg.norm(ball_a["center"] - ball_b["center"])
                 - ball_a["radius"] - ball_b["radius"])


def compute_boundary_distance_matrix(balls):
    """Return the symmetric matrix of Eq. 9 distances, with zero diagonal."""
    if not balls:
        return np.empty((0, 0), dtype=float)
    centers = np.stack([ball["center"] for ball in balls])
    radii = np.asarray([ball["radius"] for ball in balls])
    distances = cdist(centers, centers) - (radii[:, None] + radii)
    np.fill_diagonal(distances, 0.0)
    return distances


def adjust_boundary_distances(distance_matrix):
    """Shift off-diagonal distances by twice the largest overlap (Eq. 10)."""
    adjusted = np.array(distance_matrix, dtype=float, copy=True)
    if adjusted.size:
        np.fill_diagonal(adjusted, 0.0)
        adjusted += -2 * min(0.0, float(adjusted.min()))
        np.fill_diagonal(adjusted, 0.0)
    return adjusted


def compute_ball_similarity_matrix(distance_matrix):
    """Apply reciprocal similarity (Eq. 11) to adjusted distances.

    Zero off-diagonal distance represents maximum similarity.
    """
    distances = np.asarray(distance_matrix, dtype=float)
    with np.errstate(divide="ignore", over="ignore"):
        similarities = 1.0 / distances
    np.fill_diagonal(similarities, 0.0)
    return similarities


def compute_cluster_similarity_matrix(clusters, ball_similarity_matrix):
    """Return the maximum cross-ball similarity for each cluster pair (Eq. 12)."""
    if not clusters:
        return np.empty((0, 0), dtype=float)
    order = np.concatenate(clusters)
    return _aggregate_similarity(ball_similarity_matrix[np.ix_(order, order)], clusters)


def _aggregate_similarity(matrix, groups):
    starts = np.cumsum([0, *(len(group) for group in groups[:-1])])
    merged = np.maximum.reduceat(np.maximum.reduceat(matrix, starts, axis=0), starts, axis=1)
    np.fill_diagonal(merged, 0.0)
    return merged


def initialize_clusters(valid_ball_ids):
    """Start with one cluster per non-noise ball."""
    return [[ball_id] for ball_id in valid_ball_ids]


def find_nearest_clusters(cluster_similarity_matrix):
    """Return (source, nearest other cluster, similarity) for every source."""
    if len(cluster_similarity_matrix) < 2:
        return []
    scores = np.array(cluster_similarity_matrix, dtype=float, copy=True)
    np.fill_diagonal(scores, -np.inf)
    nearest = scores.argmax(axis=1)
    return [
        (source, int(target), float(scores[source, target]))
        for source, target in enumerate(nearest)
    ]


def _merge_round(count, pairs, max_merges):
    parents = list(range(count))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    accepted = []
    for source, target, similarity in pairs:
        left, right = root(source), root(target)
        if left != right:
            parents[right] = left
            accepted.append(similarity)
            if len(accepted) == max_merges:
                break
    groups = {}
    for index in range(count):
        groups.setdefault(root(index), []).append(index)
    return list(groups.values()), min(accepted)


def _distance_from_similarity(similarity):
    return 1.0 / similarity if similarity else np.inf


def _merge_history(clusters, similarity, target):
    clusters = [list(cluster) for cluster in clusters]
    history = [{
        "round": 0, "n_clusters": len(clusters), "clusters": clusters,
        "merge_similarity": None, "min_inter_cluster_distance": None,
    }]
    while len(clusters) > target:
        count = len(clusters)
        budget = count - target
        pairs = sorted(find_nearest_clusters(similarity), key=lambda pair: -pair[2])
        history[-1]["min_inter_cluster_distance"] = _distance_from_similarity(pairs[0][2])
        if len(history) > 2:
            pairs = pairs[:budget]
        groups, weakest = _merge_round(count, pairs, budget)
        clusters = [[ball_id for i in group for ball_id in clusters[i]] for group in groups]
        if len(clusters) > 1:
            order = np.concatenate(groups)
            similarity = _aggregate_similarity(similarity[np.ix_(order, order)], groups)
        history.append({
            "round": len(history), "n_clusters": len(clusters),
            "clusters": clusters, "merge_similarity": weakest,
            "min_inter_cluster_distance": None,
        })
    if len(clusters) > 1:
        history[-1]["min_inter_cluster_distance"] = _distance_from_similarity(
            float(similarity.max())
        )
    return history


def compute_merge_history(clusters, ball_similarity_matrix):
    """Track Algorithm 2 from the initial partition until one cluster remains."""
    similarity = compute_cluster_similarity_matrix(clusters, ball_similarity_matrix)
    return _merge_history(clusters, similarity, 1)


def estimate_optimal_clusters(merge_history):
    """Pick the partition after the largest rise in merge distance (1 / S_max)."""
    if not merge_history or not merge_history[0]["n_clusters"]:
        raise ValueError("Adaptive GBCT requires a non-empty initial partition.")
    if "min_inter_cluster_distance" in merge_history[0]:
        distances = (step["min_inter_cluster_distance"] for step in merge_history)
    else:
        # Older histories store each merge's similarity on the resulting partition.
        distances = (
            _distance_from_similarity(float(step["merge_similarity"]))
            for step in merge_history[1:]
        )

    distance_steps = [(merge_history[0], merge_history[0]["min_inter_cluster_distance"])]
    distance_steps.extend(
        (step, step["min_inter_cluster_distance"] or 0.0)
        for step in merge_history[1:]
        if "min_inter_cluster_distance" in step
    )
    if len(distance_steps) < 2:
        return merge_history[-1]["n_clusters"], merge_history[-1]["round"]

    best_step = merge_history[-1]
    best_gap = 0.0
    for previous, step in zip(distance_steps, distance_steps[1:]):
        before = previous[1]
        after = step[1]
        if before is not None and after is not None:
            gap = after - before
            if gap > best_gap:
                best_gap = gap
                best_step = step[0]
    return best_step["n_clusters"], best_step["round"]


def generate_labels(balls, clusters, n_samples):
    """Assign every sample exactly once using contiguous cluster IDs."""
    from .utils import validate_clusters, validate_granular_balls

    if not validate_clusters(clusters, len(balls)):
        raise ValueError("Clusters must partition the granular-balls.")
    if not validate_granular_balls(balls, n_samples):
        raise ValueError("Granular-balls must partition the samples and have valid geometry.")
    labels = np.empty(n_samples, dtype=int)
    for label, cluster in enumerate(clusters):
        for ball_id in cluster:
            labels[balls[ball_id]["indices"]] = label
    return labels


def validate_model_input(
    X, n_clusters=None, n_initial_balls=None, consistency_threshold=0.7,
    noise_threshold=0.2, min_ball_size=2,
):
    """Validate GBCT features and parameters, raising ValueError if invalid."""
    X, _ = validate_dataset(X)
    for name, value in (("n_clusters", n_clusters), ("n_initial_balls", n_initial_balls)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= len(X)
        ):
            raise ValueError(f"{name} must be None or an integer from 1 to len(X).")
    for name, threshold in (("consistency_threshold", consistency_threshold),
                            ("noise_threshold", noise_threshold)):
        if not isinstance(threshold, Real) or not 0 <= threshold <= 1:
            raise ValueError(f"{name} must be in [0, 1].")
    if (isinstance(min_ball_size, bool) or not isinstance(min_ball_size, Integral)
            or min_ball_size < 1):
        raise ValueError("min_ball_size must be a positive integer.")


def _ensure_cluster_capacity(X, balls, k, random_state):
    """Refine the Algorithm 1 partition only if it cannot support an explicit K."""
    if len(balls) >= k:
        return balls
    if len(np.unique(X, axis=0)) < k:
        raise ValueError("n_clusters exceeds the number of distinct samples.")
    while len(balls) < k:
        candidates = sorted(range(len(balls)), key=lambda i: -balls[i]["radius"])
        for index in candidates:
            left, right = binary_split(X, balls[index], random_state)
            if left is not None:
                balls[index:index + 1] = [left, right]
                break
        else:
            raise ValueError("Cannot split the data into the requested number of clusters.")
    return balls


def gbct(
    X, n_clusters=None, n_initial_balls=None, consistency_threshold=0.7,
    noise_threshold=0.2, min_ball_size=2, random_state=42, enable_noise_filter=True,
    ensure_cluster_capacity=False, restore_noise_balls=False,
    density_mode="spherical", mark_singletons=True,
):
    """Run GBCT and return labels, granular-balls, merge history and timings.

    None selects the adaptive merge-distance heuristic. Optional flags disable
    or enable capacity refinement, noise restoration, singleton marking and
    linear density. No feature scaling is done internally.
    """
    start = perf_counter()
    validate_model_input(X, n_clusters, n_initial_balls, consistency_threshold,
                         noise_threshold, min_ball_size)
    X = np.asarray(X, dtype=float)
    split_start = perf_counter()
    balls = split_granular_balls(
        X, n_initial_balls, consistency_threshold, min_ball_size,
        random_state,
    )
    if n_clusters is not None and ensure_cluster_capacity:
        balls = _ensure_cluster_capacity(
            X, balls, n_clusters, random_state,
        )
    merge_start = perf_counter()

    valid_ids, noise_ids = detect_noise_balls(
        balls,
        noise_threshold if enable_noise_filter else 0,
        density_mode=density_mode,
        mark_singletons=mark_singletons,
    )
    min_valid_balls = n_clusters or 1
    if restore_noise_balls and len(valid_ids) < min_valid_balls:
        ranked = sorted(noise_ids, key=lambda i: -balls[i]["log_density"])
        reinstated = set(ranked[:min_valid_balls - len(valid_ids)])
        valid_ids = sorted([*valid_ids, *reinstated])
        noise_ids = [i for i in noise_ids if i not in reinstated]
    if not valid_ids:
        raise ValueError("No valid granular-balls remain after noise filtering.")
    if n_clusters is not None and n_clusters > len(valid_ids):
        raise ValueError(
            "n_clusters exceeds the number of valid granular-balls; "
            "enable ensure_cluster_capacity to refine the partition."
        )

    distances = compute_boundary_distance_matrix([balls[i] for i in valid_ids])
    similarity = compute_ball_similarity_matrix(adjust_boundary_distances(distances))
    history = _merge_history(initialize_clusters(valid_ids), similarity, n_clusters or 1)
    final_round = history[-1]["round"]
    if n_clusters is None:
        _, final_round = estimate_optimal_clusters(history)
    clusters = assign_noise_balls(balls, history[final_round]["clusters"], noise_ids)
    labels = generate_labels(balls, clusters, len(X))
    end = perf_counter()
    return {
        "labels": labels, "balls": balls, "clusters": clusters,
        "noise_ball_ids": noise_ids, "n_clusters": len(clusters), "n_balls": len(balls),
        "merge_history": history, "splitting_time": merge_start - split_start,
        "merging_time": end - merge_start, "runtime": end - start,
    }
