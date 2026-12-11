from pathlib import Path

import numpy as np
import pytest

from src.data import load_dataset
from src.model import gbct
from src.metrics import evaluate_clustering
from src.utils import (
    validate_granular_balls,
    validate_clusters,
    plot_gbct_pipeline,
)


FIGURE_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "gbct-benchmark"

TEST_CASES = [
    pytest.param("A", 1735, 6, 1.000, 1.000, id="synthetic-A"),
    pytest.param("noise1", 2082, 6, 1.000, 1.000, id="noise-noise1"),
    pytest.param("overlap3", 1500, 3, 0.986, 0.927, id="overlap-overlap3"),
]


@pytest.mark.parametrize(
    "name,n_samples,k,ref_acc,ref_nmi",
    TEST_CASES
)
def test_gbct(name, n_samples, k, ref_acc, ref_nmi):
    X, y = load_dataset(name, source="paper")

    # 1. Check dataset
    assert X.shape == (n_samples, 2)
    assert y is not None
    assert y.shape == (n_samples,)
    assert np.isfinite(X).all()

    # 2. Run GBCT
    result = gbct(
        X,
        n_clusters=k,
        random_state=42,
    )

    labels = result["labels"]

    # 3. Check output
    assert labels.shape == (n_samples,)
    assert result["n_clusters"] == k
    assert len(np.unique(labels)) == k
    assert set(labels) == set(range(k))
    assert result["runtime"] >= 0

    # 4. Check granular-balls and clusters
    assert validate_granular_balls(
        result["balls"], n_samples
    )

    assert validate_clusters(
        result["clusters"],
        result["n_balls"],
        k,
    )

    # 5. Evaluate
    scores = evaluate_clustering(
        X,
        labels,
        y,
        include_internal=False,
    )

    assert 0 <= scores["acc"] <= 1
    assert 0 <= scores["nmi"] <= 1
    assert -1 <= scores["ari"] <= 1

    # 6. Compare against paper
    print(f"\nDataset: {name}")
    print(f"ACC: {scores['acc']:.4f} / {ref_acc}")
    print(f"NMI: {scores['nmi']:.4f} / {ref_nmi}")
    print(f"ARI: {scores['ari']:.4f}")
    print(f"TIME: {result['runtime']:.4f}s")
    print(f"Balls: {result['n_balls']}")
    print(f"Noise balls: {len(result['noise_ball_ids'])}")

    # 7. Check reproducibility
    repeated = gbct(
        X,
        n_clusters=k,
        random_state=42,
    )

    assert np.array_equal(
        labels, repeated["labels"]
    )

    # 8. Save the clustering figure
    import matplotlib.pyplot as plt

    fig = plot_gbct_pipeline(X, result)
    figure_path = FIGURE_DIR / f"{name}.png"
    try:
        assert len(fig.axes) == 4
        fig.suptitle(
            f"GBCT on {name} (K={k})\n"
            f"ACC {scores['acc']:.3f} · NMI {scores['nmi']:.3f} · ARI {scores['ari']:.3f}"
        )
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_path, dpi=150, backend="agg")
    finally:
        plt.close(fig)

    with figure_path.open("rb") as png:
        assert png.read(8) == b"\x89PNG\r\n\x1a\n"
    print(f"Figure: {figure_path}")
