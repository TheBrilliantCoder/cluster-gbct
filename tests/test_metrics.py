import numpy as np
import pytest

from src.metrics import evaluate_clustering


def test_acc_and_nmi_ignore_noise_predictions():
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, -1])

    scores = evaluate_clustering(
        np.zeros((len(y_true), 1)),
        y_pred,
        y_true=y_true,
        include_internal=False,
        exclude_noise=True,
    )

    assert scores["acc"] == pytest.approx(1)
    assert scores["nmi"] == pytest.approx(1)
    assert scores["ari"] < 1


def test_acc_and_nmi_are_nan_when_all_predictions_are_noise():
    y_true = np.array([0, 1])
    y_pred = np.array([-1, -1])

    scores = evaluate_clustering(
        np.zeros((len(y_true), 1)),
        y_pred,
        y_true=y_true,
        include_internal=False,
        exclude_noise=True,
    )

    assert np.isnan(scores["acc"])
    assert np.isnan(scores["nmi"])
