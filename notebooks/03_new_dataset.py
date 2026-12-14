import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering
from sklearn.datasets import load_digits

from src.data import DEFAULT_DATA_DIR, load_dataset, normalize_data
from src.baselines import run_baseline
from src.model import gbct
from src.metrics import evaluate_clustering

NEW_DATASETS = None

# - [ ] **Notebook 3 (`03_new_dataset.py`) - Đánh giá trên tập dữ liệu mới:**
#   - [ ] Chọn ít nhất 1 tập dữ liệu công khai trên Kaggle hoặc Hugging Face không có trong bài báo gốc (ví dụ: dữ liệu phân cụm hình học phức tạp mới, dữ liệu y tế/sinh học nhiều chiều, hoặc tập đặc trưng ảnh/văn bản đã trích xuất).
#   - [ ] Chạy thử nghiệm GBCT và so sánh với các thuật toán nền (*K-Means, DBSCAN, Spectral Clustering, Agglomerative Clustering*) trên ít nhất 3 độ đo (ACC, NMI, ARI, Silhouette...).
#   - [ ] Phân tích sâu kết quả: đánh giá khả năng tổng quát hóa của GBCT khi hoạt động ngoài phạm vi dữ liệu của tác giả.

def run_new_datasets():
    """Evaluate the CSV filenames in NEW_DATASETS, or all new datasets if it is None.

    Return loaded datasets, per-method runtimes in seconds, and metric scores.
    """
    new_data_dir = DEFAULT_DATA_DIR / "new"
    digits_path = new_data_dir / "digits.csv"
    if (NEW_DATASETS is None or digits_path.name in NEW_DATASETS) and not digits_path.exists():
        new_data_dir.mkdir(parents=True, exist_ok=True)
        digits = load_digits(as_frame=True).frame.astype(np.uint8)
        with TemporaryDirectory(dir=new_data_dir) as temp_dir:
            temp_path = Path(temp_dir) / digits_path.name
            digits.to_csv(temp_path, index=False)
            temp_path.replace(digits_path)

    if NEW_DATASETS is None:
        dataset_paths = sorted(path for path in new_data_dir.glob("*.csv") if path.is_file())
    else:
        dataset_paths = (new_data_dir / name for name in NEW_DATASETS)

    datasets = {}
    for path in dataset_paths:
        with path.open(encoding="utf-8-sig", newline="") as csv_file:
            columns = [name.strip().casefold() for name in next(csv.reader(csv_file), [])]

        label_names = {"label", "class", "target"}
        if path.stem == "breast":
            label_names.add("diagnosis")
        labels = [index for index, name in enumerate(columns) if name in label_names]
        if len(labels) > 1:
            raise ValueError(f"Multiple label columns found in {path.name}.")

        label_column = labels[0] if labels else None
        features = [
            index for index, name in enumerate(columns)
            if name and name != "id" and index != label_column
        ]
        datasets[path.stem] = load_dataset(path, feature_columns=features, label_column=label_column)
    
    runtimes = {}
    scores = {}
    for name, (X, y) in datasets.items():
        X_scaled = normalize_data(X, method="standard")
        n_clusters = np.unique(y).size if y is not None else None
        gbct_result = gbct(X_scaled, n_clusters=n_clusters)
        method_results = {"gbct": gbct_result}
        for method in ("kmeans", "dbscan", "spectral", "agglomerative"):
            method_results[method] = run_baseline(
                X_scaled, method, n_clusters=gbct_result["n_clusters"]
            )
        runtimes[name] = {method: result["runtime"] for method, result in method_results.items()}
        scores[name] = {
            method: evaluate_clustering(X_scaled, result["labels"], y_true=y)
            for method, result in method_results.items()
        }

    return datasets, runtimes, scores


def export_results(runtimes, scores, output_dir=DEFAULT_DATA_DIR.parent / "artifacts" / "gbct-new"):
    """Save a results table and one method comparison figure per dataset."""
    from matplotlib import pyplot as plt

    rows = [
        {"dataset": name, "method": method, "runtime_seconds": runtime, **scores[name][method]}
        for name, methods in runtimes.items()
        for method, runtime in methods.items()
    ]
    if not rows:
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "results.csv", index=False)

    for name, dataset_results in results.groupby("dataset", sort=False):
        values = dataset_results.set_index("method").drop(columns="dataset").dropna(axis=1, how="all")
        row_count = (len(values.columns) + 1) // 2
        fig, axes = plt.subplots(
            row_count, 2, figsize=(10, 2.4 * row_count), sharey=True, layout="constrained"
        )
        fig.suptitle(name)
        for ax, column in zip(axes.flat, values.columns):
            ax.barh(values.index, values[column])
            ax.set_title("Runtime (s)" if column == "runtime_seconds" else column.replace("_", " ").upper())
        for ax in axes.flat[len(values.columns):]:
            ax.set_visible(False)
        axes.flat[0].invert_yaxis()
        try:
            fig.savefig(output_dir / f"{name}-comparison.png", dpi=150)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    _, runtimes, scores = run_new_datasets()
    export_results(runtimes, scores)
