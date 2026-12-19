"""Load and preprocess tabular datasets for GBCT."""

from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from string import ascii_uppercase


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
GBC_BASE_URL = "https://raw.githubusercontent.com/wylbdthxbw/GBC/main/GBC15_label/"
SOYBEAN_URL = "https://archive.ics.uci.edu/static/public/90/soybean+large.zip"
GBC_FILES = {
    "synthetic": tuple(f"{letter}_y.csv" for letter in ascii_uppercase[:15]),
    "overlapping": tuple(f"overlap{i}.csv" for i in range(1, 5)),
    "noise": tuple(f"noise{i}.csv" for i in range(1, 7)),
}
PAPER_FILES = {
    Path(name).stem.removesuffix("_y").casefold(): (group, name)
    for group, filenames in GBC_FILES.items()
    for name in filenames
}
PAPER_FILES.update({name: ("real", f"{name}.csv") for name in ("cell", "mushroom", "soybean")})
SOYBEAN_FILES = ("soybean-large.data", "soybean-large.test")
SOYBEAN_SPLITS = dict(zip(("soybean_train", "soybean_test"), SOYBEAN_FILES))
PAPER_FILES.update({name: ("real", f"{name}.csv") for name in SOYBEAN_SPLITS})



def validate_dataset(X, y=None):
    """Return finite float features of shape (n, d) and optional 1D labels."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.size or not np.isfinite(X).all():
        raise ValueError("X must be a non-empty 2D matrix of finite numbers.")
    if y is not None:
        y = np.asarray(y)
        if y.shape != (len(X),) or pd.isna(y).any():
            raise ValueError("y must contain one non-missing label per sample.")
        if y.dtype.kind in "fc" and not np.isfinite(y).all():
            raise ValueError("Numeric labels must be finite.")
    return X, y


def _encode_features(frame):
    """Keep numeric columns and one-hot encode categorical columns."""
    if frame.empty or frame.isna().any().any():
        raise ValueError("Features must be non-empty and cannot contain missing values.")
    columns = []
    for _, column in frame.items():
        if pd.api.types.is_bool_dtype(column):
            numeric = column
        else:
            numeric = pd.to_numeric(column, errors="coerce")
        if numeric.notna().all():
            columns.append(numeric.to_numpy(dtype=float).reshape(-1, 1))
        else:
            encoder = OneHotEncoder(sparse_output=False)
            columns.append(encoder.fit_transform(column.astype(str).to_numpy().reshape(-1, 1)))
    return np.column_stack(columns)


def _column_name(frame, column):
    return frame.columns[column] if isinstance(column, Integral) else column


def _table_dataset(frame, label_column=None, feature_columns=None):
    y = None
    if label_column is not None:
        label = _column_name(frame, label_column)
        y = frame[label].to_numpy()
        if feature_columns is None:
            feature_columns = [column for column in frame.columns if column != label]
        else:
            feature_columns = [_column_name(frame, column) for column in feature_columns]
            if label in feature_columns:
                raise ValueError("The label column cannot also be a feature.")
    elif feature_columns is not None:
        feature_columns = [_column_name(frame, column) for column in feature_columns]
    if feature_columns is not None:
        frame = frame.loc[:, feature_columns]
    return validate_dataset(_encode_features(frame), y)


def load_dataset(
    dataset_id, source="local", feature_columns=None, label_column=None, *,
    data_dir="data/", delimiter=",", has_header=None, split="train",
    config=None, filename=None,
):
    """Load numeric features and optional original labels.

    The local loader accepts a benchmark ID, a path within data_dir, or another
    CSV path. It infers headers and labels for known benchmark files in data_dir.
    Soybean uses soybean.csv when present or combines both prepared splits before
    encoding. Use source for a Hugging Face or Kaggle dataset. Feature and label
    columns accept names or positions.
    """
    source = source.lower()
    infer_label = False
    if source in {"local", "paper"}:
        paths, infer_label, headerless = _local_paths(dataset_id, data_dir, source == "paper")
        if has_header is None:
            has_header = not headerless
        if headerless and label_column is None:
            label_column = 0
    else:
        raise ValueError(f"Unsupported dataset source: {source!r}.")

    header = 0 if has_header is None or has_header else None
    frames = (
        pd.read_csv(path, sep=delimiter, header=header, na_values=["?", ""])
        for path in paths
    )
    frame = next(frames) if len(paths) == 1 else pd.concat(frames, ignore_index=True)
    if infer_label and label_column is None:
        candidates = [column for column in frame.columns
                      if str(column).strip().lower() in {"label", "class", "target"}]
        if len(candidates) > 1:
            raise ValueError("Multiple label columns found; set label_column explicitly.")
        if candidates:
            label_column = candidates[0]
    return _table_dataset(frame, label_column, feature_columns)

def _local_paths(dataset_id, data_dir, paper):
    """Resolve paths and identify files with a known benchmark layout."""
    root = DEFAULT_DATA_DIR if Path(data_dir) == Path("data") else Path(data_dir).resolve()
    requested = Path(dataset_id)
    key = requested.stem.casefold().removesuffix("_y")
    if key == "soybean":
        split_names = tuple(path for path in (
            root / "real" / "soybean-large.data",
            root / "real" / "soybean-large.test",
        ) if path.is_file())
        if len(split_names) == 2:
            return split_names, True, True
    group, filename = PAPER_FILES.get(key, (None, requested.name))
    if requested.parts[:1] == ("data",):
        path = root.joinpath(*requested.parts[1:])
    elif requested.is_absolute() or requested.is_file():
        path = requested
    else:
        path = root / requested

    if group is not None and not path.is_file() and (path.parent == root or paper):
        path = root / group / filename
        legacy_path = root / filename
        if not path.is_file() and legacy_path.is_file():
            path = legacy_path

    name = path.name.casefold()
    matches_filename = name == filename.casefold()
    benchmark = paper or (
        group is not None and matches_filename and path.resolve().is_relative_to(root)
    )
    if benchmark and key == "soybean" and not path.is_file():
        splits = tuple(path.with_name(PAPER_FILES[split][1]) for split in SOYBEAN_SPLITS)
        return splits, True, False

    headerless = benchmark and (name == "cell.csv" or (group in GBC_FILES and matches_filename))
    return (path,), benchmark, headerless


def normalize_data(X, method="none"):
    """Return finite numeric features: standard, minmax, or none."""
    X, _ = validate_dataset(X)
    if method == "none":
        return X
    scalers = {"standard": StandardScaler, "minmax": MinMaxScaler}
    if method not in scalers:
        raise ValueError("method must be 'standard', 'minmax', or 'none'.")
    return scalers[method]().fit_transform(X)
