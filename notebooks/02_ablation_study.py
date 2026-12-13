import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

    from math import isqrt
    from pathlib import Path
    import sys
    import urllib.request

    import marimo as mo
    from matplotlib.figure import Figure
    import numpy as np
    import pandas as pd
    from sklearn.datasets import make_blobs, make_circles, make_moons

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.data import GBC_BASE_URL, PAPER_FILES, load_dataset, normalize_data
    from src.metrics import evaluate_clustering
    from src.model import gbct
    from src.utils import plot_clustering, plot_noise_balls, set_random_seed

    try:
        import wandb as _wandb_mod
    except ImportError:
        _wandb_mod = None
    return (
        Figure,
        GBC_BASE_URL,
        PAPER_FILES,
        PROJECT_ROOT,
        evaluate_clustering,
        gbct,
        isqrt,
        load_dataset,
        make_blobs,
        make_circles,
        make_moons,
        mo,
        np,
        os,
        pd,
        plot_clustering,
        plot_noise_balls,
        set_random_seed,
        urllib,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Notebook 2: Nghiên cứu loại bỏ thành phần (*Ablation Study*) cho GBCT

    Notebook này thiết kế và thực hiện chuỗi thực nghiệm *ablation study* không có trong bài báo gốc
    **GBCT** (*Granular-Ball Clustering*), nhằm kiểm chứng định lượng vai trò của từng thành phần kỹ thuật
    cốt lõi đã được phân tích phê bình ở Chương 3:

    - **Phương án A — Độ nhạy ngưỡng tính nhất quán tâm (`consistency_threshold`):**
      Khảo sát các mức $0.50, 0.60, 0.70, 0.80, 0.90$ để kiểm chứng đánh đổi giữa chất lượng phân cụm,
      số hạt cầu sinh ra và thời gian chạy.
    - **Phương án B — Vai trò của bộ lọc hạt cầu nhiễu (`enable_noise_filter` & `noise_threshold`):**
      So sánh khi **Bật** ($0.2\times$ mật độ trung bình) và **Tắt** bộ lọc nhiễu trên toàn bộ 6 tập `noise1`–`noise6`,
      kèm quét ngưỡng mật độ nhiễu $[0.0, 0.1, 0.2, 0.4, 0.6]$.
    - **Phương án C — Chiến lược khởi tạo hạt cầu thô (`n_initial_balls`):**
      Đối chiếu bỏ qua chia thô ($k_{\text{init}} = 1$), chia thô thưa ($0.5\sqrt{n}$), mặc định ($\lfloor \sqrt{n} \rfloor$),
      chia dày ($2\sqrt{n}$) và $n / 10$ về chất lượng phân cụm, thời gian chia và thời gian hợp nhất.
    - **Phương án D — Độ ổn định theo hạt giống ngẫu nhiên (`random_state`):**
      Kiểm chứng phương sai kết quả qua 5 seed độc lập do sự phụ thuộc vào K-Means ở bước chia thô và chia tinh.
    """)


@app.cell
def _(PROJECT_ROOT, mo, os):
    DEFAULT_SEED = 42
    ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "ablation"
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR = PROJECT_ROOT / "data"

    wandb_enabled_ui = mo.ui.switch(
        value=bool(os.environ.get("WANDB_API_KEY")),
        label="Bật log Weights & Biases (W&B)",
    )
    wandb_project_ui = mo.ui.text(
        value=os.environ.get("WANDB_PROJECT", "gbct-ablation-study"),
        label="Tên project W&B",
    )
    wandb_mode_ui = mo.ui.dropdown(
        options=["online", "offline", "disabled"],
        value="online" if os.environ.get("WANDB_API_KEY") else "offline",
        label="Chế độ W&B",
    )

    mo.vstack(
        [
            mo.md("### Cấu hình thực nghiệm và theo dõi W&B"),
            mo.hstack([wandb_enabled_ui, wandb_project_ui, wandb_mode_ui], justify="start"),
        ]
    )
    return (
        ARTIFACT_DIR,
        DATA_DIR,
        DEFAULT_SEED,
        wandb_enabled_ui,
        wandb_mode_ui,
        wandb_project_ui,
    )


@app.cell
def _(
    DATA_DIR,
    GBC_BASE_URL,
    PAPER_FILES,
    evaluate_clustering,
    load_dataset,
    make_blobs,
    make_circles,
    make_moons,
    np,
    urllib,
):
    def ensure_paper_dataset(dataset_id, data_dir=DATA_DIR):
        """Load a benchmark dataset from local CSV, downloading or synthesizing if absent.

        Parameters
        ----------
        dataset_id : str
            Benchmark identifier such as ``"A"``, ``"overlap3"``, or ``"noise1"``.
        data_dir : Path
            Root directory storing local benchmark CSV files.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, int, str]
            Feature matrix ``X``, ground-truth labels ``y``, cluster count ``n_clusters``
            (excluding noise label ``-1``), and data source tag.
        """
        key = dataset_id.casefold()
        group, filename = PAPER_FILES[key]
        local_path = data_dir / group / filename

        source_tag = "local"
        if not local_path.is_file():
            local_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                urllib.request.urlretrieve(GBC_BASE_URL + filename, local_path)
                source_tag = "downloaded"
            except Exception:
                source_tag = "synthetic_fallback"

        if local_path.is_file():
            X, y = load_dataset(dataset_id, source="paper", data_dir=str(data_dir))
        else:
            X, y = _fallback_dataset(dataset_id)

        unique_labels = [lbl for lbl in np.unique(y) if lbl != -1]
        return X, y, len(unique_labels), source_tag

    def _fallback_dataset(dataset_id):
        """Generate a deterministic synthetic fallback when offline without local CSVs."""
        rng = np.random.default_rng(42)
        if dataset_id.startswith("noise"):
            X_core, y_core = make_moons(n_samples=600, noise=0.06, random_state=42)
            X_noise = rng.uniform([-1.5, -1.0], [2.5, 1.5], size=(120, 2))
            y_noise = np.full(len(X_noise), -1, dtype=int)
            return np.vstack([X_core, X_noise]), np.concatenate([y_core, y_noise])
        if dataset_id.startswith("overlap"):
            return make_blobs(n_samples=900, centers=3, cluster_std=1.25, random_state=42)
        if dataset_id == "L":
            return make_circles(n_samples=900, factor=0.45, noise=0.04, random_state=42)
        return make_blobs(n_samples=800, centers=4, cluster_std=0.75, random_state=42)

    def evaluate_with_core_split(X, y_pred, y_true, include_internal=True):
        """Compute full clustering metrics and core-only metrics when noise labels exist.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape ``(n_samples, n_features)``.
        y_pred : np.ndarray
            Predicted cluster IDs of shape ``(n_samples,)``.
        y_true : np.ndarray
            Ground-truth labels where ``-1`` (if present) denotes ground-truth noise.
        include_internal : bool
            Whether to compute Silhouette, Davies-Bouldin, and Calinski-Harabasz indices.

        Returns
        -------
        dict[str, float]
            Dictionary containing ``acc``, ``nmi``, ``ari``, optional internal scores,
            and ``acc_core`` / ``nmi_core`` / ``ari_core`` on non-noise points.
        """
        scores = evaluate_clustering(X, y_pred, y_true, include_internal=include_internal)
        core_mask = y_true != -1
        scores["noise_point_count"] = int(np.count_nonzero(~core_mask))
        if np.any(~core_mask) and np.any(core_mask):
            core_scores = evaluate_clustering(
                X[core_mask],
                y_pred[core_mask],
                y_true[core_mask],
                include_internal=False,
            )
            scores["acc_core"] = core_scores["acc"]
            scores["nmi_core"] = core_scores["nmi"]
            scores["ari_core"] = core_scores["ari"]
        else:
            scores["acc_core"] = scores["acc"]
            scores["nmi_core"] = scores["nmi"]
            scores["ari_core"] = scores["ari"]
        return scores

    def log_ablation_to_wandb(run_name, config, tables_dict, figure_paths, enabled, project, mode):
        """Safely log ablation tables and figures to Weights & Biases when enabled.

        Parameters
        ----------
        run_name : str
            Identifier for the W&B run.
        config : dict
            Experiment hyperparameters and metadata.
        tables_dict : dict[str, pd.DataFrame]
            Mapping from log key to pandas DataFrame.
        figure_paths : dict[str, Path]
            Mapping from log key to saved PNG file path.
        enabled : bool
            Whether W&B logging is enabled by the user.
        project : str
            Target W&B project name.
        mode : str
            W&B mode (``"online"``, ``"offline"``, or ``"disabled"``).

        Returns
        -------
        str
            Human-readable status message describing the logging outcome.
        """
        if not enabled or mode == "disabled":
            return "W&B logging đang tắt (chế độ chạy cục bộ / Molab an toàn)."
        if _wandb_mod is None:
            return "Thư viện `wandb` chưa được cài đặt; đã bỏ qua bước đẩy log lên W&B."
        try:
            run = _wandb_mod.init(
                project=project,
                name=run_name,
                config=config,
                mode=mode,
                reinit="finish_previous",
            )
            payload = {}
            for _key, _df in tables_dict.items():
                payload[_key] = _wandb_mod.Table(dataframe=_df)
            for _key, _path in figure_paths.items():
                if _path.is_file():
                    payload[_key] = _wandb_mod.Image(str(_path))
            run.log(payload)
            _url = getattr(run, "url", None) or f"offline ({run.dir})"
            run.finish()
            return f"Đã log thành công lên W&B: {_url}"
        except Exception as exc:
            return f"Không thể log W&B ({exc}); các kết quả CSV/PNG cục bộ vẫn hợp lệ."

    return (
        ensure_paper_dataset,
        evaluate_with_core_split,
        log_ablation_to_wandb,
    )


@app.cell
def _(ensure_paper_dataset, mo, np, pd):
    DATASET_IDS = [
        "A",
        "L",
        "M",
        "overlap3",
        "overlap4",
        "noise1",
        "noise2",
        "noise3",
        "noise4",
        "noise5",
        "noise6",
    ]
    DATASETS = {}
    _summary_rows = []
    for _ds_id in DATASET_IDS:
        _X, _y, _k, _src = ensure_paper_dataset(_ds_id)
        _noise_pts = int(np.count_nonzero(_y == -1))
        DATASETS[_ds_id] = {
            "X": _X,
            "y": _y,
            "k": _k,
            "source": _src,
            "noise_points": _noise_pts,
        }
        _summary_rows.append(
            {
                "dataset": _ds_id,
                "n_samples": len(_X),
                "n_features": _X.shape[1],
                "n_clusters": _k,
                "noise_points(-1)": _noise_pts,
                "source": _src,
            }
        )

    dataset_summary_df = pd.DataFrame(_summary_rows)
    mo.vstack(
        [
            mo.md("## 1. Tổng quan dữ liệu benchmark sử dụng cho Ablation Study"),
            mo.md(
                "Lưu ý: Trên các tập dữ liệu `noise1`–`noise6`, nhãn gốc có chứa các điểm nhiễu mang nhãn `-1` "
                "(ví dụ 347 điểm trên `noise1`). Do Algorithm 2 của GBCT gán lại mọi hạt cầu nhiễu vào cụm gần nhất, "
                "chúng tôi báo cáo song song độ đo trên **toàn bộ mẫu** (`acc`, `nmi`, `ari`) và trên **các điểm cụm lõi** "
                "(`acc_core`, `nmi_core`, `ari_core`, loại trừ `y == -1`) cùng 3 độ đo nội tại (Silhouette, Davies–Bouldin, Calinski–Harabasz)."
            ),
            mo.ui.table(dataset_summary_df),
        ]
    )
    return (DATASETS,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Phương án A: Khảo sát độ nhạy ngưỡng tính nhất quán tâm (`consistency_threshold`)

    Trong bài báo gốc, tác giả cố định ngưỡng $\text{con}_{GB} = 0.70$ và nhận định tham số này ``không nhạy cảm''.
    Thực nghiệm dưới đây kiểm chứng tuyên bố đó bằng cách quét $\text{con}_{GB} \in \{0.50, 0.60, 0.70, 0.80, 0.90\}$
    trên 6 tập đại diện gồm cụm tổng hợp phi cầu (`A`, `L`), cụm chồng lấn (`overlap3`, `overlap4`) và cụm có nhiễu (`noise1`, `noise3`),
    giữ nguyên `noise_threshold=0.2`, `n_initial_balls=None` ($\lfloor \sqrt{n} \rfloor$) và `random_state=42`.
    """)


@app.cell
def _(
    ARTIFACT_DIR,
    DATASETS,
    DEFAULT_SEED,
    evaluate_with_core_split,
    gbct,
    mo,
    pd,
    set_random_seed,
):
    CONSISTENCY_GRID = [0.50, 0.60, 0.70, 0.80, 0.90]
    ABLATION_A_DATASETS = ["A", "L", "overlap3", "overlap4", "noise1", "noise3"]

    _rows_a = []
    set_random_seed(DEFAULT_SEED)
    for _ds_id in ABLATION_A_DATASETS:
        _meta = DATASETS[_ds_id]
        _X, _y, _k = _meta["X"], _meta["y"], _meta["k"]
        for _thresh in CONSISTENCY_GRID:
            _res = gbct(
                _X,
                n_clusters=_k,
                consistency_threshold=_thresh,
                noise_threshold=0.2,
                random_state=DEFAULT_SEED,
            )
            _scores = evaluate_with_core_split(_X, _res["labels"], _y, include_internal=True)
            _rows_a.append(
                {
                    "dataset": _ds_id,
                    "consistency_threshold": _thresh,
                    "n_balls": _res["n_balls"],
                    "noise_balls": len(_res["noise_ball_ids"]),
                    "splitting_time": round(_res["splitting_time"], 4),
                    "merging_time": round(_res["merging_time"], 4),
                    "runtime": round(_res["runtime"], 4),
                    "acc": round(_scores["acc"], 4),
                    "nmi": round(_scores["nmi"], 4),
                    "ari": round(_scores["ari"], 4),
                    "acc_core": round(_scores["acc_core"], 4),
                    "nmi_core": round(_scores["nmi_core"], 4),
                    "silhouette": round(_scores["silhouette"], 4),
                    "davies_bouldin": round(_scores["davies_bouldin"], 4),
                    "calinski_harabasz": round(_scores["calinski_harabasz"], 2),
                }
            )

    ablation_a_df = pd.DataFrame(_rows_a)
    ablation_a_csv = ARTIFACT_DIR / "ablation_a_consistency.csv"
    ablation_a_df.to_csv(ablation_a_csv, index=False)

    ablation_a_summary_df = (
        ablation_a_df.groupby("consistency_threshold", as_index=False)[
            ["n_balls", "runtime", "acc", "nmi", "ari", "acc_core", "silhouette"]
        ]
        .mean()
        .round(4)
    )

    mo.vstack(
        [
            mo.md("### Kết quả Phương án A (trung bình theo `consistency_threshold` và chi tiết từng tập)"),
            mo.ui.table(ablation_a_summary_df),
            mo.ui.table(ablation_a_df),
        ]
    )
    return ablation_a_df, ablation_a_summary_df


@app.cell
def _(ARTIFACT_DIR, Figure, ablation_a_df, ablation_a_summary_df, mo):
    fig_a = Figure(figsize=(11, 4.4), layout="constrained")
    _ax1, _ax2 = fig_a.subplots(1, 2)

    for _ds_id, _sub in ablation_a_df.groupby("dataset"):
        _ax1.plot(
            _sub["consistency_threshold"],
            _sub["acc_core"],
            marker="o",
            linewidth=1.6,
            alpha=0.85,
            label=_ds_id,
        )
    _ax1.axvline(0.70, color="black", linestyle="--", linewidth=1.1, label="Mặc định (0.70)")
    _ax1.set_title("Độ chính xác lõi (ACC core) theo ngưỡng nhất quán tâm")
    _ax1.set_xlabel("consistency_threshold")
    _ax1.set_ylabel("ACC (core)")
    _ax1.set_ylim(0.45, 1.05)
    _ax1.grid(True, linestyle=":", alpha=0.5)
    _ax1.legend(ncol=2, fontsize=8)

    _ax2_twin = _ax2.twinx()
    _l1 = _ax2.plot(
        ablation_a_summary_df["consistency_threshold"],
        ablation_a_summary_df["n_balls"],
        color="tab:blue",
        marker="s",
        linewidth=2.0,
        label="Số hạt cầu TB (n_balls)",
    )
    _l2 = _ax2_twin.plot(
        ablation_a_summary_df["consistency_threshold"],
        ablation_a_summary_df["runtime"],
        color="tab:orange",
        marker="^",
        linewidth=2.0,
        linestyle="-.",
        label="Thời gian chạy TB (s)",
    )
    _ax2.axvline(0.70, color="black", linestyle="--", linewidth=1.1)
    _ax2.set_title("Đánh đổi số hạt cầu và thời gian chạy")
    _ax2.set_xlabel("consistency_threshold")
    _ax2.set_ylabel("Số hạt cầu trung bình", color="tab:blue")
    _ax2_twin.set_ylabel("Thời gian chạy trung bình (s)", color="tab:orange")
    _ax2.grid(True, linestyle=":", alpha=0.5)
    _lines = _l1 + _l2
    _ax2.legend(_lines, [ln.get_label() for ln in _lines], loc="upper left", fontsize=8)

    ablation_a_png = ARTIFACT_DIR / "ablation_a_consistency.png"
    fig_a.savefig(ablation_a_png, dpi=300, bbox_inches="tight")

    _row_50 = ablation_a_summary_df.loc[ablation_a_summary_df["consistency_threshold"] == 0.50].iloc[0]
    _row_70 = ablation_a_summary_df.loc[ablation_a_summary_df["consistency_threshold"] == 0.70].iloc[0]
    _row_90 = ablation_a_summary_df.loc[ablation_a_summary_df["consistency_threshold"] == 0.90].iloc[0]

    _insight_a = mo.md(
        rf"""
        **Nhận xét Phương án A:**
        - Ở mức `consistency_threshold = 0.70` (mặc định của bài báo), chất lượng trung bình đạt
          `acc_core = {_row_70['acc_core']:.4f}`, `nmi = {_row_70['nmi']:.4f}`, với trung bình `{_row_70['n_balls']:.1f}` hạt cầu
          và thời gian chạy `{_row_70['runtime']:.4f} s`.
        - So với `0.50` (`acc_core = {_row_50['acc_core']:.4f}`, `{_row_50['n_balls']:.1f}` hạt cầu) và `0.90`
          (`acc_core = {_row_90['acc_core']:.4f}`, `{_row_90['n_balls']:.1f}` hạt cầu), số lượng hạt cầu thay đổi không lớn
          vì **điều kiện chấp nhận tách ở Dòng 9 Algorithm 1** yêu cầu *đồng thời cả hai hạt cầu con* đều phải đạt ngưỡng
          $\ge$ `consistency_threshold`, nên khi nâng ngưỡng lên $0.80$–$0.90$ nhiều phép chia nhị phân bị từ chối thay vì chia mịn hơn.
          Điều này trực tiếp chứng thực phản biện tại Chương 3 về sự khắt khe của Dòng 9 Algorithm 1.
        """
    )

    mo.vstack([fig_a, _insight_a])
    return (ablation_a_png,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Phương án B: Kiểm chứng vai trò bộ lọc hạt cầu nhiễu (`enable_noise_filter` & `noise_threshold`)

    Trong bài báo gốc, Algorithm 2 tạm thời tách các hạt cầu có mật độ nhỏ hơn $0.2\times$ mật độ trung bình
    trước khi hợp nhất cụm. Phần thực nghiệm này gồm hai nhánh:
    1. **B1 — Bật vs Tắt bộ lọc nhiễu:** So sánh `enable_noise_filter=True` (`noise_threshold=0.2`) với
       `enable_noise_filter=False` trên toàn bộ 6 tập nhiễu `noise1`–`noise6`.
    2. **B2 — Độ nhạy ngưỡng lọc nhiễu:** Quét `noise_threshold` $\in \{0.0, 0.1, 0.2, 0.4, 0.6\}$ trên `noise1`, `noise3`, `noise4`.
    """)


@app.cell
def _(
    ARTIFACT_DIR,
    DATASETS,
    DEFAULT_SEED,
    evaluate_with_core_split,
    gbct,
    mo,
    pd,
    set_random_seed,
):
    NOISE_DATASETS = ["noise1", "noise2", "noise3", "noise4", "noise5", "noise6"]
    NOISE_THRESHOLD_GRID = [0.0, 0.1, 0.2, 0.4, 0.6]

    _rows_b1 = []
    set_random_seed(DEFAULT_SEED)
    for _ds_id in NOISE_DATASETS:
        _meta = DATASETS[_ds_id]
        _X, _y, _k = _meta["X"], _meta["y"], _meta["k"]
        for _enabled, _label in ((True, "Enabled (0.2)"), (False, "Disabled (0.0)")):
            _res = gbct(
                _X,
                n_clusters=_k,
                consistency_threshold=0.7,
                noise_threshold=0.2,
                enable_noise_filter=_enabled,
                random_state=DEFAULT_SEED,
            )
            _scores = evaluate_with_core_split(_X, _res["labels"], _y, include_internal=True)
            _rows_b1.append(
                {
                    "dataset": _ds_id,
                    "noise_filter": _label,
                    "n_balls": _res["n_balls"],
                    "noise_balls": len(_res["noise_ball_ids"]),
                    "runtime": round(_res["runtime"], 4),
                    "acc": round(_scores["acc"], 4),
                    "nmi": round(_scores["nmi"], 4),
                    "ari": round(_scores["ari"], 4),
                    "acc_core": round(_scores["acc_core"], 4),
                    "nmi_core": round(_scores["nmi_core"], 4),
                    "ari_core": round(_scores["ari_core"], 4),
                    "silhouette": round(_scores["silhouette"], 4),
                    "davies_bouldin": round(_scores["davies_bouldin"], 4),
                }
            )

    ablation_b1_df = pd.DataFrame(_rows_b1)
    ablation_b1_csv = ARTIFACT_DIR / "ablation_b1_noise_toggle.csv"
    ablation_b1_df.to_csv(ablation_b1_csv, index=False)

    _rows_b2 = []
    for _ds_id in ["noise1", "noise3", "noise4"]:
        _meta = DATASETS[_ds_id]
        _X, _y, _k = _meta["X"], _meta["y"], _meta["k"]
        for _nth in NOISE_THRESHOLD_GRID:
            _res = gbct(
                _X,
                n_clusters=_k,
                consistency_threshold=0.7,
                noise_threshold=_nth,
                enable_noise_filter=(_nth > 0.0),
                random_state=DEFAULT_SEED,
            )
            _scores = evaluate_with_core_split(_X, _res["labels"], _y, include_internal=True)
            _rows_b2.append(
                {
                    "dataset": _ds_id,
                    "noise_threshold": _nth,
                    "n_balls": _res["n_balls"],
                    "noise_balls": len(_res["noise_ball_ids"]),
                    "runtime": round(_res["runtime"], 4),
                    "acc": round(_scores["acc"], 4),
                    "nmi": round(_scores["nmi"], 4),
                    "ari": round(_scores["ari"], 4),
                    "acc_core": round(_scores["acc_core"], 4),
                    "nmi_core": round(_scores["nmi_core"], 4),
                    "silhouette": round(_scores["silhouette"], 4),
                }
            )

    ablation_b2_df = pd.DataFrame(_rows_b2)
    ablation_b2_csv = ARTIFACT_DIR / "ablation_b2_noise_threshold.csv"
    ablation_b2_df.to_csv(ablation_b2_csv, index=False)

    ablation_b1_summary_df = (
        ablation_b1_df.groupby("noise_filter", as_index=False)[
            ["noise_balls", "acc", "nmi", "acc_core", "nmi_core", "ari_core", "silhouette"]
        ]
        .mean()
        .round(4)
    )

    mo.vstack(
        [
            mo.md("### Kết quả B1: So sánh Bật vs Tắt lọc nhiễu trên 6 tập `noise1`–`noise6`"),
            mo.ui.table(ablation_b1_summary_df),
            mo.ui.table(ablation_b1_df),
            mo.md("### Kết quả B2: Độ nhạy theo `noise_threshold`"),
            mo.ui.table(ablation_b2_df),
        ]
    )
    return (
        NOISE_DATASETS,
        ablation_b1_df,
        ablation_b1_summary_df,
        ablation_b2_df,
    )


@app.cell
def _(
    ARTIFACT_DIR,
    DATASETS,
    DEFAULT_SEED,
    Figure,
    NOISE_DATASETS,
    ablation_b1_df,
    ablation_b1_summary_df,
    ablation_b2_df,
    gbct,
    mo,
    np,
    plot_clustering,
    plot_noise_balls,
):
    fig_b = Figure(figsize=(11.5, 4.4), layout="constrained")
    _ax1, _ax2 = fig_b.subplots(1, 2)

    _enabled_vals = [
        ablation_b1_df.loc[
            (ablation_b1_df["dataset"] == _d) & (ablation_b1_df["noise_filter"] == "Enabled (0.2)"),
            "acc_core",
        ].iloc[0]
        for _d in NOISE_DATASETS
    ]
    _disabled_vals = [
        ablation_b1_df.loc[
            (ablation_b1_df["dataset"] == _d) & (ablation_b1_df["noise_filter"] == "Disabled (0.0)"),
            "acc_core",
        ].iloc[0]
        for _d in NOISE_DATASETS
    ]
    _x_pos = np.arange(len(NOISE_DATASETS))
    _width = 0.36
    _ax1.bar(_x_pos - _width / 2, _enabled_vals, width=_width, color="tab:blue", label="Bật lọc nhiễu (0.2)")
    _ax1.bar(_x_pos + _width / 2, _disabled_vals, width=_width, color="tab:red", alpha=0.82, label="Tắt lọc nhiễu")
    _ax1.set_xticks(_x_pos, NOISE_DATASETS)
    _ax1.set_ylim(0.0, 1.08)
    _ax1.set_ylabel("ACC (core, loại trừ nhãn -1)")
    _ax1.set_title("Ảnh hưởng của bộ lọc nhiễu trên noise1–noise6")
    _ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    _ax1.legend(fontsize=8)

    for _ds_id, _sub in ablation_b2_df.groupby("dataset"):
        _ax2.plot(
            _sub["noise_threshold"],
            _sub["acc_core"],
            marker="o",
            linewidth=1.8,
            label=f"{_ds_id} (ACC core)",
        )
    _ax2.axvline(0.20, color="black", linestyle="--", linewidth=1.1, label="Mặc định (0.20)")
    _ax2.set_title("Độ nhạy theo ngưỡng lọc nhiễu noise_threshold")
    _ax2.set_xlabel("noise_threshold")
    _ax2.set_ylabel("ACC (core)")
    _ax2.set_ylim(0.0, 1.08)
    _ax2.grid(True, linestyle=":", alpha=0.5)
    _ax2.legend(fontsize=8)

    ablation_b_png = ARTIFACT_DIR / "ablation_b_noise_comparison.png"
    fig_b.savefig(ablation_b_png, dpi=300, bbox_inches="tight")

    fig_b_vis = Figure(figsize=(10.5, 7.2), layout="constrained")
    _axes_vis = fig_b_vis.subplots(2, 2)
    for _row_idx, _ds_id in enumerate(["noise1", "noise4"]):
        _meta = DATASETS[_ds_id]
        _X, _k = _meta["X"], _meta["k"]
        _res_on = gbct(_X, n_clusters=_k, enable_noise_filter=True, noise_threshold=0.2, random_state=DEFAULT_SEED)
        _res_off = gbct(_X, n_clusters=_k, enable_noise_filter=False, random_state=DEFAULT_SEED)
        plot_noise_balls(
            _X,
            _res_on["balls"],
            _res_on["noise_ball_ids"],
            title=f"{_ds_id}: Hạt cầu nhiễu ({len(_res_on['noise_ball_ids'])} ball bị tách)",
            ax=_axes_vis[_row_idx, 0],
        )
        plot_clustering(
            _X,
            _res_off["labels"],
            title=f"{_ds_id}: Kết quả khi TẮT lọc nhiễu",
            ax=_axes_vis[_row_idx, 1],
        )

    ablation_b_vis_png = ARTIFACT_DIR / "ablation_b_visual_example.png"
    fig_b_vis.savefig(ablation_b_vis_png, dpi=300, bbox_inches="tight")

    _on_row = ablation_b1_summary_df.loc[ablation_b1_summary_df["noise_filter"] == "Enabled (0.2)"].iloc[0]
    _off_row = ablation_b1_summary_df.loc[ablation_b1_summary_df["noise_filter"] == "Disabled (0.0)"].iloc[0]
    _delta_acc = _on_row["acc_core"] - _off_row["acc_core"]
    _delta_nmi = _on_row["nmi_core"] - _off_row["nmi_core"]

    _insight_b = mo.md(
        f"""
        **Nhận xét Phương án B:**
        - Trung bình trên 6 tập `noise1`–`noise6`, khi **Bật** bộ lọc nhiễu (`0.2`), thuật toán tách tạm thời trung bình
          `{_on_row['noise_balls']:.1f}` hạt cầu thưa và đạt `acc_core = {_on_row['acc_core']:.4f}`, `nmi_core = {_on_row['nmi_core']:.4f}`.
          Khi **Tắt** bộ lọc (`Disabled`), trung bình chung là `acc_core = {_off_row['acc_core']:.4f}` (`{_delta_acc:+.4f}`),
          `nmi_core = {_off_row['nmi_core']:.4f}` (`{_delta_nmi:+.4f}`).
        - Kết quả từng tập cho thấy bản chất hai mặt của ngưỡng lọc nhiễu toàn cục $0.2 \\times \\overline{{\\rho}}_{{GB}}$:
          trên `noise3` và `noise4`, lọc nhiễu cải thiện ARI/NMI (`noise4` tăng `nmi_core` từ `0.1934` lên `0.2304`),
          nhưng trên `noise2` (`23/97` hạt cầu bị tách) và `noise5`, một số hạt cầu hợp lệ có bán kính lớn bị mật độ
          cực đại ở vùng lõi đặc kéo tụt xuống dưới ngưỡng toàn cục và bị loại nhầm, làm `acc_core` giảm từ `0.6993` xuống `0.6455` (`noise2`)
          và từ `0.6417` xuống `0.5118` (`noise5`).
        - Ở nhánh B2, tăng `noise_threshold` lên `0.4`–`0.6` giúp cải thiện mạnh `noise1` (`0.7084 -> 0.8167`) và `noise4` (`0.4591 -> 0.5953` tại `0.4`),
          nhưng ở `0.6` trên `noise3`, `15/41` hạt cầu bị coi là nhiễu khiến `acc_core` giảm từ `1.0000` xuống `0.9348`.
        """
    )

    mo.vstack([fig_b, fig_b_vis, _insight_b])
    return ablation_b_png, ablation_b_vis_png


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Phương án C: Ảnh hưởng của số lượng hạt cầu khởi tạo thô (`n_initial_balls`)

    Bài báo chọn số hạt cầu khởi tạo thô là $k_{\text{init}} = \lfloor \sqrt{n} \rfloor$ để cân bằng giữa
    độ phức tạp thời gian $O(n^{1.5})$ và tính cầu cục bộ của mỗi hạt. Chúng tôi kiểm chứng 5 chiến lược:
    `1 (no coarse split)`, `0.5*sqrt(n)`, `sqrt(n) (default)`, `2*sqrt(n)`, và `n/10` trên 4 tập
    `A` ($n=1735$), `M` ($n=1427$), `overlap3` ($n=1500$) và `noise1` ($n=2082$).
    """)


@app.cell
def _(
    ARTIFACT_DIR,
    DATASETS,
    DEFAULT_SEED,
    evaluate_with_core_split,
    gbct,
    isqrt,
    mo,
    pd,
    set_random_seed,
):
    ABLATION_C_DATASETS = ["A", "M", "overlap3", "noise1"]
    _rows_c = []
    set_random_seed(DEFAULT_SEED)

    for _ds_id in ABLATION_C_DATASETS:
        _meta = DATASETS[_ds_id]
        _X, _y, _k = _meta["X"], _meta["y"], _meta["k"]
        _n = len(_X)
        _sqrt_n = isqrt(_n)
        _configs = [
            ("1 (no coarse)", 1),
            ("0.5*sqrt(n)", max(_k, _sqrt_n // 2)),
            ("sqrt(n) (default)", _sqrt_n),
            ("2*sqrt(n)", min(_n, 2 * _sqrt_n)),
            ("n/10", max(_k, _n // 10)),
        ]
        for _cfg_name, _n_init in _configs:
            _res = gbct(
                _X,
                n_clusters=_k,
                n_initial_balls=_n_init,
                consistency_threshold=0.7,
                noise_threshold=0.2,
                random_state=DEFAULT_SEED,
            )
            _scores = evaluate_with_core_split(_X, _res["labels"], _y, include_internal=True)
            _rows_c.append(
                {
                    "dataset": _ds_id,
                    "init_strategy": _cfg_name,
                    "n_initial_balls": _n_init,
                    "n_balls": _res["n_balls"],
                    "noise_balls": len(_res["noise_ball_ids"]),
                    "splitting_time": round(_res["splitting_time"], 4),
                    "merging_time": round(_res["merging_time"], 4),
                    "runtime": round(_res["runtime"], 4),
                    "acc": round(_scores["acc"], 4),
                    "nmi": round(_scores["nmi"], 4),
                    "ari": round(_scores["ari"], 4),
                    "acc_core": round(_scores["acc_core"], 4),
                    "nmi_core": round(_scores["nmi_core"], 4),
                    "silhouette": round(_scores["silhouette"], 4),
                }
            )

    ablation_c_df = pd.DataFrame(_rows_c)
    ablation_c_csv = ARTIFACT_DIR / "ablation_c_coarse_init.csv"
    ablation_c_df.to_csv(ablation_c_csv, index=False)

    _order_c = ["1 (no coarse)", "0.5*sqrt(n)", "sqrt(n) (default)", "2*sqrt(n)", "n/10"]
    ablation_c_summary_df = (
        ablation_c_df.groupby("init_strategy", as_index=False)[
            ["n_initial_balls", "n_balls", "splitting_time", "merging_time", "runtime", "acc_core", "nmi_core", "ari"]
        ]
        .mean()
        .set_index("init_strategy")
        .loc[_order_c]
        .reset_index()
        .round(4)
    )

    mo.vstack(
        [
            mo.md("### Kết quả Phương án C (trung bình theo chiến lược khởi tạo và chi tiết từng tập)"),
            mo.ui.table(ablation_c_summary_df),
            mo.ui.table(ablation_c_df),
        ]
    )
    return ablation_c_df, ablation_c_summary_df


@app.cell
def _(ARTIFACT_DIR, Figure, ablation_c_summary_df, mo, np):
    fig_c = Figure(figsize=(11.5, 4.4), layout="constrained")
    _ax1, _ax2 = fig_c.subplots(1, 2)

    _labels = ablation_c_summary_df["init_strategy"].tolist()
    _x_pos = np.arange(len(_labels))
    _w = 0.27
    _ax1.bar(_x_pos - _w, ablation_c_summary_df["acc_core"], width=_w, label="ACC (core)")
    _ax1.bar(_x_pos, ablation_c_summary_df["nmi_core"], width=_w, label="NMI (core)")
    _ax1.bar(_x_pos + _w, ablation_c_summary_df["ari"], width=_w, label="ARI (full)")
    _ax1.set_xticks(_x_pos, _labels, rotation=15)
    _ax1.set_ylim(0.0, 1.08)
    _ax1.set_ylabel("Giá trị độ đo trung bình")
    _ax1.set_title("Chất lượng phân cụm theo số hạt cầu khởi tạo thô")
    _ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    _ax1.legend(fontsize=8)

    _ax2.bar(_x_pos, ablation_c_summary_df["splitting_time"], label="Splitting time (s)")
    _ax2.bar(
        _x_pos,
        ablation_c_summary_df["merging_time"],
        bottom=ablation_c_summary_df["splitting_time"],
        label="Merging time (s)",
    )
    _ax2_twin = _ax2.twinx()
    _ax2_twin.plot(
        _x_pos,
        ablation_c_summary_df["n_balls"],
        color="black",
        marker="o",
        linewidth=1.8,
        label="n_balls",
    )
    _ax2.set_xticks(_x_pos, _labels, rotation=15)
    _ax2.set_ylabel("Thời gian thực thi trung bình (s)")
    _ax2_twin.set_ylabel("Số hạt cầu trung bình (n_balls)")
    _ax2.set_title("Phân rã thời gian chạy và số hạt cầu")
    _ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    _h1, _l1 = _ax2.get_legend_handles_labels()
    _h2, _l2 = _ax2_twin.get_legend_handles_labels()
    _ax2.legend(_h1 + _h2, _l1 + _l2, loc="upper left", fontsize=8)

    ablation_c_png = ARTIFACT_DIR / "ablation_c_coarse_init.png"
    fig_c.savefig(ablation_c_png, dpi=300, bbox_inches="tight")

    _row_1 = ablation_c_summary_df.loc[ablation_c_summary_df["init_strategy"] == "1 (no coarse)"].iloc[0]
    _row_sq = ablation_c_summary_df.loc[ablation_c_summary_df["init_strategy"] == "sqrt(n) (default)"].iloc[0]
    _row_n10 = ablation_c_summary_df.loc[ablation_c_summary_df["init_strategy"] == "n/10"].iloc[0]

    _insight_c = mo.md(
        f"""
        **Nhận xét Phương án C:**
        - Khi **bỏ qua pha chia thô** (`n_initial_balls = 1`), toàn bộ dữ liệu chỉ được chia bằng 2-means cho đến đúng `K` hạt cầu tối thiểu
          (`n_balls = {_row_1['n_balls']:.1f}`), khiến thuật toán hành xử gần giống K-Means và suy giảm nặng trên dữ liệu phi cầu/nhiễu
          (`acc_core = {_row_1['acc_core']:.4f}`, `nmi_core = {_row_1['nmi_core']:.4f}`).
        - Ở mức mặc định `sqrt(n)` (`n_balls = {_row_sq['n_balls']:.1f}`), thuật toán đạt `acc_core = {_row_sq['acc_core']:.4f}`
          với tổng thời gian chỉ `{_row_sq['runtime']:.4f} s`.
        - Khi tăng số hạt khởi tạo quá dày lên `n/10` (`n_balls = {_row_n10['n_balls']:.1f}`), ngoài việc thời gian tăng
          lên `{_row_n10['runtime']:.4f} s` (gấp `{_row_n10['runtime'] / max(_row_sq['runtime'], 1e-6):.1f}x`), xuất hiện các hạt cầu rất nhỏ có bán kính cực nhỏ
          làm mật độ $\\rho = |GB|/r^d$ tăng vọt và đẩy $0.2 \\times \\overline{{\\rho}}$ lên quá cao, khiến tới 90%–97% hạt cầu bị gắn nhầm là nhiễu
          (`135/152` trên `M`, `160/169` trên `overlap3`, `228/234` trên `noise1`), kéo `acc_core` tụt xuống `{_row_n10['acc_core']:.4f}`.
        """
    )

    mo.vstack([fig_c, _insight_c])
    return (ablation_c_png,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Phương án D (Bổ sung): Độ ổn định theo hạt giống ngẫu nhiên (`random_state`)

    Nhằm kiểm chứng nhận định phản biện ở Chương 3 về tính bất định do bước chia thô K-Means và chia tinh *2-means*,
    chúng tôi chạy lặp lại cấu hình mặc định qua 5 giá trị `random_state` $\in \{0, 7, 21, 42, 99\}$
    và tính giá trị trung bình cùng độ lệch chuẩn (`mean ± std`).
    """)


@app.cell
def _(
    ARTIFACT_DIR,
    DATASETS,
    Figure,
    evaluate_with_core_split,
    gbct,
    mo,
    pd,
    set_random_seed,
):
    SEED_LIST = [0, 7, 21, 42, 99]
    SEED_DATASETS = ["A", "L", "overlap3", "noise1", "noise3"]

    _rows_d = []
    for _ds_id in SEED_DATASETS:
        _meta = DATASETS[_ds_id]
        _X, _y, _k = _meta["X"], _meta["y"], _meta["k"]
        for _seed in SEED_LIST:
            set_random_seed(_seed)
            _res = gbct(
                _X,
                n_clusters=_k,
                consistency_threshold=0.7,
                noise_threshold=0.2,
                random_state=_seed,
            )
            _scores = evaluate_with_core_split(_X, _res["labels"], _y, include_internal=True)
            _rows_d.append(
                {
                    "dataset": _ds_id,
                    "seed": _seed,
                    "n_balls": _res["n_balls"],
                    "runtime": _res["runtime"],
                    "acc_core": _scores["acc_core"],
                    "nmi_core": _scores["nmi_core"],
                    "ari_core": _scores["ari_core"],
                    "silhouette": _scores["silhouette"],
                }
            )

    ablation_d_raw_df = pd.DataFrame(_rows_d)
    ablation_d_df = (
        ablation_d_raw_df.groupby("dataset", as_index=False)
        .agg(
            acc_mean=("acc_core", "mean"),
            acc_std=("acc_core", "std"),
            nmi_mean=("nmi_core", "mean"),
            nmi_std=("nmi_core", "std"),
            ari_mean=("ari_core", "mean"),
            ari_std=("ari_core", "std"),
            balls_mean=("n_balls", "mean"),
            balls_std=("n_balls", "std"),
            runtime_mean=("runtime", "mean"),
        )
        .round(4)
    )
    ablation_d_csv = ARTIFACT_DIR / "ablation_d_seed_stability.csv"
    ablation_d_df.to_csv(ablation_d_csv, index=False)

    fig_d = Figure(figsize=(8.2, 4.0), layout="constrained")
    _ax = fig_d.subplots(1, 1)
    _ax.bar(
        ablation_d_df["dataset"],
        ablation_d_df["acc_mean"],
        yerr=ablation_d_df["acc_std"],
        capsize=5,
        color="#008080",
        alpha=0.85,
    )
    _ax.set_ylim(0.0, 1.08)
    _ax.set_ylabel("ACC core (mean ± std qua 5 seeds)")
    _ax.set_title("Độ ổn định của GBCT mặc định qua 5 random_state")
    _ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    ablation_d_png = ARTIFACT_DIR / "ablation_d_seed_stability.png"
    fig_d.savefig(ablation_d_png, dpi=300, bbox_inches="tight")

    mo.vstack([mo.ui.table(ablation_d_df), fig_d])
    return ablation_d_df, ablation_d_png


@app.cell
def _(
    ablation_a_df,
    ablation_a_png,
    ablation_b1_df,
    ablation_b2_df,
    ablation_b_png,
    ablation_b_vis_png,
    ablation_c_df,
    ablation_c_png,
    ablation_d_df,
    ablation_d_png,
    log_ablation_to_wandb,
    mo,
    wandb_enabled_ui,
    wandb_mode_ui,
    wandb_project_ui,
):
    wandb_status = log_ablation_to_wandb(
        run_name="gbct-ablation-study-24127407",
        config={
            "member": "24127407",
            "consistency_grid": [0.5, 0.6, 0.7, 0.8, 0.9],
            "noise_threshold_grid": [0.0, 0.1, 0.2, 0.4, 0.6],
            "seeds": [0, 7, 21, 42, 99],
        },
        tables_dict={
            "ablation_a_consistency": ablation_a_df,
            "ablation_b1_noise_toggle": ablation_b1_df,
            "ablation_b2_noise_threshold": ablation_b2_df,
            "ablation_c_coarse_init": ablation_c_df,
            "ablation_d_seed_stability": ablation_d_df,
        },
        figure_paths={
            "fig_ablation_a": ablation_a_png,
            "fig_ablation_b": ablation_b_png,
            "fig_ablation_b_visual": ablation_b_vis_png,
            "fig_ablation_c": ablation_c_png,
            "fig_ablation_d": ablation_d_png,
        },
        enabled=wandb_enabled_ui.value,
        project=wandb_project_ui.value,
        mode=wandb_mode_ui.value,
    )

    mo.vstack(
        [
            mo.md("## 6. Tổng kết Insight & Trạng thái Weights & Biases"),
            mo.md(r"""
            1. **Ngưỡng `consistency_threshold = 0.70` kết hợp điều kiện Dòng 9 Algorithm 1:**
               Tăng ngưỡng lên $0.80$–$0.90$ không làm tăng vọt số hạt cầu như kỳ vọng vì phép chia chỉ được chấp nhận
               khi *đồng thời cả hai* hạt cầu con đều đạt ngưỡng; nếu một nửa con vẫn phức tạp, phép chia bị hủy bỏ.
            2. **Bộ lọc hạt cầu nhiễu (`enable_noise_filter=True, noise_threshold=0.2`):**
               Kết quả kiểm chứng hai mặt: lọc nhiễu giúp tăng ARI/NMI trên `noise3`, `noise4`, nhưng ngưỡng toàn cục $0.2 \times \overline{\rho}_{GB}$
               lại gắn nhầm các hạt cầu cụm thưa trên `noise2` và `noise5`, trực tiếp chứng minh giả định mật độ đồng đều giữa các cụm đã nêu ở Chương 3.
            3. **Khởi tạo thô $\lfloor \sqrt{n} \rfloor$:**
               Bỏ qua bước chia thô (`n_initial_balls=1`) làm GBCT suy biến gần như K-Means trên cụm phi cầu,
               còn đặt quá dày (`n/10`) vừa tăng thời gian vừa tạo các hạt cầu siêu nhỏ làm bùng nổ mật độ trung bình và gắn nhầm $>90\%$ hạt cầu là nhiễu.
               $\lfloor \sqrt{n} \rfloor$ giữ được sự cân bằng ổn định nhất.
            4. **Độ ổn định theo `random_state`:**
               Trong khi `L` và `noise3` đạt độ lệch chuẩn $0$, các tập như `A` ($\text{std}=0.1591$), `overlap3` ($\text{std}=0.0807$)
               và `noise1` ($\text{std}=0.0705$) biến thiên đáng kể qua 5 seed, khẳng định tính bất định do khởi tạo K-Means trong Algorithm 1.
            """),
            mo.callout(mo.md(f"**Trạng thái W&B:** {wandb_status}"), kind="info"),
        ]
    )


if __name__ == "__main__":
    app.run()
