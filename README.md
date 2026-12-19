# COMPREHENSION OF GBCT

## ASSIGNMENT

*Read `docs/checklist.md` for more details tasks.*

| member | sections to do | status | deadline |
| --- | --- | --- | --- |
| 24127441 | Giai đoạn 2: 1, 2 | TODO | 10/12/2026 |
| 24127407 | Giai đoạn 2: 3 | TODO | 10/12/2026 |
| 24127137 | Giai đoạn 3: 1 | TODO | 10/12/2026 |
| 24127441 | Giai đoạn 3: 2 notebook 1 | TODO | 13/12/2026 |
| 24127407 | Giai đoạn 2: 2 notebook 2 | TODO | 13/12/2026 |
| 24127137 | Giai đoạn 3: 1 notebook 3 | TODO | 13/12/2026 |


## PROJECT STRUCTURE

```text
cluster-gbct/
├── README.md                     # Project index: team members, task assignments, setup guide, and Colab / W&B mapping table
├── Report.pdf                    # Final IEEE conference format report (10–15 pages) placed at the root level
├── requirements.txt              # Python 3.9+ dependencies (numpy, scipy, scikit-learn, wandb, matplotlib, etc.)
├── paper/
│   └── GBCT.pdf                  # Original GBCT paper PDF
├── notebooks/
│   ├── 01_main_experiments.ipynb # Jupyter notebook (run on Colab): Main reproduction (Synthetic, Real, Overlapping, Noise datasets)
│   ├── 02_ablation_study.ipynb   # Jupyter notebook (run on Colab): Custom ablation study (e.g., center consistency threshold / noise filtering)
│   └── 03_new_dataset.ipynb      # Jupyter notebook (run on Colab): Evaluation & analysis on an external/new dataset
├── src/
│   ├── __init__.py
│   ├── gbct.py                   # Core GBCT implementation from scratch (Coarse/Fine splitting, Center Consistency, Merging)
│   ├── adaptive_gbct.py          # Parameter-free Adaptive GBCT variant (automatic K detection)
│   ├── baselines.py              # Wrappers for baseline algorithms (KM, DBSCAN, DP, SC, AC, etc.)
│   ├── data.py                   # Paper datasets, local CSV, Hugging Face/Kaggle loading and preprocessing
│   ├── metrics.py                # Clustering evaluation metrics (ACC with Hungarian matching, NMI, ARI, Silhouette, etc.)
│   └── utils.py                  # Visualization, random seed setup, and partition checks
└── data/                         # Local storage for small datasets (large datasets hosted on Hugging Face or Kaggle)
    ├── synthetic/
    ├── real/
    ├── overlapping/
    └── noise/
```

*Note: `src/` and `data/` structures will be different when implemented by 24127137.
However, implementation must not fall outside of the folder and contracts of
implementation must be defined clearly so the notebooks can utilize them.*

## SETUP GUIDE

Load paper datasets from `data/` using IDs `A`–`O`, `cell`, `soybean`,
`mushroom`, `overlap1`–`overlap4`, and `noise1`–`noise6`.

```python
from src.data import load_dataset, normalize_data

X, y = load_dataset("data/synthetic/A_y.csv")
X = normalize_data(X, method="none")
```

Benchmark IDs such as `load_dataset("A")` and paths relative to `data/`
such as `load_dataset("synthetic/A_y.csv")` also work.

Soybean is loaded from `data/real/soybean-large.data` + `soybean-large.test`
(683 samples, 19 classes). See "Lưu ý về src" below for the `?` missing-value issue.

## TESTING GUIDE

See the [GBCT handoff and benchmark guide](docs/README.md) to run the three
pytest cases and generate figures for the synthetic, noise, and overlap datasets.

## COLAB and W&B

| Notebook | Open in Colab | W&B |
| --- | --- | --- |
| 01 – Main experiments | [Open](https://colab.research.google.com/github/TheBrilliantCoder/cluster-gbct/blob/main/notebooks/01_main_experiments.ipynb) | [cluster-gbct](https://forge.coreweave.com/wandb/nguyenthanhtruc-hcmus/cluster-gbct) |
| 02 – Ablation study | [Open](https://colab.research.google.com/github/TheBrilliantCoder/cluster-gbct/blob/main/notebooks/02_ablation_study.ipynb) | [cluster-gbct](https://forge.coreweave.com/wandb/nguyenthanhtruc-hcmus/cluster-gbct) |
| 03 – New dataset | [Open](https://colab.research.google.com/github/TheBrilliantCoder/cluster-gbct/blob/main/notebooks/03_new_dataset.ipynb) | [cluster-gbct](https://forge.coreweave.com/wandb/nguyenthanhtruc-hcmus/cluster-gbct) |

*Các link Colab chỉ hoạt động sau khi các notebook đã được merge vào `main`
(cell thiết lập clone nhánh `main`).*

### Chạy trên Colab

1. Mở link Open-in-Colab của notebook ở bảng trên.
2. Mở tab Secrets (biểu tượng chìa khóa) và thêm 4 secret:
   - `WANDB_API_KEY`: lấy trong phần cài đặt tài khoản trên forge.coreweave.com → API keys
   - `WANDB_ENTITY`: `nguyenthanhtruc-hcmus`
   - `WANDB_PROJECT`: `cluster-gbct`
   - `WANDB_BASE_URL`: `https://api.forge.coreweave.com`

   Notebook 01/02 chỉ bắt buộc `WANDB_API_KEY` (ba biến còn lại đã có giá trị mặc định), còn Notebook 03 cần đủ cả 4 biến trong `.env`.
3. Bật "Notebook access" cho từng secret.
4. Chọn Runtime ▸ Run all. Cell đầu tiên clone repo, cài `wandb` và đọc các secret;
   W&B tự bật khi có `WANDB_API_KEY`, nếu không có thì notebook vẫn chạy và bỏ qua W&B.

### Chạy local

Chạy `uv sync --group dev` (cần `python-dotenv` cho Notebook 03), sao chép `.env.example` thành `.env`,
điền `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT`, `WANDB_BASE_URL`, rồi mở notebook bên trong repo.

**Không bao giờ commit API key** (kiểm tra `.env` nằm trong `.gitignore`, không dán key vào notebook).

### Lưu ý về Notebook 3 (chưa cập nhật)

Notebook 3 chưa được cập nhật theo notebook 1–2, còn các việc sau:

- (a) Chưa có cell thiết lập Colab dùng chung: notebook yêu cầu chạy bên trong repo và đọc `.env` bằng python-dotenv, nên chưa chạy được trên Colab.
- (b) Kết quả ghi vào `artifacts/gbct-new/`, thư mục này bị `.gitignore` bỏ qua nên kết quả không được commit.
- (c) Checklist yêu cầu dữ liệu từ Kaggle/Hugging Face nhưng Digits được nạp từ `sklearn`; cần nguồn Kaggle/HF hoặc ít nhất link nguồn dữ liệu.
- (d) Phần mô tả ghi "trên cả hai tập dữ liệu" nhưng chỉ dùng Digits.
- (e) Chỉ chạy một seed (42).
- (f) Adaptive GBCT gộp toàn bộ Digits thành 1 cụm; cần kiểm tra có phải lỗi của `estimate_optimal_clusters` hay không trước khi kết luận là hạn chế của thuật toán.
- (g) Log W&B ở đây theo cách riêng (mỗi phương pháp một run) và chưa được chạy thử.

### Lưu ý về src

- `src.data.load_dataset` chưa nạp được `mushroom` và `soybean` (đọc `?` thành NaN rồi `_encode_features` từ chối NaN). Notebook 1 dùng hàm `load_paper_dataset` để giữ `?` như một hạng mục riêng.
- `gbct(..., n_clusters=K)` báo lỗi khi số hạt cầu hợp lệ < K, trừ khi truyền `ensure_cluster_capacity=True` (Notebook 1 và NB02-C đã bật).
