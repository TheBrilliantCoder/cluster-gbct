# Comprehension of GBCT

Báo cáo, mã nguồn tự cài đặt từ đầu và thực nghiệm tái hiện thuật toán **GBCT** (*Granular-Ball Clustering*, Xia et al., arXiv:2410.13917v1) cho đồ án **Phân cụm và ứng dụng**.

## Thành viên & Phân công công việc

| Họ và tên | MSSV | Nhiệm vụ | Trạng thái | Deadline |
| --- | --- | --- | --- | --- |
| Võ Duy Lộc | 24127441 | Giai đoạn 2: 1, 2 (Bối cảnh, động lực & Phương pháp đề xuất) | DONE | 10/12/2026 |
| Mã Đức Khải | 24127407 | Giai đoạn 2: 3 (Phân tích phê bình bài báo) | DONE | 10/12/2026 |
| Nguyễn Thanh Trúc | 24127137 | Giai đoạn 3: 1 (Xây dựng thư viện lõi `src/`) | DONE | 10/12/2026 |
| Võ Duy Lộc | 24127441 | Giai đoạn 3: 2 — Notebook 1 (`01_main_experiments.ipynb`) | DONE | 13/12/2026 |
| Mã Đức Khải | 24127407 | Giai đoạn 3: 2 — Notebook 2 (`02_ablation_study.ipynb`) | DONE | 13/12/2026 |
| Nguyễn Thanh Trúc | 24127137 | Giai đoạn 3: 2 — Notebook 3 (`03_new_dataset.ipynb`) | DONE | 13/12/2026 |

## Cấu trúc thư mục

```text
cluster-gbct/
├── README.md                       # Chỉ mục: thành viên, phân công, dữ liệu, hướng dẫn chạy, ánh xạ Colab - W&B
├── Report.pdf                      # Báo cáo IEEE conference format (12 trang)
├── requirements.txt                # Danh sách thư viện Python phụ thuộc
├── pyproject.toml                  # Cấu hình dự án và nhóm phụ thuộc dev (uv)
├── uv.lock                         # Lockfile tái lập môi trường với uv
├── .env.example                    # Mẫu biến môi trường cho W&B (chạy local)
├── paper/
│   └── paper.pdf                   # Bài báo GBCT gốc (Xia et al., 2024)
├── notebooks/
│   ├── 01_main_experiments.ipynb   # Tái hiện kết quả chính (synthetic, real, overlapping, noise)
│   ├── 02_ablation_study.ipynb     # Ablation study (ngưỡng nhất quán tâm, lọc nhiễu, chia thô, seed)
│   └── 03_new_dataset.ipynb        # Đánh giá trên tập dữ liệu mới MNIST (Hugging Face)
├── src/
│   ├── __init__.py
│   ├── model.py                    # Cài đặt GBCT từ đầu (chia thô/tinh, nhất quán tâm, hợp nhất, Adaptive GBCT)
│   ├── baselines.py                # Wrapper cho các thuật toán đối chứng (KM, DBSCAN, DP, SC, AC, ...)
│   ├── data.py                     # Đọc và tiền xử lý dữ liệu từ data/
│   ├── metrics.py                  # Độ đo phân cụm (ACC với Hungarian matching, NMI, ARI, Silhouette, DB, CH)
│   └── utils.py                    # Cố định seed, trực quan hóa hạt cầu và kiểm tra phân hoạch
├── data/                           # 28 tập dữ liệu benchmark từ bài báo gốc
│   ├── synthetic/                  # A_y.csv .. O_y.csv
│   ├── real/                       # cell.csv, mushroom.csv, soybean.csv, soybean-large.{data,test}, soybean_{train,test}.csv
│   ├── overlapping/                # overlap1.csv .. overlap4.csv
│   └── noise/                      # noise1.csv .. noise6.csv
└── tests/
    ├── test_gbct.py                # Kiểm thử toàn vẹn phân hoạch, tái lập và xuất figure trên A, noise1, overlap3
    └── test_metrics.py             # Kiểm thử tính ACC/NMI khi loại nhãn nhiễu -1
```

## Dữ liệu sử dụng

### 1. Bộ benchmark trong bài báo (`data/`)

Gồm 28 tập dữ liệu: `A`–`O` (`synthetic/`), `cell`, `soybean`, `mushroom` (`real/`), `overlap1`–`overlap4` (`overlapping/`), và `noise1`–`noise6` (`noise/`).

```python
from src.data import load_dataset, normalize_data

X, y = load_dataset("data/synthetic/A_y.csv")
X = normalize_data(X, method="none")
```

Có thể truyền trực tiếp ID benchmark như `load_dataset("A")` hoặc đường dẫn tương đối trong `data/` như `load_dataset("synthetic/A_y.csv")`.

> **Lưu ý:** Trong `src.data.load_dataset`, ký tự `?` của `mushroom` và `soybean` được đọc thành `NaN` và bị `_encode_features` từ chối. Notebook `01_main_experiments.ipynb` sử dụng hàm `load_paper_dataset` để giữ `?` như một hạng mục riêng khi mã hóa one-hot. Khi gọi `gbct(..., n_clusters=K)`, có thể truyền `ensure_cluster_capacity=True` nếu số hạt cầu hợp lệ nhỏ hơn `K`.

### 2. Tập dữ liệu mới ngoài bài báo (Hugging Face)

- **Tên:** MNIST (`ylecun/mnist`, split `test`)
- **Nguồn:** `hf://datasets/ylecun/mnist/mnist/test-00000-of-00001.parquet` (<https://huggingface.co/datasets/ylecun/mnist>)
- **Quy mô sử dụng trong Notebook 3:** Lấy ngẫu nhiên 5.000 mẫu với `random_state=42` (tự động tải khi chạy notebook).

## Ánh xạ Notebook – Colab – W&B

**Project W&B công khai:** [nguyenthanhtruc-hcmus/cluster-gbct](https://forge.coreweave.com/wandb/nguyenthanhtruc-hcmus/cluster-gbct)

| Notebook | Mở trên Colab | W&B Group |
| --- | --- | --- |
| `01_main_experiments.ipynb` | [Open in Colab](https://colab.research.google.com/github/TheBrilliantCoder/cluster-gbct/blob/main/notebooks/01_main_experiments.ipynb) | `main-experiments` |
| `02_ablation_study.ipynb` | [Open in Colab](https://colab.research.google.com/github/TheBrilliantCoder/cluster-gbct/blob/main/notebooks/02_ablation_study.ipynb) | `ablation` |
| `03_new_dataset.ipynb` | [Open in Colab](https://colab.research.google.com/github/TheBrilliantCoder/cluster-gbct/blob/main/notebooks/03_new_dataset.ipynb) | *(không có group)* – run `gbct-new-dataset` |

*Các liên kết Colab hoạt động với phiên bản đã merge trên nhánh `main`.*

## Hướng dẫn cài đặt & chạy thực nghiệm

### Chạy trên Google Colab

1. Mở notebook từ bảng **Ánh xạ Notebook – Colab – W&B** phía trên.
2. Mở tab **Secrets** (biểu tượng chìa khóa) và thêm các secret (bật *Notebook access* cho từng biến):
   - `WANDB_API_KEY`: bắt buộc để log W&B (*organization API key* do owner của organization tạo trên `forge.coreweave.com`; key cá nhân sẽ bị từ chối với lỗi `403`).
   - `WANDB_ENTITY`: `nguyenthanhtruc-hcmus` *(tùy chọn, đã có mặc định)*
   - `WANDB_PROJECT`: `cluster-gbct` *(tùy chọn, đã có mặc định)*
   - `WANDB_BASE_URL`: `https://api.forge.coreweave.com` *(tùy chọn, đã có mặc định)*
3. Chọn **Runtime ▸ Run all**. Nếu không thiết lập `WANDB_API_KEY`, notebook vẫn chạy bình thường và bỏ qua bước log lên W&B.

### Chạy cục bộ (Local)

1. Cài đặt môi trường (khuyến nghị `uv`):
   ```bash
   uv sync --group dev
   ```
   *(Hoặc dùng `pip install -r requirements.txt` với Python >= 3.9.)*
2. Cấu hình biến môi trường W&B (nếu cần): sao chép `.env.example` thành `.env` và điền các giá trị tương ứng (**không bao giờ commit `.env` hoặc dán API key vào notebook**).
3. Chạy thực nghiệm từ dòng lệnh:
   ```bash
   uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<ten_notebook>.ipynb
   ```
   *(Các file CSV/PNG sinh ra nằm trong `artifacts/` và đã được bỏ qua bởi `.gitignore`.)*

### Chạy kiểm thử (`pytest`)

```bash
uv run pytest -q -s tests/
```
*(Hoặc `python -B -m pytest -p no:cacheprovider -q tests/` nếu dùng môi trường Python cài bằng `pip`.)*
