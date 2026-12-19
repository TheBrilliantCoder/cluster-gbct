# Notebook 1 – Main Experiments

Báo cáo phần việc Notebook 1 (`notebooks/01_main_experiments.ipynb`) trên
nhánh `notebook-01`: tái hiện kết quả chính của GBCT so với các Bảng IV, VI,
VII và VIII của paper.

## 1. Nội dung notebook

| Mục | Nội dung |
| --- | --- |
| 1–2 | Cell thiết lập dùng chung cho các notebook (Colab: clone repo nhánh `main`, `pip install wandb`, đọc `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT` từ Colab Secrets; local: đọc từ `.env`, xem `.env.example`) và cấu hình `RANDOM_STATE = 42`, `GBCT_SEEDS = [0, 1, 2, 3, 42]`. W&B tự bật khi có `WANDB_API_KEY`, không còn cờ `USE_WANDB` hay `DATA_REF`. |
| 3 | Số liệu tham chiếu ACC/NMI/TIME từ paper cho 9 phương pháp (KM, DBSCAN, DP, SC, AC, HCDC, GBDP, GBSC, GBCT). |
| 4–5 | Tải, kiểm tra 28 tập dữ liệu và chính sách tiền xử lý (xem mục 3). |
| 6–7 | Cài đặt baseline (KM, DBSCAN, DP, SC, AC) và hàm chạy thí nghiệm, hàm lập bảng ours / paper / độ lệch tương đối. |
| 8–11 | Bốn thí nghiệm: synthetic A–O (Bảng IV), real cell/soybean/mushroom (Bảng VI), overlap1–4 (Bảng VII), noise1–6 (Bảng VIII). |
| 12–14 | Tổng hợp trên 28 tập, chẩn đoán bổ sung (loại điểm nhiễu khi chấm, linkage của AC) và phân tích sai lệch. |
| 15 | Log lên Weights & Biases (chỉ chạy khi có `WANDB_API_KEY`). |

GBCT chạy với 5 seed và báo cáo mean ± std. Các baseline và hình vẽ dùng
seed 42. HCDC, GBDP và GBSC chỉ có số liệu từ paper.

GBCT được gọi với `gbct(X, n_clusters=K, random_state=seed, ensure_cluster_capacity=True, restore_noise_balls=True)`. Hai cờ này chỉ có tác dụng khi số hạt cầu hợp lệ ít hơn K (thực tế chỉ soybean, K = 19); 27 tập còn lại không bị ảnh hưởng. Nếu thiếu `ensure_cluster_capacity=True`, `gbct` báo lỗi khi số hạt hợp lệ < K.

## 2. Các việc đã làm trên nhánh `notebook-01`

1. **Merge `137-final`**: nhận phiên bản `src/` mới nhất (thuật toán GBCT trong
   `src/model.py`, dữ liệu trong `data/`).
2. **Notebook 2**: `notebooks/02_ablation_study.ipynb` (chuyển từ marimo `.py`)
   dùng cùng cell thiết lập chung với Notebook 1; kết quả ở `artifacts/ablation/`.
3. **Chạy lại Notebook 1 với `src` hiện tại**: output lưu ngay trong file
   `.ipynb`; kết quả sinh ra ở `artifacts/01_main_experiments/` (54 CSV,
   13 PNG) và được commit cùng notebook.
4. **Soybean**: dùng `soybean-large.data` + `soybean-large.test` (không header,
   nhãn ở cột 0), ghép thành **683 mẫu, 19 lớp** (bài báo: 682 mẫu, K = 3).
5. **Xử lý `?`**: với soybean và mushroom, `?` được giữ như một hạng mục riêng
   khi one-hot (không bỏ mẫu nào). Đây là cách làm tạm trong notebook (hàm
   `load_paper_dataset`) vì `src.data.load_dataset` đổi `?` thành NaN rồi
   `_encode_features` từ chối NaN. **Lỗi này thuộc `src`, cần người phụ trách
   `src` sửa**; khi sửa xong có thể bỏ `load_paper_dataset`.
6. **Thiết lập Colab/W&B**: xem mục 4.

## 3. Kết quả

Bảng dưới là GBCT, trung bình 5 seed (nguồn:
`artifacts/01_main_experiments/summary_gbct_ours_vs_paper.csv`).

| Nhóm | ACC | NMI | ACC paper | NMI paper | Độ lệch ACC | Độ lệch NMI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả (28) | 0,786 | 0,757 | 0,959 | 0,931 | 19,2% | 21,4% |
| Synthetic | 0,862 | 0,856 | 0,979 | 0,989 | 14,9% | 14,3% |
| Real | 0,648 | 0,570 | 0,777 | 0,534 | 14,3% | 25,3% |
| Overlapping | 0,889 | 0,824 | 0,976 | 0,942 | 9,0% | 12,5% |
| Noise | 0,599 | 0,556 | 0,986 | 0,979 | 39,3% | 43,0% |

Với seed 42 riêng lẻ, trung bình 28 tập là ACC 0,767 và NMI 0,738.

Trung bình trên 28 tập của từng phương pháp (`summary_method_averages.csv`):

| Phương pháp | ACC | NMI | ACC paper | NMI paper |
| --- | ---: | ---: | ---: | ---: |
| KM | 0,696 | 0,597 | 0,693 | 0,573 |
| DBSCAN | 0,913 | 0,887 | 0,914 | 0,819 |
| DP | 0,720 | 0,645 | 0,752 | 0,655 |
| SC | 0,805 | 0,737 | 0,726 | 0,689 |
| AC | 0,730 | 0,669 | 0,715 | 0,551 |
| GBCT | 0,786 | 0,757 | 0,959 | 0,931 |

Các baseline bám sát số liệu paper. GBCT thấp hơn paper khoảng 17 điểm ACC,
lệch nhiều nhất ở nhóm noise (ACC lệch 39,3%). Thời gian GBCT trung bình trên
synthetic là 0,367 s (paper: 3,99 s). Phân tích chi tiết nằm ở mục 14 của
notebook.

Dữ liệu thực tế khác bài báo ở 10/28 tập (`data_overview.csv`): K, overlap2,
noise3, noise4, noise5, noise6 và soybean khác kích thước hoặc số lớp (soybean
683 mẫu/19 lớp, noise5 1094 mẫu/4 lớp), O, cell và mushroom lệch 1 mẫu. Một
phần độ lệch của GBCT đến từ đây.

## 4. Chạy notebook

Cell thiết lập đầu notebook dùng chung cho các notebook của dự án.

**Google Colab**: mở notebook từ GitHub (link dạng
`https://colab.research.google.com/github/TheBrilliantCoder/cluster-gbct/blob/main/notebooks/01_main_experiments.ipynb`),
thêm Colab Secrets `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT` (bật
"Notebook access"), rồi chọn Runtime ▸ Run all. Cell đầu clone nhánh `main`
(`REPO_BRANCH = "main"`) và cài `wandb`, nên link Colab chỉ chạy được sau khi
notebook đã merge vào `main`. Không có Secret thì notebook vẫn chạy, chỉ bỏ qua W&B.

**Local**, từ thư mục gốc repo: sao chép `.env.example` thành `.env` và điền
`WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT` (không commit file `.env`),
rồi:

```bash
uv sync
uv pip install nbconvert
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/01_main_experiments.ipynb
```

## 5. Việc còn lại

- Merge `notebook-01` vào `main` để link Open-in-Colab hoạt động.
- Người phụ trách `src` sửa `load_dataset` để đọc được mushroom/soybean
  (hiện notebook dùng `load_paper_dataset` làm cách tạm).
- Điền link project W&B vào README sau khi tạo project chung.
