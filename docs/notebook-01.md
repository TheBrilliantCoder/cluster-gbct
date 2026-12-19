# Notebook 1 – Main Experiments

Báo cáo phần việc Notebook 1 (`notebooks/01_main_experiments.ipynb`) trên
nhánh `notebook-01`: tái hiện kết quả chính của GBCT so với các Bảng IV, VI,
VII và VIII của paper.

## 1. Nội dung notebook

| Mục | Nội dung |
| --- | --- |
| 1–2 | Thiết lập môi trường (tự clone repo khi chạy trên Colab) và cấu hình: `RANDOM_STATE = 42`, `GBCT_SEEDS = [0, 1, 2, 3, 42]`, `USE_WANDB`, `DATA_REF`. |
| 3 | Số liệu tham chiếu ACC/NMI/TIME từ paper cho 9 phương pháp (KM, DBSCAN, DP, SC, AC, HCDC, GBDP, GBSC, GBCT). |
| 4–5 | Tải, kiểm tra 28 tập dữ liệu và chính sách tiền xử lý. |
| 6–7 | Cài đặt baseline (KM, DBSCAN, DP, SC, AC) và hàm chạy thí nghiệm, hàm lập bảng ours / paper / độ lệch tương đối. |
| 8–11 | Bốn thí nghiệm: synthetic A–O (Bảng IV), real cell/soybean/mushroom (Bảng VI), overlap1–4 (Bảng VII), noise1–6 (Bảng VIII). |
| 12–14 | Tổng hợp trên 28 tập, chẩn đoán bổ sung (loại điểm nhiễu khi chấm, linkage của AC) và phân tích sai lệch. |
| 15 | Log lên Weights & Biases (tắt mặc định). |

GBCT chạy với 5 seed và báo cáo mean ± std. Các baseline và hình vẽ dùng
seed 42. HCDC, GBDP và GBSC chỉ có số liệu từ paper.

## 2. Các việc đã làm trên nhánh `notebook-01`

1. **Merge `137-2`**: nhận bản sửa thuật toán GBCT trong `src/model.py`, gồm:
   - `split_granular_balls` tách lặp đến khi hội tụ;
   - `detect_noise_balls` dùng log-density, và ball một điểm được coi là nhiễu;
   - `estimate_optimal_clusters` dùng khoảng cách nhỏ nhất giữa các cụm;
   - ball nhiễu được gán lại vào cụm cả ở chế độ adaptive.

   Merge này cũng thêm dữ liệu vào `data/`. `tests/test_gbct.py` pass 3/3.
2. **Merge `407`**: nhận `notebooks/02_ablation_study.py` (marimo) và
   `artifacts/ablation/`. Notebook 2 không chạy lại trong phần việc này.
3. **Dọn repo**: bỏ track `__pycache__/` và `*.zip` (commit `4b0d7c6`).
4. **Chạy lại Notebook 1 với model mới**: 47 cell chạy hết, không lỗi.
   Output được lưu ngay trong file `.ipynb`.
5. **Dữ liệu soybean**: thêm `data/real/soybean_train.csv`,
   `data/real/soybean_test.csv` và `data/.gitkeep` vào repo. Khi clone về,
   notebook dùng thẳng các file này, không phải tải từ nhánh `137-2`.
6. **Artifacts không đưa vào Git**: `artifacts/01_main_experiments/` (51 CSV,
   16 PNG) là kết quả chạy notebook sinh ra, notebook không đọc lại. Chạy
   notebook là có lại toàn bộ các file này.

## 3. Kết quả sau khi chạy lại

Bảng dưới là GBCT, trung bình 5 seed. Cột "Model cũ" là kết quả trước khi
merge `137-2`.

| Nhóm | ACC cũ | ACC mới | NMI cũ | NMI mới | ACC paper | Độ lệch ACC (mới) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả (28) | 0,7852 | 0,7886 | 0,7538 | 0,7577 | 0,9585 | 18,97% |
| Synthetic | 0,8618 | 0,8618 | 0,8561 | 0,8561 | 0,9790 | 14,87% |
| Real | 0,6481 | 0,6680 | 0,5699 | 0,5797 | 0,7770 | 12,16% |
| Overlapping | 0,8885 | 0,8885 | 0,8244 | 0,8244 | 0,9763 | 8,98% |
| Noise | 0,5935 | 0,5993 | 0,5431 | 0,5564 | 0,9863 | 39,28% |

Chỉ hai tập thay đổi:

- **soybean**: ACC tăng từ 0,592 lên 0,652, NMI từ 0,732 lên 0,761.
  Nguyên nhân chính là dữ liệu đầu vào đổi (từ 683 xuống 376 mẫu, đọc từ
  `data/real/soybean_*.csv`), nên các baseline trên soybean cũng đổi theo.
- **noise5**: ACC tăng từ 0,520 lên 0,555, NMI từ 0,472 lên 0,552. Seed 42
  giữ nguyên, các seed còn lại tốt hơn.

26 tập còn lại có kết quả giống hệt trước. Bản sửa thuật toán hầu như không
làm đổi kết quả của Notebook 1. Chưa kiểm tra vì sao.

Trung bình trên 28 tập của từng phương pháp:

| Phương pháp | ACC | NMI | ACC paper | NMI paper |
| --- | ---: | ---: | ---: | ---: |
| KM | 0,6982 | 0,5980 | 0,6925 | 0,5731 |
| DBSCAN | 0,9164 | 0,8876 | 0,9138 | 0,8186 |
| DP | 0,7229 | 0,6477 | 0,7525 | 0,6546 |
| SC | 0,8031 | 0,7349 | 0,7260 | 0,6892 |
| AC | 0,7307 | 0,6697 | 0,7150 | 0,5508 |
| GBCT | 0,7886 | 0,7577 | 0,9585 | 0,9312 |

Các baseline bám sát số liệu paper. GBCT vẫn thấp hơn paper khoảng 17 điểm
ACC, lệch nhiều nhất ở nhóm noise. Phân tích chi tiết nằm ở mục 14 của
notebook.

## 4. Chạy notebook

**Local**, từ thư mục gốc repo:

```bash
uv sync
uv pip install nbconvert
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/01_main_experiments.ipynb
```

**Google Colab**: mở notebook từ GitHub rồi chọn Run all. Cell đầu tự
`git clone` repo và cài `wandb`. Lệnh clone không chỉ định nhánh nên Colab
lấy nhánh mặc định `main`. Vì vậy cần merge `notebook-01` vào `main` trước
khi demo, hoặc sửa lệnh clone thành `git clone -b notebook-01 ...`.

## 5. Việc còn lại

- Merge `notebook-01` vào `main` để demo trên Colab dùng đúng model mới.
- Đổi `DATA_REF = "137-2"` thành `"main"` sau khi merge (xem ghi chú trong
  cell cấu hình).
- Bật `USE_WANDB = True` và chạy lại nếu cần log kết quả lên W&B theo
  checklist.
