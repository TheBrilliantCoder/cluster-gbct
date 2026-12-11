# Bàn giao thư viện GBCT

Thư viện trong [`src/`](../src/) cung cấp các hàm để đọc dữ liệu, chạy GBCT,
đánh giá phân cụm và vẽ kết quả cho notebook thực nghiệm.

| Module | Cách dùng |
| --- | --- |
| [`data.py`](../src/data.py) | `load_dataset(path)` đọc CSV trong `data/` và trả về ma trận đặc trưng `X` cùng nhãn gốc `y`. Với các bộ benchmark, loader tự nhận diện header và cột nhãn. Dùng `normalize_data(X, method=...)` khi thực nghiệm cần chuẩn hóa. |
| [`model.py`](../src/model.py) | `gbct(X, n_clusters=K, random_state=42)` tạo granular-ball, hợp nhất thành cụm và gán nhãn cho từng mẫu. Dùng `n_clusters=None` cho Adaptive GBCT. |
| [`metrics.py`](../src/metrics.py) | `evaluate_clustering(X, labels, y)` tính ACC, NMI và ARI theo nhãn gốc. Đặt `include_internal=True` để tính thêm Silhouette, Davies–Bouldin và Calinski–Harabasz. |
| [`utils.py`](../src/utils.py) | `plot_gbct_pipeline(X, result)` trả về figure bốn ô. `validate_granular_balls()` và `validate_clusters()` kiểm tra phân hoạch của mẫu và granular-ball. |

Kết quả `gbct()` chứa `labels`, `balls`, `clusters`, `noise_ball_ids`,
`merge_history` và `runtime` tính bằng giây. Các notebook có thể dùng
`result["labels"]` để tính điểm hoặc vẽ nhãn dự đoán.

## Chạy thử trên ba bộ dữ liệu

Chạy từ thư mục gốc của repo với Python 3.14 trở lên. Nếu chưa có môi trường
`.venv`, tạo môi trường và cài dependency theo lockfile.

```bash
uv sync --locked --no-install-project
```

Ba CSV cần có trong `data/`, thư mục được Git bỏ qua. Với checkout mới, chép
các file benchmark vào đúng đường dẫn trước khi chạy test.

| Nhóm | CSV | Số mẫu | K | Figure sau khi chạy |
| --- | --- | ---: | ---: | --- |
| Synthetic | `data/synthetic/A_y.csv` | 1.735 | 6 | [A.png](../artifacts/gbct-benchmark/A.png) |
| Noise | `data/noise/noise1.csv` | 2.082 | 6 | [noise1.png](../artifacts/gbct-benchmark/noise1.png) |
| Overlap | `data/overlapping/overlap3.csv` | 1.500 | 3 | [overlap3.png](../artifacts/gbct-benchmark/overlap3.png) |

```bash
.venv/bin/python -B -m pytest -q -s tests/test_gbct.py
```

[`test_gbct.py`](../tests/test_gbct.py) dùng tọa độ gốc và seed 42. Test
kiểm tra kích thước dữ liệu, tính toàn vẹn của phân hoạch, số cụm đầu ra,
khả năng tái lập nhãn và việc xuất PNG. Terminal in ACC, NMI, ARI, thời gian
chạy, số ball và đường dẫn figure. Khi thành công, pytest báo `3 passed`.

Mỗi PNG trong `artifacts/gbct-benchmark/` có bốn ô gồm dữ liệu đầu vào,
granular-ball, ball nhiễu và kết quả phân cụm. Viền đỏ nét đứt đánh dấu
ball được bộ lọc nhận diện là nhiễu.

## Kết quả chạy kiểm tra

| Dataset | ACC | NMI | ARI | ACC / NMI trong paper |
| --- | ---: | ---: | ---: | ---: |
| A | 1,0000 | 1,0000 | 1,0000 | 1,000 / 1,000 |
| noise1 | 0,6004 | 0,4943 | 0,3035 | 1,000 / 1,000 |
| overlap3 | 0,8267 | 0,6893 | 0,6183 | 0,986 / 0,927 |

ACC và NMI tham chiếu lấy từ Bảng IV, VII và VIII của [paper GBCT](../paper/GBCT.pdf).
Trong lần chạy này, `A` khớp điểm tham chiếu. `noise1` và `overlap3` thấp hơn
paper. Với `noise1`, phép đánh giá dùng toàn bộ 2.082 nhãn gốc, gồm 347 điểm
mang nhãn nhiễu `-1`, còn mô hình được đặt `K=6`.

## Ví dụ gọi từ notebook

```python
from src.data import load_dataset
from src.metrics import evaluate_clustering
from src.model import gbct
from src.utils import plot_gbct_pipeline

X, y = load_dataset("data/synthetic/A_y.csv")
result = gbct(X, n_clusters=6, random_state=42)
scores = evaluate_clustering(X, result["labels"], y, include_internal=False)
figure = plot_gbct_pipeline(X, result)
```
