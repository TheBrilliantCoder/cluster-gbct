# **1. Xác định công việc – MSSV 24127137**

**Nhiệm vụ: Giai đoạn 3 – Mục 1: Xây dựng thư viện lõi (**`src/`**).**

Bạn chịu trách nhiệm xây dựng toàn bộ thư viện phục vụ việc cài đặt, tái hiện và đánh giá thuật toán GBCT. Các thành viên thực hiện notebook thực nghiệm sẽ sử dụng trực tiếp các hàm do bạn cung cấp.&#x20;

checklist.md



| File         | Công việc                                                  | Deliverable                    |
| ------------ | ---------------------------------------------------------- | ------------------------------ |
| `model.py`   | Cài đặt Algorithm 1, Algorithm 2 và tùy chọn Adaptive GBCT | Thuật toán phân cụm hoàn chỉnh |
| `metrics.py` | Cài đặt ACC, NMI, ARI và các độ đo không nhãn              | Bộ hàm đánh giá                |
| `data.py`    | Tải và tiền xử lý dữ liệu                                 | Dữ liệu đầu vào thống nhất     |
| `utils.py`   | Cố định seed, trực quan hóa, kiểm tra thuật toán           | Bộ hàm tiện ích                |

Ngoài ra, cần bảo đảm:

- Tự triển khai GBCT dựa trên paper, không sao chép mã nguồn tác giả.
- Cho phép thay đổi các tham số để hỗ trợ Ablation Study.
- Thống nhất kiểu dữ liệu đầu vào và đầu ra giữa các module.
- Bảo đảm khả năng tái lập bằng `random_state`.
- Kiểm thử các hàm trước khi bàn giao cho thành viên làm thực nghiệm.

**Không thuộc phạm vi nhiệm vụ chính:** chạy toàn bộ thực nghiệm, viết notebook marimo, log W&B, publish Molab và phân tích kết quả thực nghiệm. Những công việc này thuộc mục 2 và 3 của Giai đoạn 3.

# **2. Thống nhất interface giữa các thành viên**

Tôi đề xuất sử dụng các quy ước sau để tránh xung đột khi tích hợp code.

| Biến           | Kiểu dữ liệu            | Ý nghĩa                        |
| -------------- | ----------------------- | ------------------------------ |
| `X`            | `np.ndarray` – `(n, d)` | Ma trận dữ liệu                |
| `y_true`       | `np.ndarray` – `(n,)`   | Nhãn thật                      |
| `y_pred`       | `np.ndarray` – `(n,)`   | Nhãn dự đoán                   |
| `n_clusters`   | `int` hoặc `None`       | Số cụm cuối cùng               |
| `ball`         | `dict`                  | Thông tin một granular-ball    |
| `balls`        | `list[dict]`            | Danh sách granular-ball        |
| `clusters`     | `list[list[int]]`       | Danh sách cụm chứa ID các ball |
| `random_state` | `int`                   | Seed, mặc định 42              |
| `result`       | `dict`                  | Kết quả chạy thuật toán        |

Cấu trúc thư mục:

```
src/
├── __init__.py
├── model.py
├── metrics.py
├── data.py
└── utils.py
```

Các prototype bên dưới sử dụng function thay vì class để phù hợp với format bạn yêu cầu.

# **3. Prototype&#x20;**`src/model.py`

Đây là module quan trọng nhất, triển khai Section III và Section IV.E của paper GBCT.

Pipeline các hàm chính trong model.py.

## **3.1. Granular-ball representation**

Các hàm cơ sở triển khai Definition 2 và Definition 3, tương ứng với công thức 2–8 trong paper.

```
def compute_center(X):    """    Tính tọa độ tâm của granular-ball (Equation 4).    Parameters:        X: ndarray (n_samples, n_features).           Các điểm thuộc granular-ball.    Returns:        center: ndarray (n_features,).    """    passdef compute_radius(X, center):    """    Tính bán kính lớn nhất của granular-ball (Equation 3).    Parameters:        X: Các điểm thuộc granular-ball.        center: Tọa độ tâm.    Returns:        radius: float.    """    passdef compute_average_radius(X, center):    """    Tính bán kính trung bình (Equation 6).    Parameters:        X: Các điểm thuộc granular-ball.        center: Tọa độ tâm.    Returns:        average_radius: float.    """    passdef compute_density(n_samples, radius, n_features):    """    Tính mật độ granular-ball theo Equation 2 và 7:        density = n_samples / radius ** n_features.    Parameters:        n_samples: Số điểm trong ball.        radius: Bán kính ball.        n_features: Số chiều dữ liệu.    Returns:        density: float.    Cần xử lý trường hợp radius bằng 0.    """    passdef compute_average_density(X, center, average_radius):    """
```

Thống nhất cấu trúc dữ liệu một granular-ball:

```
ball = {    "indices": np.ndarray,    "center": np.ndarray,    "radius": float,    "average_radius": float,    "density": float,    "average_density": float,    "consistency": float,    "n_samples": int,}
```

Sử dụng `indices` thay vì lưu thêm một bản sao các điểm dữ liệu để giảm dư thừa bộ nhớ và thuận tiện gán nhãn cuối cùng.

## **3.2. Algorithm 1 – Granular-Ball Splitting**

Paper: Section III.A–B, trang 3–5.

```
def coarse_split(X, n_initial_balls=None, random_state=42):    """    Chia thô dữ liệu bằng K-means.    Parameters:        X: ndarray (n_samples, n_features).        n_initial_balls: Số granular-ball khởi tạo.            None: sử dụng floor(sqrt(n_samples)).            1: bắt đầu từ một granular-ball duy nhất.        random_state: Seed cho K-means.    Returns:        balls: list[dict].    """    passdef binary_split(X, ball, random_state=42):    """    Chia một granular-ball thành hai ball con    bằng K-means với k = 2.    Parameters:        X: Ma trận dữ liệu gốc.        ball: Granular-ball cần chia.        random_state: Seed cho K-means.    Returns:        left_ball: dict.        right_ball: dict.        Nếu không thể chia, trả về (None, None).    """    pass
```

## **3.3. Noise Detection – Lọc granular-ball nhiễu**

Triển khai Algorithm 2, dòng 1 và dòng 9.

```
def detect_noise_balls(balls, noise_threshold=0.2):    """    Phát hiện granular-ball nhiễu dựa trên mật độ.    Một ball được xem là nhiễu nếu:        density < noise_threshold * mean_density.    Parameters:        balls: Danh sách granular-ball.        noise_threshold: Hệ số ngưỡng mật độ.    Returns:        valid_ball_ids: list[int].            ID các ball tham gia hợp nhất.        noise_ball_ids: list[int].            ID các ball tạm loại khỏi hợp nhất.    Không thay đổi thứ tự của danh sách balls gốc.    """    passdef assign_noise_balls(balls, clusters, noise_ball_ids):    """    Gán các granular-ball nhiễu vào cụm gần nhất    sau khi hoàn thành quá trình merging.    Parameters:        balls: Danh sách granular-ball gốc.        clusters: Các cụm đã hình thành.        noise_ball_ids: ID các ball nhiễu.    Returns:        clusters: Danh sách cụm sau khi bổ sung                  granular-ball nhiễu.
```

## **3.4. Boundary Distance và Similarity**

Triển khai Definition 4, Equation 9–12.

```
def compute_boundary_distance(ball_a, ball_b):    """    Tính khoảng cách biên thô giữa hai granular-ball.    Công thức:        distance = ||center_a - center_b||                   - radius_a - radius_b.    Parameters:        ball_a: Granular-ball thứ nhất.        ball_b: Granular-ball thứ hai.    Returns:        distance: float, có thể âm.    """    passdef compute_boundary_distance_matrix(balls):    """    Tính ma trận khoảng cách biên giữa mọi cặp ball.    Parameters:        balls: Danh sách m granular-ball.    Returns:        distance_matrix: ndarray (m, m).    """    passdef adjust_boundary_distances(distance_matrix):    """    Hiệu chỉnh khoảng cách biên theo Equation 10.    Cộng delta dựa trên giá trị âm nhỏ nhất để
```

## **3.5. Algorithm 2 – Merging Process**

Paper: Section III.C, trang 5–7.

```
def initialize_clusters(valid_ball_ids):    """    Khởi tạo mỗi granular-ball thành một cụm riêng.    Parameters:        valid_ball_ids: Danh sách ID các ball không nhiễu.    Returns:        clusters: list[list[int]].    Ví dụ:        [0, 2, 3] -> [[0], [2], [3]].    """    passdef find_nearest_clusters(cluster_similarity_matrix):    """    Tìm cụm có độ tương đồng lớn nhất với mỗi cụm.    Parameters:        cluster_similarity_matrix: ndarray (M, M).    Returns:        merge_pairs: list[tuple[int, int, float]].        Mỗi tuple chứa:            source_cluster_id            target_cluster_id            similarity    Không cho phép một cụm hợp nhất với chính nó.    """    pass
```

## **3.6. Adaptive GBCT – Tự động xác định K**

Đây là phần tùy chọn trong checklist. Tuy nhiên, nên thống nhất prototype ngay từ đầu để không phải sửa interface nếu nhóm quyết định triển khai sau.

```
def compute_merge_history(clusters, ball_similarity_matrix):    """    Theo dõi quá trình hợp nhất qua nhiều vòng    để phục vụ việc xác định số cụm tự động.    Parameters:        clusters: Danh sách cụm ban đầu.        ball_similarity_matrix: Ma trận tương đồng ball.    Returns:        merge_history: list[dict].        Mỗi phần tử chứa:            round            n_clusters            clusters            merge_similarity    """    passdef estimate_optimal_clusters(merge_history):    """    Ước lượng số cụm tối ưu dựa trên sự thay đổi    của độ tương đồng hoặc khoảng cách hợp nhất.    Parameters:        merge_history: Lịch sử các vòng hợp nhất.    Returns:        optimal_k: int.        optimal_round: int.    """    pass
```

Lưu ý: Section IV.E chưa cung cấp pseudocode đầy đủ để xác định điểm dừng tự động. Do đó, `estimate_optimal_clusters()` là interface đề xuất; quy tắc triển khai cụ thể cần được nhóm thống nhất trước khi thực hiện.

## **3.7. Main API – Hàm chạy GBCT hoàn chỉnh**

Đây là interface chính mà các thành viên làm thực nghiệm sẽ sử dụng.

```
def generate_labels(balls, clusters, n_samples):    """    Chuyển kết quả phân cụm ở mức granular-ball    thành nhãn phân cụm của từng điểm dữ liệu.    Parameters:        balls: Danh sách granular-ball.        clusters: Danh sách cụm cuối cùng.        n_samples: Tổng số điểm dữ liệu ban đầu.    Returns:        labels: ndarray (n_samples,).    Nhãn cụm là số nguyên liên tiếp từ 0 đến K - 1.    Mỗi điểm dữ liệu phải được gán đúng một nhãn.    """    passdef validate_model_input(    X,    n_clusters=None,    n_initial_balls=None,    consistency_threshold=0.7,    noise_threshold=0.2,    min_ball_size=2):    """    Kiểm tra tính hợp lệ của dữ liệu và tham số.    Kiểm tra:        - X là ma trận hai chiều, không rỗng.        - Không có NaN hoặc Inf.        - Số cụm và số ball khởi tạo hợp lệ.        - Các ngưỡng nằm trong khoảng cho phép.        - min_ball_size hợp lệ.
```

### **Cấu trúc output thống nhất của GBCT**

```
result = {    "labels": np.ndarray,    "balls": list,    "clusters": list,    "noise_ball_ids": list,    "n_clusters": int,    "n_balls": int,    "merge_history": list,    "splitting_time": float,    "merging_time": float,    "runtime": float,}
```

Việc trả về cả granular-ball, lịch sử hợp nhất và thời gian từng giai đoạn giúp các thành viên khác phân tích sâu hơn thay vì chỉ nhận được nhãn dự đoán.

# **4. Prototype&#x20;**`src/metrics.py`

Theo checklist, module này cần ACC sử dụng Hungarian matching, NMI, ARI và các độ đo không nhãn bổ sung.&#x20;

checklist.md



## **4.1. External Metrics – Độ đo có nhãn thật**

```
def clustering_accuracy(y_true, y_pred):    """    Tính Clustering Accuracy (ACC).    Sử dụng contingency matrix và Hungarian matching    thông qua scipy.optimize.linear_sum_assignment    để tìm ánh xạ nhãn tối ưu.    Parameters:        y_true: Nhãn thật.        y_pred: Nhãn phân cụm dự đoán.    Returns:        accuracy: float trong [0, 1].    Hỗ trợ trường hợp số cụm dự đoán khác số lớp thật.    """    passdef normalized_mutual_information(y_true, y_pred):    """    Tính Normalized Mutual Information (NMI).    Parameters:        y_true: Nhãn thật.        y_pred: Nhãn phân cụm dự đoán.    Returns:        nmi: float trong [0, 1].    Sử dụng average_method='arithmetic'    để thống nhất giữa các thực nghiệm.    """    pass
```

## **4.2. Internal Metrics – Độ đo không nhãn**

```
def silhouette_score(X, y_pred):    """    Tính Silhouette Score.    Parameters:        X: Ma trận dữ liệu.        y_pred: Nhãn phân cụm.    Returns:        score: float trong [-1, 1].               Giá trị càng lớn càng tốt.    Trả về np.nan nếu số cụm không hợp lệ.    """    passdef davies_bouldin_index(X, y_pred):    """    Tính Davies-Bouldin Index.    Parameters:        X: Ma trận dữ liệu.        y_pred: Nhãn phân cụm.    Returns:        score: float.               Giá trị càng nhỏ càng tốt.    Trả về np.nan nếu số cụm không hợp lệ.    """    passdef calinski_harabasz_index(X, y_pred):    """
```

## **4.3. Hàm tổng hợp đánh giá**

```
def evaluate_clustering(    X,    y_pred,    y_true=None,    include_internal=True):    """    Tính tổng hợp các độ đo phân cụm.    Parameters:        X: Ma trận dữ liệu.        y_pred: Nhãn dự đoán.        y_true: Nhãn thật, có thể là None.        include_internal: Có tính các internal                          metrics hay không.    Returns:        scores: dict chứa các độ đo phù hợp:            acc            nmi            ari            silhouette            davies_bouldin            calinski_harabasz    Nếu y_true=None, không tính ACC, NMI, ARI.    """    passdef relative_deviation(actual_value, reference_value):    """    Tính độ lệch tương đối so với kết quả paper.    Công thức:        abs(actual_value - reference_value)
```

Các hàm cuối giúp thành viên làm Notebook 1 thực hiện yêu cầu so sánh và tính độ lệch tương đối với Table IV, VI, VII và VIII.

# **5. Tải và tiền xử lý dữ liệu với `src/data.py`**

- `load_dataset(dataset_id, source="paper")` đọc 28 bộ dữ liệu trong `data/`.
  Các bộ A–O, overlap1–4, noise1–6 và Cell có nhãn ở cột đầu. Với Soybean,
  loader ưu tiên `soybean.csv` và ghép hai CSV train/test trước khi mã hóa
  nếu workspace chưa có file gộp.
- `load_dataset(path, source="local", label_column=...)` đọc CSV khác.
  `source="huggingface"` và `source="kaggle"` phục vụ Notebook 3.
- Loader trả về `X` dạng số và `y` chứa nhãn gốc nếu có. Cột danh mục
  được mã hóa one-hot. Dùng `normalize_data(X, method=...)` để chọn
  `standard`, `minmax` hoặc `none`.
- Test Blobs, Moons và Circles tạo mẫu trực tiếp bằng scikit-learn với seed cố định.

# **6. Tái lập, trực quan hóa và kiểm tra với `src/utils.py`**

- `set_random_seed()` cố định seed của Python và NumPy. Truyền cùng
  `random_state` vào `gbct()` để tái lập bước khởi tạo K-means.
- `plot_dataset()`, `plot_clustering()`, `plot_granular_balls()`,
  `plot_noise_balls()` và `plot_gbct_pipeline()` vẽ dữ liệu và các bước phân cụm.
  Biểu đồ dùng PCA khi đầu vào có hơn hai chiều.
- `plot_merge_history()` vẽ lịch sử hợp nhất của Adaptive GBCT.
- `validate_granular_balls()` kiểm tra phân hoạch điểm và hình học của ball.
  `validate_clusters()` kiểm tra phân hoạch các ball và số cụm nếu có K.
  Kết quả `gbct()` chứa thời gian chạy và thời gian từng giai đoạn.

# **7. Thống nhất cách sử dụng thư viện với các thành viên**

Các thành viên khác không cần gọi trực tiếp những hàm nhỏ trong Algorithm 1 và Algorithm 2. Họ chỉ cần sử dụng các public API sau.

## **7.1. Notebook 1 – Main Experiments**

```
from src.model import gbctfrom src.data import load_dataset, normalize_datafrom src.metrics import evaluate_clusteringfrom src.utils import set_random_seed, plot_gbct_pipelineset_random_seed(42)X, y_true = load_dataset("A", source="paper")X = normalize_data(X, method="none")result = gbct(    X,    n_clusters=6,    random_state=42)scores = evaluate_clustering(    X,    result["labels"],    y_true)fig = plot_gbct_pipeline(X, result)
```

## **7.2. Notebook 2 – Ablation Study**

**Phương án A: Thay đổi Center Consistency.**

```
for threshold in [0.5, 0.6, 0.7, 0.8, 0.9]:    result = gbct(        X,        n_clusters=6,        consistency_threshold=threshold,        random_state=42    )    scores = evaluate_clustering(        X,        result["labels"],        y_true    )
```

**Phương án B: Bật/tắt noise filtering.**

```
for enable_filter in [True, False]:    result = gbct(        X,        n_clusters=6,        enable_noise_filter=enable_filter,        random_state=42    )
```

**Phương án C: Thay đổi số granular-ball khởi tạo.**

```
for n_balls in [1, int(len(X)**0.5), len(X)//10]:    result = gbct(        X,        n_clusters=6,        n_initial_balls=n_balls,        random_state=42    )
```

Cả ba phương án Ablation Study trong checklist đều được hỗ trợ mà không cần thay đổi mã nguồn lõi.

## **7.3. Notebook 3 – New Dataset**

```
X, y_true = load_dataset(    dataset_id,    source="huggingface",    feature_columns=feature_columns,    label_column=label_column)X = normalize_data(X, method="standard")result = gbct(    X,    n_clusters=K,    random_state=42)scores = evaluate_clustering(    X,    result["labels"],    y_true)
```

## **7.4. Adaptive GBCT**

```
result = gbct(    X,    n_clusters=None,    random_state=42)optimal_k = result["n_clusters"]plot_merge_history(result["merge_history"])
```

# **8. Definition of Done – Điều kiện hoàn thành nhiệm vụ**

### **Checklist – 24127137**

0/27 hoàn thành

**model.py**

Cài đặt các công thức 2–8

Cài đặt Algorithm 1 – Splitting

Cài đặt lọc granular-ball nhiễu

Cài đặt các công thức 9–12

Cài đặt Algorithm 2 – Merging

Hoàn thiện gbct() và các tham số ablation

Kiểm tra tính toàn vẹn nhãn đầu ra

**metrics.py**

ACC với Hungarian matching

NMI và ARI

Silhouette, DBI và CHI

Hàm đánh giá tổng hợp

So sánh và tính độ lệch với paper

**data.py**

Tải dataset thực nghiệm từ file local

Hỗ trợ Hugging Face và Kaggle cho Notebook 3

Tiền xử lý và chuẩn hóa

Thống nhất output X, y

**utils.py**

Cố định random seed

Vẽ dữ liệu và granular-ball

Vẽ ball nhiễu và kết quả phân cụm

Kiểm tra tính toàn vẹn

**Integration**

Kiểm thử trên Blobs, Moons và Circles

Kiểm tra khả năng tái lập với cùng seed

Kiểm thử các tham số ablation

Bàn giao public API cho thành viên khác

Viết docstring và cập nhật requirements.txt

# **9. Các interface cần chốt với nhóm trước khi lập trình**

Không nhất thiết phải gửi tất cả các prototype nội bộ cho các thành viên khác. Chỉ cần thống nhất các public API sau:

| Module       | Public API                 | Mức ưu tiên |
| ------------ | -------------------------- | ----------- |
| `model.py`   | `gbct()`                   | P0          |
| `metrics.py` | `evaluate_clustering()`    | P0          |
| `data.py`    | `load_dataset()`           | P0          |
| `data.py`    | `normalize_data()`         | P0          |
| `utils.py`   | `set_random_seed()`        | P0          |
| `utils.py`   | `plot_clustering()`        | P0          |
| `utils.py`   | `plot_granular_balls()`    | P1          |
| `utils.py`   | `plot_gbct_pipeline()`     | P1          |
| `metrics.py` | `compare_with_reference()` | P1          |
| `utils.py`   | `plot_merge_history()`     | P2          |

Trong đó P0 là bắt buộc hoàn thành trước để các thành viên khác có thể bắt đầu thực nghiệm, P1 phục vụ phân tích và báo cáo, P2 phục vụ tính năng mở rộng.

## **Những quyết định kỹ thuật chưa được paper quy định đầy đủ**

| Vấn đề                     | Quy ước đề xuất                                                 |
| -------------------------- | --------------------------------------------------------------- |
| Random seed                | Mặc định 42                                                     |
| Cấu trúc granular-ball     | Dictionary chứa chỉ số điểm và các đặc trưng                    |
| Chuẩn hóa dữ liệu          | Thực hiện bên ngoài `gbct()`                                    |
| Đơn vị thời gian           | Giây                                                            |
| NMI                        | Arithmetic average                                              |
| Ball có bán kính 0         | Xử lý riêng để tránh chia cho 0                                 |
| Merging giảm xuống dưới K  | Kiểm soát số lần hợp nhất có hiệu lực                           |
| Nhãn nhiễu của baseline    | Giữ nguyên -1; thống nhất chính sách đánh giá trước khi so sánh |
| Adaptive GBCT              | Tính năng mở rộng, chưa bắt buộc                                |
| Dữ liệu gốc không tìm được | Báo lỗi, không âm thầm thay bằng dữ liệu tự sinh                |

Các prototype trên là thiết kế interface đề xuất, chưa phải mã nguồn đã triển khai và kiểm thử. Chúng bao phủ toàn bộ Giai đoạn 3 – Mục 1, đồng thời bổ sung những hàm hỗ trợ cần thiết để các thành viên khác có thể thực hiện cả ba notebook mà không phải sửa thư viện lõi.

**Thứ tự thực hiện nên là:** `metrics.py` → `data.py` → Algorithm 1 → Algorithm 2 → `gbct()` → trực quan hóa → kiểm thử tích hợp → Adaptive GBCT nếu còn thời gian.

