# Lưu ý

File này tập hợp toàn bộ lưu ý và vấn đề đã biết của dự án; các lưu ý mới hãy thêm vào đây thay vì README.

## Notebook 3

Notebook 3 dùng 5.000 mẫu từ tập test MNIST trên Hugging Face (`ylecun/mnist`, đọc qua `hf://`), nên đã đáp ứng yêu cầu dữ liệu ngoài paper từ Kaggle/HF. Notebook đã có cell thiết lập dùng chung như notebook 1–2 (chạy được trên Colab, log W&B lên CoreWeave với group `new-dataset`). Còn các việc sau:

- (a) Kết quả ghi vào `artifacts/gbct-new/`, thư mục này bị `.gitignore` bỏ qua nên kết quả không được commit.
- (b) Chỉ chạy một seed (42).
- (c) Output trong NB03 lấy từ lần chạy đã log lên W&B project `cluster-gbct` (các run `mnist-*`). Các run `new-digits-*` trong project cũ `cluster-gbct-new-dataset` đến từ phiên bản NB03 trước đây dùng sklearn Digits, nay đã lỗi thời.

## src

- `src.data.load_dataset` chưa nạp được `mushroom` và `soybean` (đọc `?` thành NaN rồi `_encode_features` từ chối NaN). Notebook 1 dùng hàm `load_paper_dataset` để giữ `?` như một hạng mục riêng.
- `gbct(..., n_clusters=K)` báo lỗi khi số hạt cầu hợp lệ < K, trừ khi truyền `ensure_cluster_capacity=True` (Notebook 1 và NB02-C đã bật).

## W&B

Project đúng là `nguyenthanhtruc-hcmus/cluster-gbct` (https://forge.coreweave.com/wandb/nguyenthanhtruc-hcmus/cluster-gbct), với các group `main-experiments`, `ablation`, `new-dataset`.

Project `cluster-gbct-new-dataset` là project còn sót lại: NB03 cũ đọc `WANDB_PROJECT` từ môi trường với giá trị mặc định rỗng nên đã chạy với tên project khác. Commit 1c5ddb7 đã chuyển NB03 sang cell thiết lập dùng chung với mặc định `cluster-gbct`. Không dùng project cũ này.

**API key (19/12/2026):** entity `nguyenthanhtruc-hcmus` chỉ nhận *organization API key*. Key cá nhân vẫn đăng nhập được nhưng `wandb.init` bị từ chối (`403: must use an organization API key to access this resource`), nên không có run nào được tạo. NB02 bắt lỗi này và chạy tiếp mà không báo, NB01/NB03 dừng lại. Cần tạo organization API key (owner của organization tạo trên forge.coreweave.com) rồi đặt vào `.env` hoặc Colab Secrets.

## Chạy notebook bằng dòng lệnh

`nbconvert` nằm trong group `dev`: chạy `uv sync --group dev` trước, rồi `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<tên>.ipynb`.
