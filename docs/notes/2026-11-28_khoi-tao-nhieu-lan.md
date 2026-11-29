# Khởi tạo router nhiều lần (Bước 2) — cách chạy trên Colab

Chạy bằng notebook `notebooks/2026-11-29_group-gate_runner.ipynb`. Notebook chỉ cài môi trường và gọi script;
mọi code nằm trong repo (xem bảng ở Cell 00 của notebook).

Cấu hình mặc định `configs/glue4_mnli25k_gaussian_x1.json`: gaussian ×1, model seed 0, gate seed 0…R−1,
MRPC/CoLA/RTE như run `e142a3d9377f`, MNLI 25.000 mẫu train lấy phân tầng (holdout = validation_matched,
holdout phụ = validation_mismatched). Giao thức của nhóm: chọn epoch và chọn gate seed theo val task loss của fold;
holdout chỉ để báo cáo.

## Ý tưởng

| Tầng | Việc | Chọn bằng |
|---|---|---|
| 0 | R ma trận W × mọi task, không train: mean k, tỉ lệ k = 0, lệch tải, cos giữa các cột | chỉ để loại lần bốc suy biến và đo tương quan |
| 1 | R gate seed × mọi task, fold 1, 1 epoch | val task loss fold 1 → top K mỗi task |
| 2 | top K + gate 0 × 5 fold, 3 epoch, không dừng sớm | val task loss của từng fold |

- **Gate seed 0 luôn là mốc so sánh** ở tầng 2, chạy cùng giao thức (3 epoch) với các ứng viên. Run mới có
  `RUN_ID` khác `e142a3d9377f` (trainer/worker đã đổi), nên không dùng lại log cũ; log cũ giữ làm đối chứng:
  gate 0 của run mới phải gần với 3 epoch đầu của `e142a3d9377f` trên MRPC/CoLA/RTE.
- **3 epoch ở tầng 2:** trong 15 fold của baseline gaussian ×1, best epoch ≤ 3 ở 14 fold. Code DynMoE cũng giới hạn
  MNLI ở 3 epoch.
- **Hạn chế cần ghi trong bài:** top K chọn trên fold 1, mà phần val của fold 1 nằm trong train của fold 2–5.

## Chi phí (L4, ước tính, cần đo lại bằng smoke)

| Đơn vị | MRPC / CoLA / RTE | MNLI 25k |
|---|---|---|
| 1 epoch (train + chấm fold val + holdout) | 1,2–1,8 phút | ~9 phút |
| Tầng 1, mỗi gate seed (1 epoch + dựng model) | ~2 phút | ~10 phút |
| Tầng 2, mỗi gate seed × 5 fold × 3 epoch | ~25 phút | ~2,3 giờ |

L4 khoảng 4,8 CU/giờ (kiểm lại trong Colab → Resources). `R` và `K` đặt riêng cho từng task ở Cell 19.

## Các bước trong notebook

1. Đặt biến môi trường trước Cell 01: `DYNMOE_ROOT`, `DYNMOE_GROUP_REPO` (hoặc `DYNMOE_GROUP_REPO_URL`),
   `DYNMOE_GROUP_COMMIT` (nên đặt), `DYNMOE_CONFIG` (mặc định `glue4_mnli25k_gaussian_x1`).
2. Chạy Cell 01–11, phải thấy các dấu `..._OK`. Cell 09 tải MNLI đủ 392.702 mẫu một lần rồi lưu bản 25.000 mẫu.
3. Cell 12 (smoke 8 bước, task đầu tiên). Cell 12b tùy chọn.
4. Cell 17 (hàm chạy), Cell 18 (Bước 1: kiểm kê tham số cho mọi task).
5. Cell 19: đặt `R`, `K`; smoke 2 gate seed trong một process. Nếu lượt thứ hai lỗi (OOM, Accelerator) thì đặt
   `RESTART_ISOLATE = True` (mỗi gate seed một process, chậm hơn ~30–40 s/lượt).
6. Các cell sau Cell 19 theo thứ tự: tầng 0 → tầng 1 → chọn top K → tầng 2 → tổng hợp.
7. Cell 13 (baseline đủ fold theo cấu hình, 10 epoch với task nhỏ, 3 epoch với MNLI) là tùy chọn, không cần cho Bước 2.
8. Cell 20–24: Việc 3–5 (biến thể so với cấu hình gốc, chọn hyperparameter, ablation loss phụ, tổng hợp).
   Xem `docs/notes/2026-11-29_viec-3-4-5.md`.

Bị ngắt giữa chừng thì chạy lại đúng cell đó: lượt đã có `result.json` được bỏ qua, lượt dở được train lại từ đầu.
Hai runtime: chia task cho mỗi runtime ở tầng 1 và tầng 2 (cùng Drive, thư mục khác nhau nên không đè nhau).

## Kết quả cần đọc (trong `runs/<RUN_ID>/`)

| File | Nội dung |
|---|---|
| `audit/audit_<task>.md` | Bước 1: tham số của gate MoE và toàn mô hình |
| `restarts/screen0/screen0_<task>.csv` | tầng 0: routing tại khởi tạo của từng gate seed |
| `restarts/screen_summary.csv` | tầng 1: val loss, holdout (MNLI có thêm holdout2), router của từng gate seed |
| `restarts/full_plan.json` | top K mỗi task, phân bố val loss và holdout trên R gate seed, tương quan Spearman giữa chỉ số tầng 0 và val loss |
| `restarts/full_per_fold.csv` | tầng 2: mọi ứng viên × fold, đánh dấu ứng viên được chọn |
| `restarts/full_summary.json` | best-of-K so với gate 0 và với trung bình top K (holdout, thang 0–1) |

Mỗi `result.json` ghi sha256 của trainer đã import và commit của repo nhóm, để truy ngược kết quả về code.

Báo cáo cho thầy: (1) phân bố holdout trên R gate seed ở tầng 1, để thấy độ nhạy với khởi tạo; (2) best-of-K
chọn bằng val loss so với gate 0; (3) chỉ số tầng 0 có dự báo được val loss không. Khởi tạo nhiều lần cho nghiệm
tốt nhất trong R lần thử, không bảo đảm tối ưu toàn cục.
