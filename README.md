# DynMoE Gate Analysis

Phân tích gradient của gate top-any trong DynMoE và khởi tạo router $W_g$.

Nhóm: Trung, Kiên, Tiến, Nhân.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `configs/` | Mỗi thí nghiệm một file JSON (task, init, lr, epoch, lấy mẫu MNLI…); notebook chọn bằng `DYNMOE_CONFIG` |
| `src/` | Module dùng chung: gate, loss phụ, log router, kiểm kê tham số, khởi tạo nhiều lần |
| `scripts/runner/` | Pipeline train: chuẩn bị dữ liệu và fold, trainer K-fold, worker một fold, vẽ hình |
| `scripts/` | Kiểm kê tham số, khởi tạo nhiều lần (3 tầng), so sánh giao thức, tổng hợp |
| `tests/` | Kiểm tra gradient (so với autograd), kiểm tra fold không trùng nhau |
| `notebooks/` | Notebook Colab chỉ cài môi trường và gọi script (bản hiện hành: `2026-11-29_group-gate_runner.ipynb`). Đặt tên: `YYYY-MM-DD_nguoi-viet_noi-dung.ipynb` |
| `splits/` | Indices của từng fold (nhỏ, commit được) |
| `results/tables/` | Bảng tổng hợp CSV/JSON (không lưu log thô) |
| `results/figures/` | Hình PNG/PDF dùng trong bài |
| `docs/notes/` | Ghi chú chuyển từ Notion sang Markdown (đạo hàm, loss phụ, biên bản họp) |
| `docs/reports/` | Báo cáo tuần |
| `docs/references/` | Danh sách paper (link hoặc `.bib`), không lưu PDF có bản quyền |
| `paper/` | LaTeX, đồng bộ với Overleaf |

## Dữ liệu và kết quả lớn (không đưa vào Git)

| Loại | Nơi lưu |
|---|---|
| Dữ liệu GLUE đã xử lý | GCS bucket: `gs://<ten-bucket>/data/` |
| Log thô `runs/<RUN_ID>/` | GCS bucket: `gs://<ten-bucket>/runs/` |
| Checkpoint | GCS bucket: `gs://<ten-bucket>/checkpoints/` |

## Kiểm tra trên CPU

```bash
python tests/test_runner.py   # tương tự cho các file tests/test_*.py
```

`tests/test_gate.py`, `tests/test_losses.py` cần biến `DYNMOE_TUTEL_DIR` trỏ tới `<DynMoE>/EMoE/tutel/tutel`.

## Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy lại kết quả

| Bảng/hình trong bài | Lệnh | RUN_ID |
|---|---|---|
| _(điền sau)_ | | |

## Quy ước

- Không commit token, `.env`, file credential Google Cloud.
- Mỗi kết quả trong bài phải truy ngược được về config và RUN_ID.
- **Notebook gọi, `.py` làm.** Code chạy nằm trong `src/` hoặc `scripts/`, có test trong `tests/` (chạy được trên CPU);
  notebook chỉ cài môi trường, chép file từ repo và gọi script. Không nhúng code vào notebook.
- Chạy trên Colab ở một commit cố định (`DYNMOE_GROUP_COMMIT`); mỗi `result.json` ghi commit và sha256 của trainer.
