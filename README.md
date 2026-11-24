# DynMoE Gate Analysis

Phân tích gradient của gate top-any trong DynMoE và khởi tạo router $W_g$.

Nhóm: Trung, Kiên, Tiến, Nhân.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `configs/` | Mỗi thí nghiệm một file YAML (task, seed, init, lr, epoch…) |
| `src/` | Code chính, viết thành module `.py` (gate, loss, data, train, logging) |
| `scripts/` | Lệnh chạy: train K-fold, tổng hợp kết quả, vẽ hình |
| `tests/` | Kiểm tra gradient (so với autograd), kiểm tra fold không trùng nhau |
| `notebooks/` | Notebook khám phá / Colab. Đặt tên: `YYYY-MM-DD_nguoi-viet_noi-dung.ipynb` |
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
- Code dùng lại nhiều lần thì chuyển từ `notebooks/` sang `src/`.
