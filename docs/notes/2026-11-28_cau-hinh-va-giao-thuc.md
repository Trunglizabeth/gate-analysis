# Cấu hình và giao thức huấn luyện (chốt ngày 28/11/2026)

## Quyết định

- **Cấu trúc model: theo script GLUE gốc của DynMoE** (`EMoE/Language/scripts/{cola,mrpc,rte}.sh`, commit 4927232).
  Cấu hình đang chạy đã trùng khớp nên **không cần chạy lại baseline**.
- **Giao thức train và báo cáo: giữ của nhóm.** Code gốc chọn epoch và lr trên chính tập được báo cáo.

## Cấu trúc model: code gốc, paper và nhóm

| Mục | Script gốc | Văn bản paper | Nhóm |
|---|---|---|---|
| Backbone | bert-large-cased | BERT-large | bert-large-cased (revision cố định) |
| Layer MoE | `10` | không nói | `[10]` |
| Expert ban đầu / tối đa | 8 / 16 | 6 / 8 | 8 / 16 |
| `expert_repeat` | 16 | không nói | 16 |
| Chia neuron | `--random_cluster` (khối liên tiếp) | MoEfication | như script gốc |
| Ghi routing / thêm, bớt expert | 1/2 → 3/4 mỗi epoch | 1/3 → 2/3 | như script gốc |
| α (loss phụ) | 0,01 (mặc định) | không nói | 0,01 |

Với `expert_repeat = max_expert_num = 16`, mỗi expert gồm cả 16 cụm, nên **16 expert là bản sao đầy đủ
của FFN** (4096 neuron). Văn bản paper và script không khớp nhau; nhóm theo script, ghi điểm lệch này vào bài.

## Giao thức: code gốc và nhóm

| Mục | Code gốc (`search_glue_no_trainer.py`) | Nhóm |
|---|---|---|
| Tập chấm sau mỗi epoch | GLUE validation | val của fold (tách từ train) |
| Chọn epoch | metric lớn nhất trên GLUE validation (dòng 837–846) | val loss của fold nhỏ nhất (min delta 1e-4) |
| Dừng sớm | > 3 epoch không cải thiện | patience 2, chỉ từ epoch 5 |
| Chọn lr | trung bình 3 seed của metric lớn nhất, trên cùng tập (dòng 937–951) | 1 lr (2e-5) |
| Tập báo cáo | **chính GLUE validation đã dùng để chọn** | holdout không tham gia chọn (MRPC: test; CoLA, RTE: GLUE validation) |
| Weight decay | 0,0 | 0,01, không áp lên router |

Weight decay là hyperparameter, không phải giao thức; khác biệt này cần ghi rõ khi so sánh.

## Bằng chứng: mức thổi phồng của cách chọn trong code gốc

`scripts/protocol_gap.py` tính lại từ log đã có, không train thêm. "Kiểu DynMoE" = metric holdout tại epoch
có metric holdout lớn nhất (MRPC: theo trung bình acc và F1, cùng một epoch). Với CoLA và RTE, holdout chính là
GLUE validation, nên đây đúng là con số code gốc sẽ báo cho một lr, một seed. Chưa tính phần chọn lr trên cùng
tập, nên mức chênh thật của code gốc còn lớn hơn.

Trung bình 5 fold (`results/tables/protocol_gap.csv`):

| Khởi tạo | MRPC acc | CoLA MCC | RTE acc |
|---|---|---|---|
| orthogonal ×1 | 82,62 → 84,12 (+1,50) | 59,29 → 63,61 (+4,32) | 67,36 → 70,47 (+3,10) |
| gaussian ×1 | 83,51 → 83,90 (+0,38) | 60,20 → 63,87 (+3,67) | 64,48 → 67,08 (+2,60) |
| orthogonal ×32 | 81,92 → 83,48 (+1,55) | 62,13 → 63,48 (+1,36) | 65,20 → 71,48 (+6,28) |
| gaussian ×32 | 81,89 → 83,80 (+1,91) | 60,97 → 63,06 (+2,09) | 66,35 → 70,25 (+3,90) |

Mức chênh lên tới gần 10 điểm ở một fold RTE. Mức chênh còn khác nhau giữa các kiểu khởi tạo, nên dùng
giao thức của code gốc thì thứ hạng giữa các khởi tạo cũng có thể đổi.

## Hệ quả cho bài

- Không so trực tiếp số của nhóm với bảng trong paper; nếu cần, báo thêm cột "kiểu DynMoE" tính bằng
  `protocol_gap.py` để người đọc thấy khoảng cách.
- Thí nghiệm khởi tạo nhiều lần (gaussian ×1, 32 gate seed) dùng giao thức của nhóm: chọn ứng viên theo val
  loss của fold, holdout chỉ để báo cáo.
