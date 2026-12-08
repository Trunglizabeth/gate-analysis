# Prompt cho agent: kiểm tra code thực nghiệm có đúng với DynMoE không

Dán toàn bộ phần dưới đường kẻ vào agent. Chạy agent từ thư mục `D:\NCKH`.

---

Bạn là reviewer code cho một dự án nghiên cứu về gate top-any của DynMoE. Nhiệm vụ: kiểm tra xem code thực nghiệm của nhóm trong `dynmoe-gate-analysis/` có tái hiện đúng code DynMoE chính thức trong `DynMoE/` không, ngoại trừ các điểm lệch có chủ đích đã liệt kê.

## Bước 0: đọc bối cảnh

Đọc hết `dynmoe-gate-analysis/docs/notes/2026-12-08_context-kiem-tra-dynmoe.md` trước khi làm gì khác. File đó có: vị trí code, quy ước "theo code chính thức, không theo paper", bảng điểm lệch có chủ đích D1–D8, các việc còn mở và số liệu để đối chiếu. Sau đó đọc `Linh tinh/loss-audit.md` và `dynmoe-gate-analysis/docs/notes/2026-11-28_cau-hinh-va-giao-thuc.md`.

## Quy tắc

- **Không sửa** bất kỳ file nào đã có trong `DynMoE/` hoặc `dynmoe-gate-analysis/`. Chỉ được tạo file mới:
  - test mới trong `dynmoe-gate-analysis/tests/` với tiền tố `test_check_dynmoe_*.py`;
  - script tạm trong `dynmoe-gate-analysis/scripts/check_dynmoe/`;
  - báo cáo ở `dynmoe-gate-analysis/docs/reports/2026-12-08_kiem-tra-dynmoe.md`.
- Chỉ chạy trên CPU, với tensor nhỏ hoặc model nhỏ (ví dụ cấu hình BERT tí hon, hoặc chỉ dựng một lớp MoE). Không train trên GLUE, không tải `bert-large-cased` nếu không cần.
- Không `git commit`, không `git push`, không đụng tới file credential, `.env` hay cấu hình Google Cloud.
- Mỗi kết luận phải có bằng chứng: `file:dòng` ở **cả hai phía** (code gốc và code nhóm), và nếu có thể thì một test hoặc phép so sánh số (`torch.allclose`, sai số tuyệt đối lớn nhất).
- Không chắc thì ghi ☐ "chưa xác định" và nói cần thêm gì để xác định. Không đoán.
- Tách rõ: điểm lệch nằm trong D1–D8 (có chủ đích) và điểm lệch ngoài danh sách đó.

## Bước 1: so sánh tĩnh (đọc code, diff)

1. Diff `scripts/runner/dynmoe_cv_train.py` với `DynMoE/EMoE/Language/search_glue_no_trainer.py`. Liệt kê mọi thay đổi ảnh hưởng tới: dựng model, chuyển FFN thành MoE, optimizer và nhóm tham số, scheduler, vòng lặp train, cách cộng loss phụ, chia cho `gradient_accumulation_steps`, fp16 và GradScaler, thời điểm ghi routing và thêm/bớt expert, chấm điểm.
2. So sánh tham số dòng lệnh thực tế mà notebook/worker truyền vào trainer (xem `scripts/runner/fold_worker.py`, `scripts/build_notebooks.py`, `runs/bs32_k5_4eb4291c0b30_r2/run_config.json`) với `DynMoE/EMoE/Language/scripts/{cola,mrpc,rte,mnli}.sh`. Lập bảng: tham số, giá trị gốc, giá trị nhóm, thuộc D nào hoặc là lệch ngoài danh sách.
3. Xác định chính xác cách notebook vá Tutel: file nào bị thay, hàm nào bị ghi đè (`gates/gated_multi_gate.py`, `losses.diverse_and_simple_gate_loss`), vá ở bước nào, có chắc file đã vá là file được import khi train không (kiểm tra đường dẫn import, cache `.pyc`, cài đặt editable hay không).

## Bước 2: kiểm tra bằng test (CPU)

Viết test mới, chạy, ghi kết quả. Tối thiểu các mục sau.

**A. Gate: forward và backward**
1. Với `x`, `W`, `G`, `experts_mask` ngẫu nhiên (bao gồm trường hợp có expert tắt trong pool và có token $k=0$), mask $m$ của `GAMoEGate` nhóm (chế độ `formula` và `autograd`) phải **giống hệt** `logits` sau `relu` + `sign` của gate gốc.
2. Gradient theo `sim_matrix`, `gates` và `x` của chế độ `formula` phải bằng gradient autograd của gate gốc (float64, `allclose`). Lưu ý trong gate gốc `logits` còn nhân `experts_mask` trước khi trừ ngưỡng.
3. `top_k` lúc train bằng nhau giữa hai bản.
4. Lặp lại trong `torch.autocast` fp16 nếu trainer chạy forward gate trong autocast; ghi sai số.

**B. Eval với token $k=0$ (D4 và việc mở dòng 7–9)**
1. Với gate gốc, chạy hết đường dispatch của Tutel (`moe_layer` + `fast_dispatch`, `normalize_one_score_gate` như cấu hình thật) cho một batch có token $k=0$. Xác định token đó thực sự đi qua bao nhiêu expert và với trọng số nào.
2. So với quy tắc `argmax_weight1` của nhóm. Kết luận: hai quy tắc cho cùng đầu ra, hay khác nhau, và khác bao nhiêu.
3. Lúc train, token có $k=0$ cho đầu ra MoE bằng gì ở cả hai bản.

**C. Trọng số kết hợp**
1. Xác nhận đầu ra MoE là $\mathbf h = \frac1k\sum_e m_e E_e(\mathbf x)$ khi `top_k` khác nhau giữa các token (kiểm tra `extract_critical` với `top_k` dạng tensor).
2. Xác nhận việc bù bias $(1-1/P)\,b$ (nếu có trong code nhóm) cũng có, hoặc tương đương, trong code gốc. Nếu chỉ có ở nhóm thì đó là lệch ngoài danh sách: báo cáo, kèm ảnh hưởng.

**D. Loss phụ**
1. `src/losses.py::diverse_and_simple_gate_loss` phải bằng hàm gốc của Tutel cả về giá trị lẫn gradient theo `W`, với mask có expert tắt. Chú ý: đường chéo, chuẩn Frobenius không bình phương, mẫu số $P=16$ của simplicity loss.
2. `aux_loss_grad` (gradient tường minh) phải bằng autograd của `diverse_and_simple_gate_loss`.
3. Xác nhận trong trainer: loss phụ cộng đúng một lần cho mỗi lớp MoE, nhân $\alpha$ một lần, chia cho `gradient_accumulation_steps` giống bản gốc. Xác nhận `DYNMOE_AUX_COMPONENTS` và `--aux_loss_weight 0` thực sự đổi loss như tên gọi.

**E. Thêm/bớt expert (việc mở dòng 17)**
1. Mô phỏng một lần thêm và bớt expert trên lớp MoE nhỏ ở cả hai bản: cột mới của `sim_matrix`, giá trị `gates` mới, `experts_mask`, và tham số FFN của expert mới phải giống nhau.
2. Kiểm tra cập nhật `sim_matrix` khi thêm expert có làm hỏng trạng thái AdamW của cột đó không (ở cả hai bản; nếu giống nhau thì ghi ✅ dù hành vi có thể không lý tưởng).
3. Thời điểm: ghi routing từ `len(train_dataloader)//2`, thêm/bớt ở `(len(train_dataloader)*3)//4` trong trainer nhóm, giống bản gốc.

**F. Seed (D2 và việc mở dòng 15)**
1. Với trainer nhóm, hai model seed khác nhau phải cho dropout mask và thứ tự batch khác nhau ở bước đầu.
2. Cùng một seed chạy hai lần phải cho kết quả giống nhau.
3. Gate seed (`DYNMOE_GATE_INIT_SEED`) chỉ đổi `sim_matrix`, không đổi RNG toàn cục.

**G. Optimizer và các nhánh ablation (D6–D8)**
1. Liệt kê nhóm tham số thật sự đưa vào AdamW: `sim_matrix` và `gates` nằm ở nhóm nào, weight decay bao nhiêu, lr bao nhiêu (kể cả khi có `--cv_router_lr`).
2. `--cv_freeze_router`: xác nhận `sim_matrix` và `gates` không đổi sau vài bước optimizer, **kể cả** dưới tác động của loss phụ và khi thêm/bớt expert. Nếu thêm expert vẫn ghi đè cột của router đóng băng thì báo cáo (số liệu cho thấy thay đổi W ở epoch 1 của router đóng băng khoảng 0,36).
3. Nhánh dense: cùng hyperparameter, cùng dữ liệu và cùng cách chọn epoch với nhánh MoE.
4. Router có thực sự được cập nhật trong nhánh mốc: sau vài bước, `sim_matrix` và `gates` thay đổi; gradient của `gates` khác 0 với expert đang bật.

**H. Đo gradient và log router**
1. `_cv_gate_grad_norm(model, scale)` và log $\rho$: gradient task và gradient phụ được tách như thế nào; có chia cho hệ số của GradScaler (fp16) trước khi tính chuẩn không; đo trước hay sau clip. Nếu chuẩn bị nhân với loss scale thì $\rho$ vẫn đúng nhưng các chuẩn tuyệt đối sai: ghi rõ.
2. Xác nhận định nghĩa $\rho = \lVert\nabla_W L_{\text{task}}\rVert / \lVert\alpha\nabla_W L_p\rVert$ dùng thống nhất trong code log.

**I. Dữ liệu và metric**
1. Tiền xử lý GLUE (khóa câu, tokenizer, `max_length=128`, padding, ánh xạ nhãn) giống bản gốc.
2. Fold: các tập val của 5 fold rời nhau và hợp lại bằng tập train; holdout không nằm trong bất kỳ tập train/val nào; MNLI lấy mẫu 25.000 phân tầng đúng với `subsample_seed`.
3. Metric: MRPC accuracy và F1, CoLA Matthews, RTE accuracy, MNLI accuracy matched và mismatched, tính giống bản gốc.

## Bước 3: báo cáo

Ghi `dynmoe-gate-analysis/docs/reports/2026-12-08_kiem-tra-dynmoe.md` gồm:

1. **Tóm tắt 5–10 dòng**: có lỗi nào làm sai kết luận thực nghiệm không. Đặc biệt trả lời: kết quả "router học hay đóng băng không khác nhau" có thể do lỗi cài đặt không.
2. **Bảng kiểm tra**, mỗi dòng một mục ở Bước 1–2:

| # | Mục | Code gốc (`file:dòng`) | Code nhóm (`file:dòng`) | Trạng thái | Bằng chứng (test, sai số) | Ảnh hưởng tới kết quả |
|---|---|---|---|---|---|---|

   Trạng thái: ✅ khớp · 🟦 lệch có chủ đích (ghi D nào) · ⚠️ lệch nhỏ ngoài danh sách · ❌ lỗi ảnh hưởng kết quả · ☐ chưa xác định.
3. **Danh sách lỗi ❌ và ⚠️**, xếp theo mức ảnh hưởng, mỗi mục: mô tả, cách tái hiện, đề xuất sửa (chỉ đề xuất, không sửa), những run nào bị ảnh hưởng (theo RUN_ID nếu xác định được).
4. **Các việc mở trong `loss-audit.md`** (dòng 7–9, 15, 17): đã đóng được chưa, kết luận.
5. **Test đã thêm**: tên file, lệnh chạy, kết quả pass/fail.

Khi xong, in ra đường dẫn file báo cáo và tóm tắt ở mục 1.
