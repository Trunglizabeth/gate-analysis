# Context: kiểm tra thực nghiệm của nhóm so với DynMoE (cập nhật 08/12/2026)

File này là bối cảnh cho agent kiểm tra code. Đọc hết file này trước khi đọc code.

## 1. Nghiên cứu là gì

Nhóm 4 người (Trung, Kiên, Tiến, Nhân, VNU-UET) phân tích **gate top-any của DynMoE** (Guo et al., ICLR 2025, arXiv 2405.14297v4):

- Công thức gradient của task loss và loss phụ theo tham số router $W_g$ (`sim_matrix`) và ngưỡng $G$ (`gates`), đã kiểm chứng gradient loss chính bằng autograd.
- Khởi tạo $W_g$: vì score là cosine nên scale của từng cột không ảnh hưởng routing, một lần khởi tạo là đủ.
- Thực nghiệm trên GLUE (CoLA, MRPC, RTE, MNLI 25k) với `bert-large-cased`, một lớp MoE ở layer 10.

Mục tiêu của lần kiểm tra: xác nhận **cấu trúc model và cơ chế router của nhóm trùng với code DynMoE chính thức**, ngoại trừ các điểm lệch có chủ đích ở mục 4. Mọi kết luận trong bài phụ thuộc vào điều này.

## 2. Vị trí code (gốc: `D:\NCKH`)

| Thành phần | Đường dẫn |
|---|---|
| Code DynMoE chính thức (commit `49272326e794b24bbebe3a9c6df3c079b3dd887b`) | `DynMoE/` |
| Gate gốc | `DynMoE/EMoE/tutel/tutel/gates/gated_multi_gate.py` |
| Loss phụ gốc | `DynMoE/EMoE/tutel/tutel/impls/losses.py` (`diverse_and_simple_gate_loss`) |
| Dispatch, chuẩn hóa trọng số | `DynMoE/EMoE/tutel/tutel/impls/fast_dispatch.py`, `moe_layer.py` |
| Chuyển FFN thành MoE | `DynMoE/EMoE/Language/moe_utils.py` |
| Trainer GLUE gốc | `DynMoE/EMoE/Language/search_glue_no_trainer.py` |
| Script chạy gốc | `DynMoE/EMoE/Language/scripts/{cola,mrpc,rte,mnli}.sh` |
| Repo nhóm | `dynmoe-gate-analysis/` |
| Gate nhóm (thay file gate gốc trong Tutel) | `dynmoe-gate-analysis/src/gate.py` |
| Loss phụ nhóm (ghi đè `losses.diverse_and_simple_gate_loss`) | `dynmoe-gate-analysis/src/losses.py` |
| Trainer K-fold của nhóm (bản sửa từ trainer gốc) | `dynmoe-gate-analysis/scripts/runner/dynmoe_cv_train.py` |
| Worker một fold, chuẩn bị dữ liệu và fold | `dynmoe-gate-analysis/scripts/runner/fold_worker.py`, `prepare_assets.py` |
| Log router, kiểm kê tham số, khởi tạo nhiều lần | `dynmoe-gate-analysis/src/router_logging.py`, `param_audit.py`, `restart.py` |
| Notebook sinh từ script (cách vá Tutel nằm ở đây) | `dynmoe-gate-analysis/scripts/build_notebooks.py`, `notebooks/2026-11-29_group-gate_runner.ipynb`, `notebooks/2026-12-02_chay-phan-con-thieu.ipynb` |
| Test CPU hiện có | `dynmoe-gate-analysis/tests/test_*.py` (`test_gate.py`, `test_losses.py` cần `DYNMOE_TUTEL_DIR=<DynMoE>/EMoE/tutel/tutel`) |
| Config đang dùng | `dynmoe-gate-analysis/configs/glue4_mnli25k_gaussian_x1.json` |
| Config của run mới nhất | `dynmoe-gate-analysis/runs/bs32_k5_4eb4291c0b30_r2/run_config.json` |
| Đối chiếu paper và code (18 mục, 24/11) | `Linh tinh/loss-audit.md` |
| Quyết định cấu hình và giao thức (28/11) | `dynmoe-gate-analysis/docs/notes/2026-11-28_cau-hinh-va-giao-thuc.md` |
| Kết quả mới nhất | `dynmoe-gate-analysis/docs/latex/bao_cao_3_12.tex`, `results/tables/ket_qua_r2/*.csv` |

## 3. Quy ước: "đúng với DynMoE" nghĩa là gì

- **Theo code chính thức, không theo văn bản paper**, khi hai bên lệch nhau (đã chốt 24/11). Ví dụ: STE với $\kappa_e = m_e$ (ReLU trước `sign` chặn gradient), $W_g$ chuẩn hóa từng cột trong loss phụ, mẫu số của simplicity loss là kích thước pool $P = 16$.
- **Cấu trúc model** phải trùng script GLUE gốc: `bert-large-cased`, MoE ở layer `[10]`, 8 expert ban đầu, pool tối đa 16, `expert_repeat = 16`, `--random_cluster`, adaptive experts bật, $\alpha = 0{,}01$. Với `expert_repeat = 16`, mỗi expert là bản sao đầy đủ của FFN (4.096 neuron).
- **Thêm/bớt expert**: ghi routing từ `step == len(train_dataloader) // 2`, thêm/bớt ở `step == (len(train_dataloader) * 3) // 4` (trainer gốc, dòng 697 và 762).

## 4. Điểm lệch có chủ đích (không tính là lỗi, nhưng phải xác nhận đúng là chỉ lệch như mô tả)

| # | Điểm lệch | Lý do |
|---|---|---|
| D1 | Gate nhóm tính backward bằng công thức tường minh (`TopAnyRouting`, `DYNMOE_GATE_BACKWARD=formula`) thay vì autograd qua `relu` + `sign` | Để kiểm soát và log; về toán phải **bằng** autograd của bản gốc. Chế độ `autograd` giữ đúng bản gốc |
| D2 | Không gọi `torch.manual_seed(1)` trong `__init__` của gate; khởi tạo $W_g$ bằng `torch.Generator` riêng | Lỗi seed của bản gốc làm các seed giống nhau |
| D3 | Khởi tạo $W_g$: `orthogonal` (QR) hoặc `gaussian` (chuẩn hóa từng cột), nhân hệ số `scale` | Thí nghiệm khởi tạo. Bản gốc: `orthogonal_` trên ma trận $16\times d$ rồi chuyển vị |
| D4 | Eval, token có $k = 0$: `argmax_weight1` (one-hot tại argmax $a_e\sigma(s_e)$) | Bản gốc thay cả hàng bằng score mềm; trọng số có thể phụ thuộc batch. Chế độ `original` giữ bản gốc |
| D5 | Giao thức: 5 fold từ tập train (split seed 42), chọn epoch theo val loss của fold, báo cáo trên holdout không tham gia chọn | Bản gốc chọn epoch và lr trên chính GLUE validation rồi báo cáo trên tập đó |
| D6 | Weight decay 0,01, router không decay (`--cv_router_no_decay`); bản gốc 0,0 | Hyperparameter, đã ghi trong ghi chú 28/11 |
| D7 | lr cố định $2\cdot10^{-5}$, batch 32, fp16, tối đa 10 epoch có dừng sớm (patience 2 từ epoch 5); MNLI 3 epoch | Bản gốc quét lr $\{2,3,5\}\times10^{-5}$ × 3 seed |
| D8 | Các nhánh thí nghiệm: `--cv_freeze_router`, BERT dense, `--cv_router_lr`, `DYNMOE_AUX_COMPONENTS` (`both`/`div`/`simp`), `--aux_loss_weight` | Ablation Việc 3–5 |

Bất kỳ điểm lệch nào **không** có trong bảng này mà ảnh hưởng tới forward, backward, loss, optimizer, dữ liệu hay metric đều phải báo cáo.

## 5. Việc còn mở từ lần đối chiếu 24/11 (`loss-audit.md`)

- Dòng 7–9: `extract_critical` khi `top_k` là tensor; đầu ra của token có $k = 0$ lúc train; eval có thực sự chỉ chọn một expert không.
- Dòng 15: lỗi seed đã sửa trong gate nhóm, nhưng chưa kiểm chứng dropout mask khác nhau giữa các seed sau khi sửa.
- Dòng 17: đọc lại code thêm/bớt expert (khởi tạo cột mới của $W_g$, $G$, và tham số expert mới; trạng thái optimizer).

## 6. Số liệu để đối chiếu nhanh

- Kiểm kê tham số (Việc 1, mọi task): router 16.416 tham số ($W$: $1024\times16$, $G$: 16, mask: 16). $W$ của expert tắt có gradient $\neq 0$ (chỉ từ loss phụ), $G$ của expert tắt và expert tắt không có gradient. Sau khi bù $(1-1/P)\,b$, đầu ra MoE lệch FFN pretrained khoảng $10^{-5}$.
- Gradient trên $W$ (cấu hình mốc): $\lVert\alpha\nabla L_{\text{simp}}\rVert = 2{,}5\cdot10^{-3}$ không đổi, khớp với $\alpha\cdot\sqrt{P}/P = 0{,}01\cdot 4/16$; $\lVert\alpha\nabla L_{\text{div}}\rVert\approx 2\cdot10^{-2}$; $\lVert\nabla L_{\text{task}}\rVert\approx 2\text{–}9\cdot10^{-4}$.
- Sau 3 epoch: $\max|G|\approx10^{-3}$, mean $k\approx 4{,}8$–$5{,}1$, 9 expert bật ở mọi task và mọi fold.
- Kết quả hiệu năng chính: đóng băng router, dense, đổi $\alpha$, đổi lr router, bỏ từng thành phần loss phụ, đổi khởi tạo đều không khác mốc vượt quá độ lệch giữa các fold. Vì kết luận này "âm tính", nhóm cần chắc chắn không phải do lỗi cài đặt (ví dụ: router thực ra không được cập nhật, `--cv_freeze_router` không có tác dụng, loss phụ bị cộng sai, hoặc gradient bị chặn ở đâu đó).
