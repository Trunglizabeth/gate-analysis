# Khởi tạo router nhiều lần (Bước 2) — cách chạy trên Colab

Cấu hình: gaussian ×1, model seed 0, gate seed 0–31, 3 task × 5 fold, cấu trúc model theo script gốc của
DynMoE, giao thức của nhóm (chọn epoch và chọn gate seed theo val task loss của fold; holdout chỉ để báo cáo).

## Ý tưởng

| Tầng | Việc | Chọn bằng | Ước tính trên L4 |
|---|---|---|---|
| 0 | 32 W × 3 task, không train: mean k, tỉ lệ k = 0, lệch tải, cos giữa các cột | chỉ để loại lần bốc suy biến và đo tương quan | ~0,3 giờ |
| 1 | 32 gate seed × 3 task, fold 1, 1 epoch | val task loss fold 1 → top K = 3 mỗi task | ~3 giờ |
| 2 | top K × 5 fold, 3 epoch, không dừng sớm | val task loss của từng fold | ~3,5–4 giờ |

Tổng khoảng 7 giờ L4, tức khoảng 34 CU nếu L4 ≈ 4,8 CU/giờ (kiểm lại trong Colab → Resources).

- **Gate seed 0 + model seed 0 = baseline `e142a3d9377f`**. Ở tầng 1, gate 0 vẫn được chạy lại 1 epoch để kiểm
  tái lập (`select_restarts.py screen` in ra chênh lệch val loss epoch 1). Ở tầng 2, nếu gate 0 lọt top K thì dùng
  lại log baseline, cắt về 3 epoch đầu với đúng luật chọn epoch, không train lại.
- **3 epoch ở tầng 2:** trong 15 fold của baseline gaussian ×1, best epoch ≤ 3 ở 14 fold (MRPC fold 3 là epoch 4).
  So sánh luôn cắt mọi ứng viên, kể cả baseline, về cùng 3 epoch.
- **Hạn chế cần ghi trong bài:** top K chọn trên fold 1, mà phần val của fold 1 nằm trong train của fold 2–5.

## Chuẩn bị

1. Mở notebook `2026-11-24_group-gate_kfold.ipynb`, Cell 01 đặt `gate_init='gaussian'`, `gate_init_scale=1.0`,
   giữ nguyên mọi giá trị khác. **Dùng GPU L4** để `RUN_ID` trùng `e142a3d9377f` (đổi GPU thì RUN_ID đổi và không
   dùng lại được baseline). Chạy Cell 01–11, phải thấy các dấu `..._OK`. Không cần chạy Cell 13.
2. Đưa repo nhóm lên runtime, ví dụ `git clone` vào `/content/dynmoe-gate-analysis`, rồi chạy cell dưới.

```python
GROUP = Path('/content/dynmoe-gate-analysis')
RUN_DIR = CONFIG_FILE.parent            # .../runs/bs32_k5_e142a3d9377f
assert RUN_DIR.name.endswith('e142a3d9377f'), RUN_DIR
OUT0 = RUN_DIR / 'restarts' / 'screen0'

def group_run(script, *args, log_name):
    log = RUN_DIR / 'restarts' / 'logs' / log_name
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(PY), '-u', str(GROUP / 'scripts' / script), *map(str, args)]
    print(' '.join(cmd))
    with log.open('w', encoding='utf-8') as f:
        p = subprocess.Popen(cmd, cwd=LANG, env=TRAIN_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace')
        for line in p.stdout:
            f.write(line); f.flush()
            if line.startswith(('RESTART_', 'SKIP_', 'EPOCH_RESULT', 'SCREEN0', 'AUDIT', 'mrpc', 'cola', 'rte')):
                print(line, end='', flush=True)
        assert p.wait() == 0, f'Lỗi, xem {log}'
```

## Các bước

```python
# 0. Bước 1 (kiểm kê tham số), một lần cho mỗi task.
for task in EXP['tasks']:
    group_run('audit_model.py', '--config', CONFIG_FILE, '--task', task, '--out', RUN_DIR / 'audit',
              log_name=f'audit_{task}.log')

# 1. Smoke: 2 gate seed trong cùng một process, 8 bước. Kiểm tra chạy nhiều lượt trong một process ổn.
group_run('restart_worker.py', '--config', CONFIG_FILE, '--task', 'mrpc', '--fold', 0,
          '--stage', 'screen', '--gate_seeds', '1,2', '--smoke_steps', 8, log_name='smoke.log')
# Nếu lượt thứ hai lỗi (OOM, Accelerator): thêm '--isolate' vào các lệnh tầng 1 và 2 (chậm hơn ~30–40 s/lượt).

# 2. Tầng 0.
group_run('screen_inits.py', '--config', CONFIG_FILE, '--gate_seeds', '0-31', '--out', OUT0,
          log_name='screen0.log')

# 3. Tầng 1. Hai runtime thì chia task cho mỗi runtime (cùng Drive, thư mục khác nhau nên không đè nhau).
for task in EXP['tasks']:
    group_run('restart_worker.py', '--config', CONFIG_FILE, '--task', task, '--fold', 0,
              '--stage', 'screen', '--gate_seeds', '0-31', log_name=f'screen_{task}.log')

# 4. Chọn top K.
group_run('select_restarts.py', 'screen', '--run_dir', RUN_DIR, '--k', 3, '--screen0', OUT0,
          log_name='select_screen.log')
PLAN = json.loads((RUN_DIR / 'restarts' / 'full_plan.json').read_text())

# 5. Tầng 2.
for task, info in PLAN['tasks'].items():
    if not info['train']:
        continue
    for fold in range(EXP['n_splits']):
        group_run('restart_worker.py', '--config', CONFIG_FILE, '--task', task, '--fold', fold,
                  '--stage', 'full', '--gate_seeds', ','.join(map(str, info['train'])),
                  log_name=f'full_{task}_fold{fold + 1}.log')

# 6. Tổng hợp.
group_run('select_restarts.py', 'full', '--run_dir', RUN_DIR, log_name='select_full.log')
```

Bị ngắt giữa chừng thì chạy lại đúng cell đó: lượt đã có `result.json` được bỏ qua, lượt dở được train lại từ đầu.

## Kết quả cần đọc

| File | Nội dung |
|---|---|
| `restarts/screen0/screen0_<task>.csv` | routing tại khởi tạo của 32 gate seed |
| `restarts/screen_summary.csv` | tầng 1: val loss, holdout, router của từng gate seed, kèm chỉ số tầng 0 |
| `restarts/full_plan.json` | top K mỗi task, phân bố val loss và holdout trên 32 gate seed, tương quan Spearman giữa chỉ số tầng 0 và val loss, kiểm tra tái lập gate 0 |
| `restarts/full_per_fold.csv` | tầng 2: mọi ứng viên × fold, đánh dấu ứng viên được chọn |
| `restarts/full_summary.json` | best-of-K so với gate 0 và với trung bình top K (holdout, thang 0–1) |

Báo cáo cho thầy: (1) phân bố holdout trên 32 gate seed ở tầng 1, để thấy độ nhạy với khởi tạo; (2) best-of-K
chọn bằng val loss so với gate 0; (3) chỉ số tầng 0 có dự báo được val loss không. Khởi tạo nhiều lần cho nghiệm
tốt nhất trong R lần thử, không bảo đảm tối ưu toàn cục.
