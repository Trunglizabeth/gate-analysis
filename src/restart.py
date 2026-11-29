"""Khởi tạo router nhiều lần (multi-start): tách gate seed khỏi model seed, sàng lọc 3 tầng.

  Tầng 0  không train: đo routing của R ma trận W trên token thật (đầu vào layer MoE của BERT pretrained).
  Tầng 1  train ngắn: mỗi gate seed train 1 epoch trên fold 1, xếp hạng theo val task loss của fold.
  Tầng 2  train đủ: top K gate seed × 5 fold, chọn epoch và chọn gate seed theo val task loss của fold.
          Holdout không tham gia bất kỳ bước chọn nào.

Model seed (classifier head, dropout, thứ tự batch) giữ cố định; chỉ W đổi theo gate seed, nên mọi khác
biệt quy được về khởi tạo router. Gate seed 0 với model seed 0 chính là run baseline cùng cấu hình.

File chỉ phụ thuộc torch (và gate.py của nhóm).
"""
import copy
import json
import math
import re
import statistics as st
from pathlib import Path

import torch
import torch.nn.functional as F

RESTART_VERSION = 'restart-v1'
TASK_METRICS = {'mrpc': ['accuracy', 'f1'], 'cola': ['matthews_correlation'], 'rte': ['accuracy'],
                'mnli': ['accuracy']}
STAGES = ('screen', 'full')


# ----------------------------------------------------------------------------- bố cục thư mục
def stage_dir(run_root, stage, seed, gate_seed, task, fold, variant=None):
    """<run_root>/restarts/<stage>/seed_<s>/gate_<g>/<task>/fold_<k> (fold đánh số từ 0 như worker).

    stage: 'screen' | 'full', hoặc 'screen_smoke' | 'full_smoke' cho lượt chạy thử.
    variant: tên biến thể (Việc 3–5) -> <run_root>/variants/<tên>/<stage>/...; None = cấu hình gốc.
    """
    assert stage in STAGES or stage in tuple(s + '_smoke' for s in STAGES), stage
    root = Path(run_root) / ('restarts' if variant is None else Path('variants') / variant)
    return root / stage / f'seed_{seed}' / f'gate_{gate_seed:02d}' / task / f'fold_{fold + 1:02d}'


# ----------------------------------------------------------------------------- biến thể (Việc 3–5)
VARIANT_KEYS = {'name', 'exp', 'trainer_args', 'env', 'dense', 'note'}
ALLOWED_EXP_OVERRIDES = {'aux_loss_weight', 'learning_rate', 'weight_decay'}
ALLOWED_TRAINER_ARGS = {'--cv_router_lr', '--cv_freeze_router'}
ALLOWED_ENV = {'DYNMOE_AUX_COMPONENTS'}


def parse_variant(spec):
    """Chuẩn hóa và kiểm tra một biến thể: {'name', 'exp': {...}, 'trainer_args': [...], 'env': {...}, 'dense'}.

    Chỉ cho phép đúng các nút cần cho Việc 3–5, để không lỡ đổi phần khác của cấu hình.
    """
    v = json.loads(spec) if isinstance(spec, str) else dict(spec)
    assert set(v) <= VARIANT_KEYS, set(v) - VARIANT_KEYS
    assert re.fullmatch(r'[a-z0-9][a-z0-9_.-]*', v.get('name', '')), f"tên biến thể không hợp lệ: {v.get('name')}"
    out = {'name': v['name'], 'exp': dict(v.get('exp') or {}), 'trainer_args': [str(a) for a in v.get('trainer_args') or []],
           'env': {k: str(x) for k, x in (v.get('env') or {}).items()}, 'dense': bool(v.get('dense', False)),
           'note': v.get('note', '')}
    assert set(out['exp']) <= ALLOWED_EXP_OVERRIDES, out['exp']
    assert {a for a in out['trainer_args'] if a.startswith('--')} <= ALLOWED_TRAINER_ARGS, out['trainer_args']
    assert set(out['env']) <= ALLOWED_ENV, out['env']
    if out['env'].get('DYNMOE_AUX_COMPONENTS') not in (None, 'both', 'div', 'simp'):
        raise ValueError(out['env'])
    return out


def apply_variant(cfg, variant):
    """Bản sao cfg với các giá trị experiment bị ghi đè bởi biến thể."""
    out = copy.deepcopy(cfg)
    if variant:
        out['experiment'].update(variant['exp'])
    return out


def parse_gate_seeds(text):
    """'0-31' | '0,3,7' | '0-3,10' -> danh sách số nguyên không trùng, giữ thứ tự."""
    out = []
    for part in str(text).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = (int(v) for v in part.split('-', 1))
            assert a <= b, part
            out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    assert out and all(s >= 0 for s in out), text
    seen = set()
    return [s for s in out if not (s in seen or seen.add(s))]


# ----------------------------------------------------------------------------- lệnh cho trainer
def trainer_argv(cfg, task, fold, seed, output_dir, epochs, patience, min_epochs, max_train_steps=None,
                 dense=False, extra=()):
    """Cùng các cờ fold_worker truyền cho dynmoe_cv_train; chỉ đổi số epoch và luật dừng.

    dense=True: BERT dense (bỏ --to_MoE), đối chứng của Việc 3. extra: cờ thêm của biến thể.
    """
    exp = cfg['experiment']
    argv = [
        'dynmoe_cv_train.py', '--task_name', task,
        '--model_name_or_path', cfg['paths']['model_snapshot'],
        '--to_MoE', '--gate_type', 'gated_multi_gate', '--adaptive_experts',
        '--num_experts', str(exp['num_experts']), '--max_expert_num', str(exp['max_expert_num']),
        '--expert_repeat', str(exp['expert_repeat']), '--random_cluster',
        '--moe_layers', *map(str, exp['moe_layers']),
        '--seeds', str(seed), '--learning_rates', str(exp['learning_rate']),
        '--aux_loss_weight', str(exp['aux_loss_weight']),
        '--weight_decay', str(exp['weight_decay']),
        '--per_device_train_batch_size', str(exp['batch_size']),
        '--per_device_eval_batch_size', str(exp['eval_batch_size']),
        '--gradient_accumulation_steps', str(exp['gradient_accumulation_steps']),
        '--max_length', str(exp['max_length']),
        '--num_train_epochs', str(int(epochs)), '--use_fp16',
        '--cv_data_root', cfg['paths']['prepared_data'], '--cv_fold', str(fold),
        '--cv_holdout_split', exp['holdout_split'][task],
        '--cv_patience', str(int(patience)),
        '--cv_min_delta', str(exp['early_stopping_min_delta']),
        '--cv_min_epochs', str(int(min_epochs)),
        '--cv_router_capture', str(exp['router_capture_examples']),
        '--cache_dir', cfg['paths']['cache'], '--output_dir', str(output_dir),
    ]
    holdout2 = (exp.get('holdout2_split') or {}).get(task)
    if holdout2:
        argv += ['--cv_holdout2_split', holdout2]
    if exp.get('log_router_weights'):
        argv.append('--cv_w_diagnostics')
    if exp.get('router_no_decay') and not dense:
        argv.append('--cv_router_no_decay')
    if exp.get('log_router_epoch0') and not dense:
        argv.append('--cv_router_epoch0')
    if max_train_steps:
        argv += ['--max_train_steps', str(int(max_train_steps))]
    if dense:
        argv.remove('--to_MoE')
    return argv + [str(a) for a in extra]


def gate_env(exp, gate_seed):
    """Biến môi trường mà gate của nhóm đọc khi Tutel dựng gate."""
    return {'DYNMOE_GATE_INIT_SEED': str(int(gate_seed)),
            'DYNMOE_GATE_INIT': exp['gate_init'],
            'DYNMOE_GATE_INIT_SCALE': str(float(exp['gate_init_scale'])),
            'DYNMOE_GATE_BACKWARD': exp['gate_backward'],
            'DYNMOE_GATE_EVAL_K0': exp['eval_k0_rule'],
            # Mặc định đủ hai thành phần (như DynMoE); biến thể ghi đè sau. Đặt lại mỗi lượt để
            # các lượt chạy chung một process không thừa kế giá trị của lượt trước.
            'DYNMOE_AUX_COMPONENTS': 'both'}


# ----------------------------------------------------------------------------- tầng 0
@torch.no_grad()
def routing_proxies(x, W, n_active, G=None):
    """Thống kê routing tại khởi tạo, cùng luật của gate: m = 1[σ(cos(x, w_e)) > σ(G_e)] trên expert đang bật.

    x: [N, d] token thật; W: [d, P]; n_active: số expert bật lúc đầu (a_e = 1 với e < n_active).
    """
    x = x.double()
    W = W.double()
    P = W.shape[1]
    G = torch.zeros(P, dtype=torch.float64) if G is None else G.double()
    a = torch.zeros(P, dtype=torch.float64)
    a[:n_active] = 1.0
    s = F.normalize(x, dim=1) @ F.normalize(W, dim=0)
    m = (a * torch.sigmoid(s) - torch.sigmoid(G) > 0).double()[:, :n_active]
    k = m.sum(1)
    load = m.mean(0)                                    # tỉ lệ token chọn expert e
    Wa = F.normalize(W[:, :n_active], dim=0)
    C = Wa.T @ Wa
    off = C - torch.eye(n_active, dtype=C.dtype)
    margin = (s[:, :n_active] - G[:n_active]).abs()     # khoảng cách tới ngưỡng (chỉ đúng khi G = 0)
    return {
        'mean_k': float(k.mean()), 'std_k': float(k.std(unbiased=False)),
        'frac_k0': float((k == 0).double().mean()),
        'frac_k_all': float((k == n_active).double().mean()),
        'load_min': float(load.min()), 'load_max': float(load.max()),
        'load_cv': float(load.std(unbiased=False) / load.mean().clamp_min(1e-12)),
        'max_abs_cos_active': float(off.abs().max()) if n_active > 1 else 0.0,
        'diversity_active': float(torch.linalg.matrix_norm(off)),
        'median_abs_score': float(margin.median()),
        'n_tokens': int(x.shape[0]),
    }


# ----------------------------------------------------------------------------- chọn epoch
def select_epoch(history, max_epoch=None, min_delta=1e-4, key='val_task_loss'):
    """Đúng luật của trainer: epoch mới thay best khi val < best − min_delta. Trả về số epoch (từ 1)."""
    best, best_epoch = math.inf, None
    for row in history:
        if max_epoch is not None and row['epoch'] > max_epoch:
            break
        if row[key] < best - min_delta:
            best, best_epoch = row[key], row['epoch']
    if best_epoch is None:
        raise ValueError('history rỗng hoặc không có epoch hợp lệ')
    return best_epoch


def read_history(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def summarize_history(history, task, max_epoch=None, min_delta=1e-4, layer=None):
    """Tóm tắt một lượt train: epoch chọn theo val loss, metric fold-val và holdout tại epoch đó."""
    best = select_epoch(history, max_epoch, min_delta)
    row = history[best - 1]
    used = [r for r in history if max_epoch is None or r['epoch'] <= max_epoch]
    out = {'selected_epoch': best, 'epochs_used': len(used),
           'selected_val_task_loss': row['val_task_loss'],
           'val_task_loss_by_epoch': [r['val_task_loss'] for r in used],
           'train_task_loss_by_epoch': [r['train_task_loss'] for r in used],
           'min_train_task_loss': min(r['train_task_loss'] for r in used),
           'fold_val': {m: row[m] for m in TASK_METRICS[task]},
           'holdout': {m: row['holdout_' + m] for m in TASK_METRICS[task]},
           'holdout_task_loss': row['holdout_task_loss']}
    if 'holdout2_task_loss' in row:     # MNLI: validation_mismatched
        out['holdout2'] = {m: row['holdout2_' + m] for m in TASK_METRICS[task]}
        out['holdout2_task_loss'] = row['holdout2_task_loss']
    router = (row.get('router') or {}).get(str(layer)) if layer is not None else None
    if router:
        ho, gr = router.get('holdout') or {}, router.get('grad') or {}
        out['router'] = {'holdout_mean_k': ho.get('mean_k'), 'holdout_frac_k0': ho.get('frac_k0'),
                         'rho_median': gr.get('rho_median'),
                         'active': sum(router['params']['active'])}
    return out


# ----------------------------------------------------------------------------- xếp hạng, tổng hợp
def rank(rows, key='selected_val_task_loss'):
    """Sắp xếp tăng dần theo key (val loss nhỏ hơn là tốt hơn); hòa thì gate seed nhỏ hơn đứng trước."""
    return sorted(rows, key=lambda r: (r[key], r['gate_seed']))


def top_k_by_task(rows, k, key='selected_val_task_loss'):
    """{task: [gate seed, ...]} k gate seed tốt nhất của mỗi task."""
    out = {}
    for task in sorted({r['task'] for r in rows}):
        out[task] = [r['gate_seed'] for r in rank([r for r in rows if r['task'] == task], key)[:k]]
    return out


def primary_score(task, metrics):
    """Một con số cho mỗi task (MRPC: trung bình acc và F1, cùng epoch), thang 0–1."""
    return st.mean(metrics[m] for m in TASK_METRICS[task])


def best_of(candidates):
    """Chọn ứng viên có val loss của fold nhỏ nhất (không nhìn holdout)."""
    return rank(candidates)[0]


def spread(values):
    vals = list(values)
    return {'n': len(vals), 'mean': st.mean(vals), 'std': st.stdev(vals) if len(vals) > 1 else None,
            'min': min(vals), 'max': max(vals)}
