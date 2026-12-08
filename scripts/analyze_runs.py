"""Phân tích log train cho Việc 3 (mô hình có học tối ưu không) và Việc 5 (loss thành phần). Chỉ đọc file.

Đọc mọi history.jsonl dưới các thư mục đưa vào: run cũ (results/DynMoE_results_*/run), hoặc run mới gồm cả
restarts/ và variants/. Với mỗi lượt train (task, fold, gate seed, biến thể) tính:

  * học và tổng quát hóa: epoch chọn theo val loss, val loss nhỏ nhất, val loss tăng thêm bao nhiêu tới epoch cuối,
    khoảng cách val − train tại epoch được chọn, train loss nhỏ nhất;
  * router: |G| lớn nhất, độ dài cột W (expert bật / tắt), tổng thay đổi tương đối của W, ρ, mean k, tỉ lệ k = 0,
    độ lệch tải, tỉ lệ quyết định (token, expert) đổi so với epoch 0 (nếu có) hoặc epoch 1, trên token holdout đã lưu;
  * loss phụ: aux đã nhân α so với task loss; nếu có log mới: L_div, L_simp, độ lớn và cos giữa gradient task,
    L_div, L_simp trên W; độ tách giữa các expert.

Kết quả: epochs.csv (từng epoch), runs.csv (từng lượt), groups.csv + summary.md (trung bình theo nhóm × task).
Có matplotlib thì vẽ thêm fig_loss_<task>.png, fig_router_<task>.png.

    python scripts/analyze_runs.py results/DynMoE_results_*/run --out results/tables/analysis_existing
"""
import argparse
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

import restart as rs  # noqa: E402


def find_config(path):
    for parent in path.parents:
        cfg = parent / 'run_config.json'
        if cfg.exists():
            return parent, json.loads(cfg.read_text())
    raise FileNotFoundError(f'Không thấy run_config.json phía trên {path}')


def identify(hist, run_root):
    """(task, fold, gate seed, nhóm) từ đường dẫn .../<task>/fold_<k>/s<seed>_lr<lr>/history.jsonl."""
    rel = hist.relative_to(run_root).parts
    task, fold = rel[-4], int(rel[-3].split('_')[1])
    if rel[0] == 'restarts':
        stage, gate = rel[1], int(rel[3].split('_')[1])
        group = f'restart_{stage}'
    elif rel[0] == 'variants':
        stage, gate = rel[2], int(rel[4].split('_')[1])
        group = f'variant_{rel[1]}_{stage}'
    elif rel[0] in ('smoke', 'smoke_trend'):
        return None
    else:
        stage, gate = 'baseline', None
        group = 'baseline'
    return task, fold, gate, group, stage


def init_label(cfg):
    exp = cfg['experiment']
    scale = exp.get('gate_init_scale')
    return f"{exp['gate_init']} x{scale:g}" if scale is not None else exp['gate_init']


def flips(run_dir):
    """{epoch: tỉ lệ quyết định (token, expert) khác so với epoch tham chiếu}, tham chiếu = epoch 0 hoặc 1."""
    files = sorted(run_dir.glob('router_tokens_layer*_epoch*.npz'))
    if len(files) < 2:
        return None, {}
    by_epoch = {int(f.stem.split('epoch')[-1]): f for f in files}
    ref_epoch = min(by_epoch)
    with np.load(by_epoch[ref_epoch]) as z:
        m0, valid, a = z['m'].astype(bool), z['attention_mask'].astype(bool), z['a'] > 0
    out = {}
    for e, f in sorted(by_epoch.items()):
        if e == ref_epoch:
            continue
        with np.load(f) as z:
            m = z['m'].astype(bool)
        if m.shape != m0.shape:
            continue
        out[e] = float((m[valid][:, a] != m0[valid][:, a]).mean())
    return ref_epoch, out


def epoch_row(row, task, layer, alpha):
    out = {'epoch': row['epoch'], 'train_task_loss': row['train_task_loss'], 'val_task_loss': row['val_task_loss'],
           'holdout_primary': rs.primary_score(task, {m: row['holdout_' + m] for m in rs.TASK_METRICS[task]}),
           'train_weighted_aux_loss': row.get('train_weighted_aux_loss'),
           'router_W_relative_change': row.get('router_W_relative_change')}
    if 'holdout2_task_loss' in row:
        out['holdout2_primary'] = rs.primary_score(task, {m: row['holdout2_' + m] for m in rs.TASK_METRICS[task]})
    r = (row.get('router') or {}).get(str(layer))
    if not r:
        return out
    act = np.array(r['params']['active']) > 0
    G = np.array([np.nan if v is None else v for v in r['params']['G']], dtype=float)
    wn = np.array([np.nan if v is None else v for v in r['params']['w_norm']], dtype=float)
    ho, gr, aux, ex = r.get('holdout') or {}, r.get('grad') or {}, r.get('aux') or {}, r.get('experts') or {}
    out.update({'active': int(act.sum()), 'G_absmax_active': float(np.nanmax(np.abs(G[act]))),
                'w_norm_active': float(np.nanmean(wn[act])),
                'w_norm_inactive': float(np.nanmean(wn[~act])) if (~act).any() else None,
                'holdout_mean_k': ho.get('mean_k'), 'holdout_frac_k0': ho.get('frac_k0'),
                'holdout_load_cv': ho.get('load_cv'), 'rho_median': gr.get('rho_median'),
                'L_div': aux.get('L_div_mean'), 'L_simp': aux.get('L_simp_mean'),
                'grad_task': aux.get('grad_norm_task_mean'), 'grad_div': aux.get('grad_norm_div_mean'),
                'grad_simp': aux.get('grad_norm_simp_mean'), 'cos_task_div': aux.get('cos_task_div_mean'),
                'cos_task_simp': aux.get('cos_task_simp_mean'),
                'expert_from_init': ex.get('from_init_mean'), 'expert_pair_mean': ex.get('pair_mean')})
    # Log cũ không tách hai thành phần: L_simp = trung bình độ dài cột W (cuối epoch, cả 16 cột);
    # L_div ≈ aux/α − L_simp (aux là trung bình trên các bước train, nên chỉ là ước lượng).
    out['L_simp_from_norms'] = float(np.nanmean(wn))
    aux_w = row.get('train_weighted_aux_loss')
    out['L_div_est'] = (aux_w / alpha - out['L_simp_from_norms']) if (aux_w is not None and alpha) else None
    return out


def collect(roots):
    epochs, runs = [], []
    for root in roots:
        for hist in sorted(Path(root).rglob('history.jsonl')):
            run_root, cfg = find_config(hist)
            ident = identify(hist, run_root)
            if ident is None:
                continue
            task, fold, gate, group, stage = ident
            # Bỏ lượt chạy thử (*_smoke) và lượt dở dang (thư mục fold chưa có result.json).
            if stage.endswith('_smoke') or not (hist.parent.parent / 'result.json').exists():
                continue
            exp = cfg['experiment']
            layer = int(exp['moe_layers'][0])
            history = rs.read_history(hist)
            if not history:
                continue
            key = {'run': run_root.parent.name if run_root.name == 'run' else run_root.name,
                   'init': init_label(cfg), 'group': group, 'task': task, 'fold': fold, 'gate_seed': gate}
            er = [dict(key, **epoch_row(r, task, layer, float(exp['aux_loss_weight']))) for r in history]
            ref_epoch, fl = flips(hist.parent)
            for r in er:
                r['flip_vs_ref'] = fl.get(r['epoch'])
            epoch0 = hist.parent / 'router_epoch0.json'
            if epoch0.exists():
                e0 = json.loads(epoch0.read_text()).get(str(layer)) or {}
                ho0 = e0.get('holdout') or {}
                er.insert(0, dict(key, epoch=0, holdout_mean_k=ho0.get('mean_k'), holdout_frac_k0=ho0.get('frac_k0'),
                                  holdout_load_cv=ho0.get('load_cv')))
            epochs.extend(er)
            sel = rs.select_epoch(history, min_delta=exp['early_stopping_min_delta'])
            best, last = history[sel - 1], history[-1]
            trained = [r for r in er if r['epoch'] >= 1]
            b, l = trained[sel - 1], trained[-1]
            first = trained[0]
            runs.append(dict(
                key, epochs=len(history), selected_epoch=sel,
                min_val_loss=best['val_task_loss'], last_val_loss=last['val_task_loss'],
                val_rise_after_best=last['val_task_loss'] - best['val_task_loss'],
                gap_at_best=best['val_task_loss'] - best['train_task_loss'],
                min_train_loss=min(r['train_task_loss'] for r in history),
                holdout_at_best=b['holdout_primary'], holdout_max=max(r['holdout_primary'] for r in trained),
                aux_over_task_epoch1=(first['train_weighted_aux_loss'] / first['train_task_loss']
                                      if first.get('train_weighted_aux_loss') is not None else None),
                W_change_total=sum(r['router_W_relative_change'] or 0 for r in trained)
                if any(r.get('router_W_relative_change') is not None for r in trained) else None,
                G_absmax_last=l.get('G_absmax_active'), active_last=l.get('active'),
                w_norm_active_last=l.get('w_norm_active'), w_norm_inactive_last=l.get('w_norm_inactive'),
                rho_median=_med(r.get('rho_median') for r in trained),
                mean_k_last=l.get('holdout_mean_k'), frac_k0_last=l.get('holdout_frac_k0'),
                flip_ref_epoch=ref_epoch, flip_last=l.get('flip_vs_ref'),
                L_div_last=l.get('L_div') if l.get('L_div') is not None else l.get('L_div_est'),
                L_simp_last=l.get('L_simp') if l.get('L_simp') is not None else l.get('L_simp_from_norms'),
                L_div_first=first.get('L_div') if first.get('L_div') is not None else first.get('L_div_est'),
                grad_task_mean=_med(r.get('grad_task') for r in trained),
                grad_div_mean=_med(r.get('grad_div') for r in trained),
                grad_simp_mean=_med(r.get('grad_simp') for r in trained),
                cos_task_div=_med(r.get('cos_task_div') for r in trained),
                cos_task_simp=_med(r.get('cos_task_simp') for r in trained),
                expert_pair_last=l.get('expert_pair_mean'), expert_from_init_last=l.get('expert_from_init')))
    return epochs, runs


def _med(values):
    vals = [v for v in values if v is not None and isinstance(v, (int, float)) and math.isfinite(v)]
    return float(np.median(vals)) if vals else None


GROUP_FIELDS = ['selected_epoch', 'min_val_loss', 'val_rise_after_best', 'gap_at_best', 'min_train_loss',
                'holdout_at_best', 'holdout_max', 'aux_over_task_epoch1', 'W_change_total', 'G_absmax_last',
                'active_last', 'w_norm_active_last', 'w_norm_inactive_last', 'rho_median', 'mean_k_last',
                'frac_k0_last', 'flip_last', 'L_div_first', 'L_div_last', 'L_simp_last', 'grad_task_mean', 'grad_div_mean',
                'grad_simp_mean', 'cos_task_div', 'cos_task_simp', 'expert_pair_last']


def group(runs):
    out = []
    keys = sorted({(r['run'], r['init'], r['group'], r['task']) for r in runs})
    for run, init, grp, task in keys:
        rows = [r for r in runs if (r['run'], r['init'], r['group'], r['task']) == (run, init, grp, task)]
        g = {'run': run, 'init': init, 'group': grp, 'task': task, 'n': len(rows)}
        for f in GROUP_FIELDS:
            vals = [r[f] for r in rows if r.get(f) is not None]
            g[f] = st.mean(vals) if vals else None
        out.append(g)
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(v, nd=3):
    if v is None:
        return '–'
    if isinstance(v, float):
        return f'{v:.{nd}g}' if abs(v) < 1e-2 and v != 0 else f'{v:.{nd}f}'
    return str(v)


def markdown(groups):
    lines = ['# Phân tích log', '',
             '## Học và tổng quát hóa (Việc 3)', '',
             '| Khởi tạo | Nhóm | Task | n | Epoch chọn | Val loss min | Val tăng tới cuối | Val − train tại epoch chọn | Train loss min | Holdout tại epoch chọn ×100 |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        lines.append(f"| {g['init']} | {g['group']} | {g['task']} | {g['n']} | {fmt(g['selected_epoch'], 2)} | "
                     f"{fmt(g['min_val_loss'])} | {fmt(g['val_rise_after_best'])} | {fmt(g['gap_at_best'])} | "
                     f"{fmt(g['min_train_loss'])} | {fmt(None if g['holdout_at_best'] is None else 100 * g['holdout_at_best'], 4)} |")
    lines += ['', '## Router có học không (Việc 3)', '',
              '| Khởi tạo | Nhóm | Task | Σ thay đổi W | max \\|G\\| cuối | ‖w‖ bật / tắt | ρ (trung vị) | mean k | k = 0 | Quyết định đổi so với epoch tham chiếu |',
              '|---|---|---|---:|---:|---|---:|---:|---:|---:|']
    for g in groups:
        lines.append(f"| {g['init']} | {g['group']} | {g['task']} | {fmt(g['W_change_total'])} | {fmt(g['G_absmax_last'])} | "
                     f"{fmt(g['w_norm_active_last'])} / {fmt(g['w_norm_inactive_last'])} | {fmt(g['rho_median'])} | "
                     f"{fmt(g['mean_k_last'])} | {fmt(g['frac_k0_last'])} | {fmt(g['flip_last'])} |")
    lines += ['', '## Loss phụ (Việc 5)', '',
              '| Khởi tạo | Nhóm | Task | aux·α / task (epoch 1) | L_div epoch 1 → cuối | L_simp cuối | ‖∇task‖ | ‖α∇L_div‖ | ‖α∇L_simp‖ | cos(task, div) | cos(task, simp) | Độ tách expert |',
              '|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        lines.append(f"| {g['init']} | {g['group']} | {g['task']} | {fmt(g['aux_over_task_epoch1'])} | {fmt(g['L_div_first'])} → {fmt(g['L_div_last'])} | "
                     f"{fmt(g['L_simp_last'])} | {fmt(g['grad_task_mean'])} | {fmt(g['grad_div_mean'])} | "
                     f"{fmt(g['grad_simp_mean'])} | {fmt(g['cos_task_div'])} | {fmt(g['cos_task_simp'])} | "
                     f"{fmt(g['expert_pair_last'])} |")
    lines += ['', 'Ô "–": log của run đó chưa có đại lượng này (run cũ không ghi L_div, L_simp, gradient từng phần, '
              'độ tách expert và routing epoch 0). Với run cũ, L_simp lấy từ độ dài cột W cuối epoch và L_div ước lượng bằng '
              'aux/α − L_simp, trong đó aux là trung bình trên các bước train của epoch.']
    return '\n'.join(lines) + '\n'


def figures(epochs, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Không có matplotlib: bỏ qua phần vẽ hình.')
        return
    for task in sorted({r['task'] for r in epochs}):
        rows = [r for r in epochs if r['task'] == task and r['epoch'] >= 1]
        labels = sorted({(r['init'], r['group']) for r in rows})
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
        for lab in labels:
            sub = [r for r in rows if (r['init'], r['group']) == lab]
            eps = sorted({r['epoch'] for r in sub})
            for ax, key in zip(axes, ('train_task_loss', 'val_task_loss', 'holdout_primary')):
                ys = [np.mean([r[key] for r in sub if r['epoch'] == e and r.get(key) is not None]) for e in eps]
                ax.plot(eps, ys, marker='o', label=f'{lab[0]} | {lab[1]}')
        for ax, title in zip(axes, ('Train task loss', 'Val task loss (fold)', 'Holdout (thang 0–1)')):
            ax.set_title(f'{task.upper()} — {title}')
            ax.set_xlabel('epoch')
        axes[0].legend(fontsize=7)
        fig.savefig(out / f'fig_loss_{task}.png', dpi=140)
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
        for lab in labels:
            sub = [r for r in epochs if r['task'] == task and (r['init'], r['group']) == lab]
            eps = sorted({r['epoch'] for r in sub})
            for ax, key in zip(axes, ('flip_vs_ref', 'G_absmax_active', 'expert_pair_mean')):
                pts = [(e, np.mean([r[key] for r in sub if r['epoch'] == e and r.get(key) is not None]))
                       for e in eps if any(r.get(key) is not None for r in sub if r['epoch'] == e)]
                if pts:
                    ax.plot(*zip(*pts), marker='o', label=f'{lab[0]} | {lab[1]}')
        for ax, title in zip(axes, ('Quyết định routing đổi so với epoch tham chiếu', 'max |G| (expert bật)',
                                    'Độ tách giữa các expert')):
            ax.set_title(f'{task.upper()} — {title}')
            ax.set_xlabel('epoch')
        axes[0].legend(fontsize=7)
        fig.savefig(out / f'fig_router_{task}.png', dpi=140)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('roots', nargs='+')
    p.add_argument('--out', required=True)
    opt = p.parse_args()
    out = Path(opt.out)
    out.mkdir(parents=True, exist_ok=True)
    epochs, runs = collect(opt.roots)
    groups = group(runs)
    write_csv(out / 'epochs.csv', epochs)
    write_csv(out / 'runs.csv', runs)
    write_csv(out / 'groups.csv', groups)
    (out / 'summary.md').write_text(markdown(groups), encoding='utf-8')
    figures(epochs, out)
    print(f'{len(runs)} lượt train, {len(groups)} nhóm. Đã ghi {out}')


if __name__ == '__main__':
    main()
