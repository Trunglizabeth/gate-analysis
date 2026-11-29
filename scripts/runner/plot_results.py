
"""Mỗi task một hình; mỗi seed một đường trung bình các fold kèm vùng ±1 std (n-1) giữa các fold."""
import json, os, sys, warnings
from pathlib import Path

# Phải ghi đè trước import: matplotlib đọc MPLBACKEND ngay khi nạp module.
os.environ['MPLBACKEND'] = 'Agg'
# matplotlib 3.9 gọi các API cũ của pyparsing >= 3.3; chỉ là cảnh báo, không để chúng lấp log.
warnings.filterwarnings('ignore', category=DeprecationWarning, module=r'(matplotlib|pyparsing)')
import numpy as np
import matplotlib
matplotlib.use('Agg')  # không cần màn hình/GUI; chỉ ghi file PNG
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
plots = root / 'plots'
plots.mkdir(exist_ok=True)
SCALE = 100.0
TASK_METRICS = {'mrpc': ['accuracy', 'f1'], 'cola': ['matthews_correlation'], 'rte': ['accuracy'],
                'mnli': ['accuracy']}
SHORT = {'accuracy': 'Acc', 'f1': 'F1', 'matthews_correlation': 'MCC'}
STYLES = ['-', '--']


def seed_number(path):
    return int(path.name.split('_', 1)[1])


def load_seed(seed_dir, task):
    """Trả về danh sách fold: {'history': [...], 'best_epoch': int | None}."""
    folds = []
    for fold in sorted((seed_dir / task).glob('fold_*')):
        candidates = sorted(fold.glob('s*/history.jsonl'))
        if not candidates:
            continue
        history = [json.loads(s) for s in candidates[0].read_text().splitlines() if s.strip()]
        if not history:
            continue
        result = fold / 'result.json'
        best_epoch = json.loads(result.read_text())['best_epoch'] if result.exists() else None
        folds.append({'history': history, 'best_epoch': best_epoch})
    return folds


def stack(folds, getter):
    """Ma trận (fold, epoch); NaN ở epoch mà fold chưa chạy tới hoặc thiếu cột."""
    width = max(len(f['history']) for f in folds)
    out = np.full((len(folds), width), np.nan)
    for i, f in enumerate(folds):
        for j, row in enumerate(f['history']):
            value = getter(row)
            if value is not None:
                out[i, j] = value
    return out


def mean_std(matrix):
    """Trung bình và sample std (chia n-1) theo fold; std = 0 khi chỉ có một fold."""
    count = np.sum(~np.isnan(matrix), axis=0)
    mean = np.full(matrix.shape[1], np.nan)
    std = np.zeros(matrix.shape[1])
    for j in range(matrix.shape[1]):
        column = matrix[:, j][~np.isnan(matrix[:, j])]
        if len(column):
            mean[j] = column.mean()
        if len(column) > 1:
            std[j] = column.std(ddof=1)
    return mean, std, count


def band(ax, x, matrix, color, label, linestyle='-'):
    mean, std, count = mean_std(matrix)
    keep = count > 0
    if not keep.any():
        return False
    x = np.asarray(x, dtype=float)[keep]
    mean, std = mean[keep], std[keep]
    ax.plot(x, mean, color=color, linestyle=linestyle, marker='o', markersize=3, linewidth=1.6, label=label)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
    return True


def active_experts(row):
    value = row.get('active_experts')
    return sum(value.values()) if value else None


for task in TASK_METRICS:   # task không có dữ liệu được bỏ qua ngay bên dưới
    seeds = []
    for seed_dir in sorted(root.glob('seed_*'), key=seed_number):
        folds = load_seed(seed_dir, task)
        if folds:
            seeds.append((seed_number(seed_dir), folds))
    if not seeds:
        continue
    metrics = TASK_METRICS[task]
    max_epoch = max(len(f['history']) for _, folds in seeds for f in folds)
    epochs = np.arange(1, max_epoch + 1)
    fig, axes = plt.subplots(2, 4, figsize=(22, 9.5), constrained_layout=True)
    ax_train, ax_val, ax_fold_score, ax_holdout = axes[0]
    ax_experts, ax_w, ax_time, ax_best = axes[1]
    bar_width = 0.8 / len(seeds)
    for index, (seed, folds) in enumerate(seeds):
        color = f'C{index % 10}'
        label = f'seed {seed} ({len(folds)} fold)'
        local = epochs[:max(len(f['history']) for f in folds)]
        band(ax_train, local, stack(folds, lambda r: r.get('train_task_loss')), color, label)
        band(ax_val, local, stack(folds, lambda r: r.get('val_task_loss')), color, label)
        band(ax_experts, local, stack(folds, active_experts), color, label)
        band(ax_w, local, stack(folds, lambda r: r.get('router_W_relative_change')), color, label)
        # Thời gian: trục hoành là số phút cộng dồn trung bình các fold.
        minutes = np.nancumsum(stack(folds, lambda r: r.get('epoch_seconds')), axis=1) / 60
        minutes[np.isnan(stack(folds, lambda r: r.get('epoch_seconds')))] = np.nan
        band(ax_time, mean_std(minutes)[0], stack(folds, lambda r: r.get('val_task_loss')), color, label)
        offset = (index - (len(seeds) - 1) / 2) * 0.12  # lệch nhẹ để chấm của các seed không đè nhau
        for m, metric in enumerate(metrics):
            style = STYLES[m % len(STYLES)]
            suffix = f' {SHORT[metric]}' if len(metrics) > 1 else ''
            for ax, key in [(ax_fold_score, metric), (ax_holdout, 'holdout_' + metric)]:
                band(ax, local, stack(folds, lambda r, key=key: None if r.get(key) is None else r[key] * SCALE),
                     color, f'seed {seed}{suffix}', style)
                # Chấm best epoch của từng fold (best epoch chọn theo fold validation).
                points = [(f['best_epoch'], f['history'][f['best_epoch'] - 1].get(key)) for f in folds
                          if f['best_epoch'] is not None and f['best_epoch'] <= len(f['history'])]
                points = [(e, v * SCALE) for e, v in points if v is not None]
                if points:
                    ax.scatter([e + offset for e, _ in points], [v for _, v in points], s=46, color=color,
                               marker='*' if m == 0 else 'D', edgecolors='black', linewidths=0.6, zorder=3)
        best = [f['best_epoch'] for f in folds if f['best_epoch'] is not None]
        if best:
            counts = np.bincount(best, minlength=max_epoch + 1)[1:max_epoch + 1]
            ax_best.bar(epochs + (index - (len(seeds) - 1) / 2) * bar_width, counts, width=bar_width,
                        color=color, label=f'seed {seed} ({len(best)} fold)')
    score_name = ' / '.join(SHORT[m] for m in metrics)
    note = ' (Acc nét liền, F1 nét đứt)' if len(metrics) > 1 else ''
    titles = [
        (ax_train, 'Train task loss', 'Epoch', 'Loss'),
        (ax_val, 'Fold-validation task loss', 'Epoch', 'Loss'),
        (ax_fold_score, f'Fold-validation {score_name} x100{note}\nchấm = best epoch của từng fold', 'Epoch', 'Điểm x100'),
        (ax_holdout, f'Holdout {score_name} x100{note}\nchấm = điểm holdout tại best epoch', 'Epoch', 'Điểm x100'),
        (ax_experts, 'Số expert đang bật', 'Epoch', 'Số expert'),
        (ax_w, 'Router W: thay đổi tương đối', 'Epoch', 'Thay đổi tương đối'),
        (ax_time, 'Fold-validation loss theo thời gian', 'Phút epoch cộng dồn (trung bình fold)', 'Loss'),
        (ax_best, 'Phân bố best epoch', 'Best epoch', 'Số fold'),
    ]
    for ax, title, xlabel, ylabel in titles:
        ax.set_title(title, fontsize=11); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.grid(alpha=.25)
        if ax is not ax_time:
            ax.set_xticks(epochs)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=8)
        else:
            ax.text(0.5, 0.5, 'chưa có dữ liệu', ha='center', va='center', transform=ax.transAxes)
    ax_best.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.suptitle(f'{task.upper()} | đường = trung bình các fold của một seed, vùng tô = ±1 std giữa các fold (n-1)',
                 fontsize=13)
    out = plots / f'{task}_convergence.png'
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(out)
