"""So sánh cặp theo fold giữa các RUN_ID và vẽ động học router (||w_e||, rho, k_bar, val loss).

Chạy từ thư mục gốc repo:
    python scripts/compare_runs.py
    python scripts/compare_runs.py --baseline 331a9201ee7c --runs 331a9201ee7c fa0cfe529765 e142a3d9377f 467e2004a17a

Đầu ra:
    results/tables/paired_vs_<baseline>.csv      bảng so sánh cặp (mean diff, std diff, thắng/n, p)
    results/tables/curves_by_epoch.csv           số liệu theo epoch dùng để vẽ
    results/figures/paired_folds_<score>.png/pdf điểm từng fold, nối các cấu hình cùng fold
    results/figures/router_dynamics_<task>.png/pdf  ||w_e||, rho, k_bar, val loss theo epoch
Chỉ cần numpy, pandas, matplotlib. Dùng set_paper_style / figsize / COLORS của src/plot_style.py.
"""
import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from plot_style import COLORS, figsize, set_paper_style  # noqa: E402

RESULTS = ROOT / 'results'
DEFAULT_RUNS = ['331a9201ee7c', 'fa0cfe529765', 'e142a3d9377f', '467e2004a17a']
DEFAULT_BASELINE = '331a9201ee7c'
TASK_METRICS = {'mrpc': ['accuracy', 'f1'], 'cola': ['matthews_correlation'], 'rte': ['accuracy']}
SHORT = {'accuracy': 'acc', 'f1': 'F1', 'matthews_correlation': 'MCC'}
TASK_TITLE = {'mrpc': 'MRPC', 'cola': 'CoLA', 'rte': 'RTE'}


def run_dir(run_id):
    return RESULTS / f'DynMoE_results_{run_id}' / 'run'


def run_label(run_id):
    cfg = json.load(open(run_dir(run_id) / 'run_config.json'))['experiment']
    return f"{cfg['gate_init']} ×{cfg['gate_init_scale']:g}"


# ---------- 1. So sánh cặp theo fold ----------
def sign_flip_p(d, max_exact=16, n_mc=20000, seed=0):
    """p hai phía của kiểm định hoán vị dấu (không giả định phân phối, hợp với n nhỏ)."""
    d = np.asarray(d, float)
    n = len(d)
    obs = abs(d.mean())
    if n <= max_exact:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(n_mc, n))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= obs - 1e-12))


def load_folds(run_ids, labels):
    frames = []
    for rid in run_ids:
        df = pd.read_csv(run_dir(rid) / 'fold_results.csv')
        df['run'] = labels[rid]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def check_same_splits(run_ids):
    """Cùng seed/task/fold phải có cùng chia dữ liệu thì ghép cặp mới có nghĩa."""
    sig = {}
    for rid in run_ids:
        for p in glob.glob(str(run_dir(rid) / 'seed_*' / '*' / 'fold_*' / '*' / 'split.json')):
            key = '/'.join(Path(p).parts[-5:-2])
            sig.setdefault(key, set()).add(hashlib.md5(open(p, 'rb').read()).hexdigest())
    bad = [k for k, v in sig.items() if len(v) > 1]
    if bad:
        print(f'[CẢNH BÁO] {len(bad)} fold có split.json khác nhau giữa các run, ví dụ {bad[:3]}. '
              'Ghép cặp có thể không hợp lệ.')
    elif sig:
        print(f'Kiểm tra split: {len(sig)} fold, cùng chia dữ liệu ở mọi run.')
    else:
        print('Không tìm thấy split.json để kiểm tra.')


def paired_table(df, labels, baseline):
    base = labels[baseline]
    rows = []
    for task, metrics in TASK_METRICS.items():
        for metric in metrics:
            for score in ('best', 'last'):
                col = f'holdout_{score}_{metric}_x100'
                sub = df[df.task == task][['run', 'seed', 'fold', col]].dropna()
                if sub.empty:
                    continue
                piv = sub.pivot_table(index=['seed', 'fold'], columns='run', values=col)
                if base not in piv:
                    continue
                for other in piv.columns:
                    if other == base:
                        continue
                    pair = piv[[other, base]].dropna()
                    d = (pair[other] - pair[base]).to_numpy()
                    if len(d) < 2:
                        continue
                    rows.append({
                        'task': task, 'metric': metric, 'score': score, 'variant': other, 'baseline': base,
                        'n_pairs': len(d), 'mean_base': pair[base].mean(), 'mean_variant': pair[other].mean(),
                        'mean_diff': d.mean(), 'std_diff': d.std(ddof=1),
                        'se_diff': d.std(ddof=1) / np.sqrt(len(d)),
                        'wins': int((d > 0).sum()), 'p_signflip': sign_flip_p(d),
                    })
    return pd.DataFrame(rows)


def plot_paired_folds(df, labels, run_ids, score):
    """Mỗi fold một đường nối các cấu hình; vạch đậm là trung bình."""
    cols = [(t, m) for t, ms in TASK_METRICS.items() for m in ms if m != 'f1']
    fig, axes = plt.subplots(1, len(cols), figsize=figsize(1.0, 0.42), sharex=True)
    names = [labels[r] for r in run_ids]
    for ax, (task, metric) in zip(np.atleast_1d(axes), cols):
        col = f'holdout_{score}_{metric}_x100'
        piv = (df[df.task == task].pivot_table(index=['seed', 'fold'], columns='run', values=col)
               .reindex(columns=names).dropna())
        x = np.arange(len(names))
        for _, r in piv.iterrows():
            ax.plot(x, r.values, color='0.7', lw=0.7, marker='o', ms=2.5, zorder=1)
        ax.plot(x, piv.mean().values, color=COLORS[1], lw=1.8, marker='D', ms=4, zorder=3, label='trung bình')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=35, ha='right')
        ax.set_title(f'{TASK_TITLE[task]} {SHORT[metric]} ({score})', fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel('điểm test ($\\times 100$)')
    np.atleast_1d(axes)[0].legend(loc='best')
    fig.tight_layout()
    return fig


# ---------- 2. Động học router theo epoch ----------
def load_curves(run_ids, labels):
    recs = []
    for rid in run_ids:
        pat = str(run_dir(rid) / 'seed_*' / '*' / 'fold_*' / '*' / 'history.jsonl')
        for p in sorted(glob.glob(pat)):
            parts = Path(p).parts
            seed, task, fold = parts[-5], parts[-4], parts[-3]
            for line in open(p):
                h = json.loads(line)
                r = next(iter(h['router'].values()), None)  # chỉ có một router (layer 10)
                if r is None:
                    continue
                active = np.array(r['params']['active'], bool)
                w = np.array(r['params']['w_norm'])
                rec = {'run': labels[rid], 'seed': seed, 'task': task, 'fold': fold, 'epoch': h['epoch'],
                       'w_norm_active_mean': w[active].mean() if active.any() else np.nan,
                       'w_norm_all_mean': w.mean(),
                       'n_active': int(active.sum()),
                       'rho_median': (r.get('grad') or {}).get('rho_median'),
                       'k_train': (r.get('train') or {}).get('mean_k'),
                       'k_val': (r.get('val') or {}).get('mean_k'),
                       'val_task_loss': h.get('val_task_loss'),
                       'router_W_relative_change': h.get('router_W_relative_change')}
                recs.append(rec)
    return pd.DataFrame(recs)


def plot_dynamics(cur, task, names):
    panels = [('w_norm_active_mean', r'$\Vert w_e\Vert$ (TB các expert active)', False),
              ('rho_median', r'$\rho = \Vert\nabla_{task}\Vert / \Vert\alpha\nabla_{aux}\Vert$ (median)', True),
              ('k_train', r'$\bar k$ (train)', False),
              ('val_task_loss', 'val task loss', False)]
    fig, axes = plt.subplots(2, 2, figsize=figsize(1.0, 0.85), sharex=True)
    sub = cur[cur.task == task]
    for ax, (col, ylabel, logy) in zip(axes.ravel(), panels):
        for i, name in enumerate(names):
            g = sub[sub.run == name].groupby('epoch')[col]
            m, lo, hi = g.mean(), g.min(), g.max()
            ax.plot(m.index, m.values, color=COLORS[i % len(COLORS)], marker='o', label=name)
            ax.fill_between(m.index, lo.values, hi.values, color=COLORS[i % len(COLORS)], alpha=0.15, lw=0)
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale('log')
    for ax in axes[-1]:
        ax.set_xlabel('epoch')
    axes[0, 0].legend(loc='best')
    fig.suptitle(f'{TASK_TITLE[task]}: trung bình các fold, vùng mờ = min-max', fontsize=9)
    fig.tight_layout()
    return fig


def save(fig, stem):
    out = RESULTS / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{stem}.{ext}', dpi=200)
    plt.close(fig)
    print('đã lưu', out / f'{stem}.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=DEFAULT_RUNS, help='danh sách RUN_ID, theo thứ tự muốn hiển thị')
    ap.add_argument('--baseline', default=DEFAULT_BASELINE)
    args = ap.parse_args()
    run_ids = args.runs
    assert args.baseline in run_ids, 'baseline phải nằm trong --runs'
    labels = {r: run_label(r) for r in run_ids}
    print('Các cấu hình:', labels)
    set_paper_style()
    (RESULTS / 'tables').mkdir(parents=True, exist_ok=True)

    check_same_splits(run_ids)
    df = load_folds(run_ids, labels)
    tab = paired_table(df, labels, args.baseline)
    tab_path = RESULTS / 'tables' / f'paired_vs_{args.baseline}.csv'
    tab.to_csv(tab_path, index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20, 'display.float_format', '{:.2f}'.format):
        print(f'\nHiệu (variant - baseline={labels[args.baseline]}), ghép cặp theo (seed, fold):')
        print(tab[['task', 'metric', 'score', 'variant', 'n_pairs', 'mean_diff', 'std_diff',
                   'wins', 'p_signflip']].to_string(index=False))
    print('đã lưu', tab_path)

    names = [labels[r] for r in run_ids]
    for score in ('best', 'last'):
        save(plot_paired_folds(df, labels, run_ids, score), f'paired_folds_{score}')

    cur = load_curves(run_ids, labels)
    cur.to_csv(RESULTS / 'tables' / 'curves_by_epoch.csv', index=False)
    for task in TASK_METRICS:
        if (cur.task == task).any():
            save(plot_dynamics(cur, task, names), f'router_dynamics_{task}')


if __name__ == '__main__':
    main()
