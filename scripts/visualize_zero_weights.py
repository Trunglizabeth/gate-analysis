"""Trọng số nào bằng 0 với token nào? (đọc router_tokens_layer*_epoch*.npz do RouterMonitor lưu)

Định nghĩa: token n gán cho expert e trọng số m_{n,e}/k_n. Trọng số bằng 0 khi m_{n,e} = 0,
tức expert e đang trong pool (a_e = 1) nhưng bị tắt với token n. Lý do tắt chia hai loại:
  - cos(x, w_e) <= 0 (token ngược hướng expert)
  - cos > 0 nhưng sigma(s) <= sigma(G_e) (chưa vượt ngưỡng)
Các token được lưu là 64 mẫu đầu của tập holdout (test) ở mỗi epoch, nên cùng một tập câu cho mọi fold.

Chạy từ thư mục gốc repo:
    python scripts/visualize_zero_weights.py
    python scripts/visualize_zero_weights.py --task mrpc --epoch best --tokenizer bert-large-cased
    python scripts/visualize_zero_weights.py --tokenizer D:\\duong\\toi\\bert-large-cased   (thư mục có vocab)
Nếu không nạp được tokenizer, script vẫn chạy nhưng nhãn token là id (101 = [CLS], 102 = [SEP]).

Đầu ra (results/figures, results/tables):
  zero_weight_example_<run>.png        ma trận token x expert của một câu (xám = trọng số 0)
  zero_weight_token_expert_<run>.png   tỉ lệ trọng số 0 theo (token thường gặp) x expert
  zero_weight_by_expert.png            mỗi expert tắt bao nhiêu % token, tách theo lý do, so các cấu hình
  zero_weight_by_class.png             tỉ lệ trọng số 0 theo loại token (đặc biệt/dấu câu/subword/từ)
  zero_weight_token_expert_<run>.csv   số liệu chi tiết từng token
"""
import argparse
import glob
import json
import re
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
SPECIAL = {'[CLS]', '[SEP]', '[PAD]'}
CLASSES = ['đặc biệt', 'dấu câu', 'subword', 'từ']


def run_dir(rid):
    return RESULTS / f'DynMoE_results_{rid}' / 'run'


def run_label(rid):
    c = json.load(open(run_dir(rid) / 'run_config.json'))['experiment']
    return f"{c['gate_init']} ×{c['gate_init_scale']:g}"


def slug(label):
    return re.sub(r'[^a-z0-9]+', '_', label.lower().replace('×', 'x')).strip('_')


def make_decoder(name):
    """Trả về hàm ids -> list token. Rơi về id nếu không có tokenizer."""
    if name:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(name)
            print(f'Đã nạp tokenizer: {name}')
            return lambda ids: tok.convert_ids_to_tokens([int(i) for i in ids])
        except Exception as e:  # noqa: BLE001
            print(f'[CẢNH BÁO] Không nạp được tokenizer "{name}" ({type(e).__name__}); dùng id token thay cho chữ.')
    fallback = {0: '[PAD]', 101: '[CLS]', 102: '[SEP]'}
    return lambda ids: [fallback.get(int(i), str(int(i))) for i in ids]


def token_class(t):
    if t in SPECIAL:
        return 'đặc biệt'
    if t.startswith('##'):
        return 'subword'
    if t.isdigit() and len(t) > 1:  # id số khi không có tokenizer: coi là từ
        return 'từ'
    if not any(ch.isalnum() for ch in t):
        return 'dấu câu'
    return 'từ'


def find_capture(fold_dir, layer, epoch_rule):
    files = sorted(glob.glob(str(fold_dir / 's*_lr*' / f'router_tokens_layer{layer}_epoch*.npz')))
    if not files:
        return None
    by_ep = {int(re.search(r'epoch(\d+)', f).group(1)): f for f in files}
    if epoch_rule == 'last':
        return by_ep[max(by_ep)], max(by_ep)
    if epoch_rule == 'best':
        sel = glob.glob(str(fold_dir / 's*_lr*' / 'selection.json'))
        ep = json.load(open(sel[0]))['selected_epoch'] if sel else max(by_ep)
    else:
        ep = int(epoch_rule)
    return (by_ep[ep], ep) if ep in by_ep else None


def load_run(rid, task, seeds, layer, epoch_rule):
    """Gom (id token, m, s, a) của mọi token hợp lệ ở mọi fold."""
    recs = []
    for seed in seeds:
        for fold_dir in sorted((run_dir(rid) / f'seed_{seed}' / task).glob('fold_*')):
            hit = find_capture(fold_dir, layer, epoch_rule)
            if hit is None:
                continue
            path, ep = hit
            with np.load(path) as d:
                valid = (d['attention_mask'] == 1) & (d['k'] >= 0)
                recs.append({'seed': seed, 'fold': fold_dir.name, 'epoch': ep, 'path': path,
                             'ids': d['input_ids'][valid], 'm': d['m'][valid].astype(np.int8),
                             's': d['s'][valid].astype(np.float32), 'k': d['k'][valid],
                             'a': d['a'].astype(np.int8), 'thr': d['threshold'].astype(np.float32),
                             'valid': valid, 'full_ids': d['input_ids'], 'full_m': d['m'], 'full_k': d['k'],
                             'labels': d['labels']})
    return recs


def aggregate(recs, P=16):
    """Đếm theo token id và theo expert: số lần tắt, số lần expert có trong pool, lý do tắt."""
    tok = {}
    exp_off = np.zeros(P); exp_act = np.zeros(P); exp_neg = np.zeros(P)
    for r in recs:
        a = r['a'][None, :]
        off = (1 - r['m']) * a                       # (N, P) trọng số bằng 0, trong pool
        neg = off * (r['s'] <= 0)
        exp_off += off.sum(0); exp_act += a.repeat(len(off), 0).sum(0); exp_neg += neg.sum(0)
        for tid in np.unique(r['ids']):
            sel = r['ids'] == tid
            t = tok.setdefault(int(tid), {'n': 0, 'k': 0.0, 'off': np.zeros(P), 'act': np.zeros(P)})
            t['n'] += int(sel.sum()); t['k'] += float(r['k'][sel].sum())
            t['off'] += off[sel].sum(0); t['act'] += a.repeat(int(sel.sum()), 0).sum(0)
    return tok, exp_off, exp_act, exp_neg


def token_table(tok, decode, P=16):
    ids = sorted(tok)
    names = decode(ids)
    rows = []
    for tid, name in zip(ids, names):
        t = tok[tid]
        zf = np.where(t['act'] > 0, t['off'] / np.maximum(t['act'], 1), np.nan)
        row = {'token_id': tid, 'token': name, 'class': token_class(name), 'count': t['n'], 'mean_k': t['k'] / t['n'],
               'zero_frac_mean': np.nansum(t['off']) / max(t['act'].sum(), 1)}
        row.update({f'zero_e{e:02d}': zf[e] for e in range(P)})
        rows.append(row)
    return pd.DataFrame(rows).sort_values('count', ascending=False).reset_index(drop=True)


# ---------------- hình ----------------
def fig_example(rec, decode, example, label):
    ex = example
    valid = rec['valid'][ex]
    ids = rec['full_ids'][ex][valid]
    m = rec['full_m'][ex][valid].astype(float)
    k = rec['full_k'][ex][valid]
    act = np.where(rec['a'] == 1)[0]
    W = m[:, act] / np.maximum(k, 1)[:, None]
    toks = decode(ids)
    n = len(toks)
    fig, ax = plt.subplots(figsize=(figsize(1.0)[0] * 0.8, max(2.5, 0.16 * n + 1.0)))
    img = np.ma.masked_where(m[:, act] == 0, W)
    cmap = plt.get_cmap('Blues').copy(); cmap.set_bad('0.88')
    im = ax.imshow(img, aspect='auto', cmap=cmap, vmin=0, vmax=max(W.max(), 1e-6), interpolation='nearest')
    ax.set_xticks(range(len(act))); ax.set_xticklabels([str(e) for e in act])
    ax.set_yticks(range(n)); ax.set_yticklabels([f'{t}  (k={kk})' for t, kk in zip(toks, k)], fontsize=6)
    ax.set_xlabel('expert'); ax.grid(False)
    ax.set_title(f'{label}, fold {rec["fold"][-2:]}, epoch {rec["epoch"]}, mẫu {ex} (xám = trọng số 0)', fontsize=8)
    fig.colorbar(im, ax=ax, label=r'trọng số $m_e/k$', fraction=0.04, pad=0.02)
    fig.tight_layout()
    return fig


def fig_token_expert(df, label, top, min_count, P=16):
    d = df[(df['count'] >= min_count) & (df['class'] != 'đặc biệt') | df['token'].isin(['[CLS]', '[SEP]'])]
    d = d[d['token'] != '[PAD]'].head(top)
    cols = [f'zero_e{e:02d}' for e in range(P)]
    M = d[cols].to_numpy(float)
    keep = ~np.all(np.isnan(M), axis=0)
    fig, ax = plt.subplots(figsize=(figsize(1.0)[0] * 0.9, max(2.5, 0.17 * len(d) + 1.0)))
    cmap = plt.get_cmap('viridis').copy(); cmap.set_bad('0.9')
    im = ax.imshow(np.ma.masked_invalid(M[:, keep]), aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    ax.set_xticks(range(keep.sum())); ax.set_xticklabels([str(e) for e in np.where(keep)[0]])
    ax.set_yticks(range(len(d))); ax.set_yticklabels([f'{t} (n={c})' for t, c in zip(d['token'], d['count'])], fontsize=6)
    ax.set_xlabel('expert'); ax.grid(False)
    ax.set_title(f'{label}: tỉ lệ trọng số 0 theo token và expert', fontsize=8)
    fig.colorbar(im, ax=ax, label='tỉ lệ trọng số 0', fraction=0.04, pad=0.02)
    fig.tight_layout()
    return fig


def fig_by_expert(stats, P=16):
    labels = list(stats)
    fig, axes = plt.subplots(2, 2, figsize=figsize(1.0, 0.8), sharex=True, sharey=True)
    for ax, lab in zip(axes.ravel(), labels):
        off, act, neg = stats[lab]
        frac = np.where(act > 0, off / np.maximum(act, 1), np.nan)
        fneg = np.where(act > 0, neg / np.maximum(act, 1), np.nan)
        x = np.arange(P)
        ax.bar(x, fneg, color=COLORS[0], label=r'tắt vì $\cos \leq 0$')
        ax.bar(x, frac - fneg, bottom=fneg, color=COLORS[1], label=r'tắt vì $\sigma(s) \leq \sigma(G)$')
        ax.set_title(lab, fontsize=8)
        ax.set_xticks(x[::2])
    for ax in axes[-1]:
        ax.set_xlabel('expert')
    for ax in axes[:, 0]:
        ax.set_ylabel('tỉ lệ token có trọng số 0')
    axes[0, 0].set_xlim(-0.6, max(int(np.max(np.where(act > 0)[0])) for _, act, _ in stats.values()) + 0.6)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def fig_by_class(tables):
    labels = list(tables)
    fig, ax = plt.subplots(figsize=figsize(0.9, 0.55))
    w = 0.8 / len(labels)
    for i, lab in enumerate(labels):
        df = tables[lab]
        vals = []
        for c in CLASSES:
            s = df[df['class'] == c]
            vals.append(np.average(s['zero_frac_mean'], weights=s['count']) if len(s) else np.nan)
        ax.bar(np.arange(len(CLASSES)) + i * w, vals, w, label=lab, color=COLORS[i % len(COLORS)])
    ax.set_xticks(np.arange(len(CLASSES)) + w * (len(labels) - 1) / 2); ax.set_xticklabels(CLASSES)
    ax.set_ylabel('tỉ lệ trọng số 0 (TB theo token)'); ax.legend()
    fig.tight_layout()
    return fig


def save(fig, stem):
    out = RESULTS / 'figures'; out.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{stem}.{ext}', dpi=200)
    plt.close(fig)
    print('đã lưu', out / f'{stem}.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    ap.add_argument('--task', default='mrpc', choices=['mrpc', 'cola', 'rte'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--layer', type=int, default=10)
    ap.add_argument('--epoch', default='last', help="'last', 'best' (epoch chọn theo val loss) hoặc số epoch")
    ap.add_argument('--tokenizer', default='bert-large-cased', help="tên HF hoặc thư mục chứa vocab; '' để dùng id")
    ap.add_argument('--example', type=int, default=0, help='chỉ số câu cho hình ma trận token x expert')
    ap.add_argument('--fold', default='fold_01', help='fold dùng cho hình một câu')
    ap.add_argument('--top', type=int, default=30, help='số token thường gặp nhất trong hình token x expert')
    ap.add_argument('--min-count', type=int, default=20)
    args = ap.parse_args()

    set_paper_style()
    (RESULTS / 'tables').mkdir(parents=True, exist_ok=True)
    decode = make_decoder(args.tokenizer)
    stats, tables = {}, {}
    for rid in args.runs:
        lab = run_label(rid)
        recs = load_run(rid, args.task, args.seeds, args.layer, args.epoch)
        if not recs:
            print(f'[BỎ QUA] {lab}: không có file router_tokens cho {args.task}, epoch={args.epoch}')
            continue
        eps = sorted({r['epoch'] for r in recs})
        print(f'{lab}: {len(recs)} fold, epoch dùng = {eps}, {sum(len(r["ids"]) for r in recs)} token')
        tok, off, act, neg = aggregate(recs)
        stats[lab] = (off, act, neg)
        df = token_table(tok, decode)
        tables[lab] = df
        df.to_csv(RESULTS / 'tables' / f'zero_weight_token_expert_{slug(lab)}.csv', index=False)
        save(fig_token_expert(df, lab, args.top, args.min_count), f'zero_weight_token_expert_{slug(lab)}')
        rec = next((r for r in recs if r['fold'] == args.fold), recs[0])
        save(fig_example(rec, decode, args.example, lab), f'zero_weight_example_{slug(lab)}')

    if stats:
        save(fig_by_expert(stats), 'zero_weight_by_expert')
        save(fig_by_class(tables), 'zero_weight_by_class')
        lab0 = next(iter(tables))
        print(f'\n{lab0}: tỉ lệ trọng số 0 trung bình = {tables[lab0]["zero_frac_mean"].mean():.2f}; '
              'chi tiết từng token trong results/tables/zero_weight_token_expert_*.csv')


if __name__ == '__main__':
    main()
