"""Tổng hợp các tầng khởi tạo nhiều lần và chọn ứng viên. Chỉ đọc file, không cần GPU.

  screen  Đọc tầng 1 (fold 1, mỗi gate seed), xếp hạng theo val task loss của fold, ghi full_plan.json với
          top K mỗi task. Gate seed 0 luôn là mốc so sánh ở tầng 2: nếu run_dir đã có baseline đủ 5 fold
          (seed_<s>/<task>/fold_<k>) thì dùng lại log đó, nếu không thì gate 0 được thêm vào danh sách train.
          Kiểm tra tái lập: epoch 1 của gate 0 phải khớp epoch 1 của baseline (khi có baseline).
  full    Đọc tầng 2 + baseline, với mỗi (task, fold) chọn gate seed có val loss của fold nhỏ nhất, báo
          holdout của lượt được chọn, so với gate 0 và với phân bố của các ứng viên.

    python scripts/select_restarts.py screen --run_dir <run_dir> --k 3 --screen0 <thư mục tầng 0>
    python scripts/select_restarts.py full   --run_dir <run_dir>
(<run_dir> là thư mục chứa run_config.json; baseline = <run_dir>/seed_<s>/<task>/fold_<k>.)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

import restart as rs  # noqa: E402


def load_results(run_dir, stage, seed):
    root = Path(run_dir) / 'restarts' / stage / f'seed_{seed}'
    return [json.loads(p.read_text()) for p in sorted(root.glob('gate_*/*/fold_*/result.json'))]


def baseline_summary(run_dir, seed, task, fold, lr, max_epoch, min_delta, layer):
    run = Path(run_dir) / f'seed_{seed}' / task / f'fold_{fold:02d}' / f's{seed}_lr{lr}'
    hist = run / 'history.jsonl'
    if not hist.exists():
        return None
    s = rs.summarize_history(rs.read_history(hist), task, max_epoch=max_epoch, min_delta=min_delta, layer=layer)
    return {'task': task, 'fold': fold, 'gate_seed': 0, 'model_seed': seed, 'source': 'baseline', **s}


def spearman(a, b):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float('nan')


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def flat(r):
    out = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
    for k in ('fold_val', 'holdout'):
        for m, v in (r.get(k) or {}).items():
            out[f'{k}_{m}'] = v
    for m, v in (r.get('router') or {}).items():
        out[f'router_{m}'] = v
    return out


def cmd_screen(opt, cfg):
    exp = cfg['experiment']
    rows = [r for r in load_results(opt.run_dir, 'screen', opt.seed) if r['fold'] == 1]
    if not rows:
        raise SystemExit('Chưa có kết quả tầng 1.')
    proxies = {}
    if opt.screen0:
        for task in rs.TASK_METRICS:
            p = Path(opt.screen0) / f'screen0_{task}.csv'
            if p.exists():
                for r in csv.DictReader(p.open(encoding='utf-8')):
                    proxies[(task, int(r['gate_seed']))] = {k: float(v) for k, v in r.items()
                                                            if k not in ('task', 'gate_seed')}
    table = []
    for r in rows:
        row = flat(r)
        row.update({f'init_{k}': v for k, v in proxies.get((r['task'], r['gate_seed']), {}).items()})
        table.append(row)
    out_dir = Path(opt.run_dir) / 'restarts'
    write_csv(out_dir / 'screen_summary.csv', sorted(table, key=lambda r: (r['task'], r['selected_val_task_loss'])))

    plan = {'version': rs.RESTART_VERSION, 'k': opt.k, 'model_seed': opt.seed,
            'ranking_key': 'selected_val_task_loss (fold 1, tầng 1)', 'tasks': {}}
    lr, layer = exp['learning_rate'], int(exp['moe_layers'][0])
    for task in sorted({r['task'] for r in rows}):
        sub = rs.rank([r for r in rows if r['task'] == task])
        top = [r['gate_seed'] for r in sub[:opt.k]]
        vals = [r['selected_val_task_loss'] for r in sub]
        base_ok = opt.reuse_baseline and all(
            baseline_summary(opt.run_dir, opt.seed, task, f, lr, None, exp['early_stopping_min_delta'], layer)
            for f in range(1, exp['n_splits'] + 1))
        train = [g for g in top if not (g == 0 and base_ok)]
        if not base_ok and 0 not in train:
            train.append(0)               # mốc so sánh: gate 0 cùng giao thức tầng 2
        info = {'n_gate_seeds': len(sub), 'top': top, 'train': train,
                'gate0_source': 'baseline' if base_ok else 'full',
                'val_loss': rs.spread(vals),
                'holdout_primary': rs.spread(rs.primary_score(task, r['holdout']) for r in sub)}
        # Kiểm tra tái lập: gate 0 epoch 1 so với baseline epoch 1 (cùng model seed, cùng cấu hình).
        g0 = next((r for r in sub if r['gate_seed'] == 0), None)
        base = baseline_summary(opt.run_dir, opt.seed, task, 1, lr, 1, exp['early_stopping_min_delta'], layer)
        if g0 and base:
            info['gate0_vs_baseline_epoch1_val_loss_diff'] = g0['val_task_loss_by_epoch'][0] - base['val_task_loss_by_epoch'][0]
        for key in ('mean_k', 'frac_k0', 'load_cv', 'max_abs_cos_active'):
            pairs = [(proxies[(task, r['gate_seed'])][key], r['selected_val_task_loss'])
                     for r in sub if (task, r['gate_seed']) in proxies]
            if len(pairs) > 2:
                info.setdefault('spearman_init_proxy_vs_val_loss', {})[key] = spearman(*zip(*pairs))
        plan['tasks'][task] = info
        d = info.get('gate0_vs_baseline_epoch1_val_loss_diff')
        print(f"{task}: {len(sub)} gate seed | val loss {info['val_loss']['min']:.4f}–{info['val_loss']['max']:.4f} "
              f"| top {top} | gate0 − baseline (epoch 1) = {'n/a' if d is None else f'{d:+.2e}'}")
    (out_dir / 'full_plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print('Đã ghi', out_dir / 'full_plan.json')


def k_for(spec, task, default):
    # spec: None (lấy cả info['top']), '3' (mọi task), hoặc 'cola=2,mrpc=2,mnli=1' (task không nêu: lấy cả).
    if not spec:
        return default
    if '=' not in spec:
        return int(spec)
    pairs = dict(item.split('=') for item in spec.split(',') if item)
    return int(pairs[task]) if task in pairs else default


def cmd_full(opt, cfg):
    exp = cfg['experiment']
    plan = json.loads((Path(opt.run_dir) / 'restarts' / 'full_plan.json').read_text())
    results = load_results(opt.run_dir, 'full', opt.seed)
    epochs = max((r['epochs'] for r in results), default=3)
    lr, layer, md = exp['learning_rate'], int(exp['moe_layers'][0]), exp['early_stopping_min_delta']
    per_fold, summary = [], {}
    for task, info in plan['tasks'].items():
        # Chỉ lấy đúng K gate đã train ở tầng 2 (notebook cắt info['top'][:K] theo task).
        top = info['top'][:k_for(opt.k, task, len(info['top']))]
        chosen_scores, gate0_scores, cand_means = [], [], []
        for fold in range(1, exp['n_splits'] + 1):
            cands = [dict(r, source='full') for r in results if r['task'] == task and r['fold'] == fold]
            if not any(c['gate_seed'] == 0 for c in cands):
                # Baseline Cell 13 (10 epoch, dừng sớm) có lịch lr khác tầng 2 (3 epoch) nên notebook tắt nhánh này.
                base = (baseline_summary(opt.run_dir, opt.seed, task, fold, lr, epochs, md, layer)
                        if opt.reuse_baseline else None)
                if base is not None:
                    cands.append(base)   # gate 0 từ baseline, cắt về cùng số epoch với tầng 2
            gate0 = next((c for c in cands if c['gate_seed'] == 0), None)
            missing = [g for g in set(top) | {0} if g not in {c['gate_seed'] for c in cands}]
            if missing:
                print(f'{task} fold {fold}: thiếu gate seed {missing}, bỏ qua fold này.')
                continue
            pool = [c for c in cands if c['gate_seed'] in top]
            best = rs.best_of(pool)
            for c in cands:
                per_fold.append({**flat(c), 'in_top_k': c['gate_seed'] in top,
                                 'chosen': c is best, 'primary_holdout': rs.primary_score(task, c['holdout'])})
            chosen_scores.append(rs.primary_score(task, best['holdout']))
            cand_means.append(sum(rs.primary_score(task, c['holdout']) for c in pool) / len(pool))
            gate0_scores.append(rs.primary_score(task, gate0['holdout']))
        if chosen_scores:
            summary[task] = {'folds': len(chosen_scores), 'epochs_cap': epochs, 'top_k': top,
                             'best_of_k_holdout': rs.spread(chosen_scores),
                             'mean_over_top_k_holdout': rs.spread(cand_means),
                             'gate0_holdout': rs.spread(gate0_scores) if gate0_scores else None,
                             'note': 'top K chọn trên fold 1; fold 2–5 dùng lại phần val của fold 1 trong train'}
            g0 = summary[task]['gate0_holdout']
            g0_text = 'n/a' if not g0 else '{:.2f}'.format(100 * g0['mean'])
            print(f"{task}: best-of-{len(top)} {100 * summary[task]['best_of_k_holdout']['mean']:.2f} | "
                  f"trung bình top K {100 * summary[task]['mean_over_top_k_holdout']['mean']:.2f} | "
                  f"gate 0 {g0_text}")
    out = Path(opt.run_dir) / 'restarts'
    write_csv(out / 'full_per_fold.csv', per_fold)
    (out / 'full_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Đã ghi', out / 'full_summary.json')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('screen', 'full'):
        s = sub.add_parser(name)
        s.add_argument('--run_dir', required=True)
        s.add_argument('--seed', type=int, default=0)
        if name == 'screen':
            s.add_argument('--k', type=int, default=3)
            s.add_argument('--screen0', default=None)
        else:
            s.add_argument('--k', default=None,
                           help="K gate đã train ở tầng 2: '2' hoặc 'cola=2,mrpc=2,rte=2,mnli=1'; mặc định cả top")
        s.add_argument('--no_reuse_baseline', dest='reuse_baseline', action='store_false',
                       help='không lấy log baseline Cell 13 thay cho gate 0')
    opt = p.parse_args()
    cfg = json.loads((Path(opt.run_dir) / 'run_config.json').read_text())
    (cmd_screen if opt.cmd == 'screen' else cmd_full)(opt, cfg)


if __name__ == '__main__':
    main()
