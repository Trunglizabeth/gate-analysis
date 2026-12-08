"""So các biến thể (Việc 3–5) với cấu hình gốc, cùng gate seed và cùng giao thức. Chỉ đọc file.

Mốc so sánh ("reference") là cấu hình gốc (α = 0,01, lr chung, router được học) chạy bằng restart_worker
ở cùng tầng: <run_dir>/restarts/<stage>/seed_<s>/gate_<g>/...  Biến thể: <run_dir>/variants/<tên>/<stage>/...

  screen  fold 1, 1 epoch: xếp hạng biến thể theo val task loss của fold (để chọn biến thể đưa vào tầng full).
  full    5 fold: trung bình ± std, chênh lệch theo cặp fold so với reference (p của sign-flip test chính xác),
          thống kê router tại epoch được chọn. --select a,b,c: chọn hyperparameter bằng val loss trung bình của
          fold trong nhóm {reference, a, b, c}; holdout chỉ để báo cáo (Việc 4).

    python scripts/compare_variants.py full --run_dir <run_dir> --select alpha_0,alpha_2e-4,router_lr_1e-3
"""
import argparse
import csv
import itertools
import json
import statistics as st
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

import restart as rs  # noqa: E402

REFERENCE = 'reference'


def load(run_dir, stage, seed, gate):
    """{variant: [result, ...]} gồm reference và mọi biến thể đã chạy ở tầng này với gate seed này."""
    run_dir = Path(run_dir)
    out = {}
    ref = run_dir / 'restarts' / stage / f'seed_{seed}' / f'gate_{gate:02d}'
    out[REFERENCE] = [json.loads(p.read_text()) for p in sorted(ref.glob('*/fold_*/result.json'))]
    for vdir in sorted((run_dir / 'variants').glob('*')):
        base = vdir / stage / f'seed_{seed}' / f'gate_{gate:02d}'
        rows = [json.loads(p.read_text()) for p in sorted(base.glob('*/fold_*/result.json'))]
        if rows:
            out[vdir.name] = rows
    return out


def sign_flip_p(diffs):
    """p hai phía của sign-flip test chính xác cho trung bình chênh lệch theo cặp."""
    diffs = [d for d in diffs if d is not None]
    if not diffs:
        return None
    obs = abs(sum(diffs))
    hits = sum(1 for signs in itertools.product((1, -1), repeat=len(diffs))
               if abs(sum(s * d for s, d in zip(signs, diffs))) >= obs - 1e-15)
    return hits / 2 ** len(diffs)


def describe(rows, task):
    r = [x for x in rows if x['task'] == task]
    if not r:
        return None
    prim = [rs.primary_score(task, x['holdout']) for x in r]
    out = {'n_folds': len(r), 'val_loss': rs.spread(x['selected_val_task_loss'] for x in r),
           'holdout_primary': rs.spread(prim),
           'selected_epoch': rs.spread(x['selected_epoch'] for x in r)}
    if all('holdout2' in x for x in r):
        out['holdout2_primary'] = rs.spread(rs.primary_score(task, x['holdout2']) for x in r)
    routers = [x.get('router') or {} for x in r]
    for key in ('holdout_mean_k', 'holdout_frac_k0', 'rho_median', 'active'):
        vals = [v.get(key) for v in routers if v.get(key) is not None]
        if vals:
            out[key] = st.mean(vals)
    return out


def cmd(opt):
    data = load(opt.run_dir, opt.stage, opt.seed, opt.gate)
    if not data[REFERENCE]:
        print(f'Chưa có reference ở restarts/{opt.stage}/seed_{opt.seed}/gate_{opt.gate:02d}; '
              'so sánh theo cặp sẽ trống.')
    tasks = sorted({x['task'] for rows in data.values() for x in rows})
    rows_out, summary = [], {}
    for task in tasks:
        ref_by_fold = {x['fold']: x for x in data[REFERENCE] if x['task'] == task}
        summary[task] = {}
        for name, rows in data.items():
            d = describe(rows, task)
            if d is None:
                continue
            spec = next((x.get('variant') for x in rows if x['task'] == task), None)
            pairs = [(x, ref_by_fold.get(x['fold'])) for x in rows if x['task'] == task]
            pairs = [(x, y) for x, y in pairs if y is not None]
            if name != REFERENCE and pairs:
                dh = [rs.primary_score(task, x['holdout']) - rs.primary_score(task, y['holdout']) for x, y in pairs]
                dv = [x['selected_val_task_loss'] - y['selected_val_task_loss'] for x, y in pairs]
                d['paired_vs_reference'] = {'n': len(pairs), 'holdout_diff_mean': st.mean(dh),
                                            'holdout_wins': sum(v > 0 for v in dh), 'holdout_p_signflip': sign_flip_p(dh),
                                            'val_loss_diff_mean': st.mean(dv), 'val_loss_p_signflip': sign_flip_p(dv)}
            d['variant'] = spec
            summary[task][name] = d
            pv = d.get('paired_vs_reference') or {}
            rows_out.append({'task': task, 'variant': name, 'n_folds': d['n_folds'],
                             'val_loss_mean': d['val_loss']['mean'], 'val_loss_std': d['val_loss']['std'],
                             'holdout_mean_x100': 100 * d['holdout_primary']['mean'],
                             'holdout_std_x100': None if d['holdout_primary']['std'] is None else 100 * d['holdout_primary']['std'],
                             'holdout2_mean_x100': 100 * d['holdout2_primary']['mean'] if 'holdout2_primary' in d else None,
                             'holdout_diff_vs_ref_x100': None if not pv else 100 * pv['holdout_diff_mean'],
                             'holdout_p_signflip': pv.get('holdout_p_signflip'),
                             'val_loss_diff_vs_ref': pv.get('val_loss_diff_mean'),
                             'mean_k': d.get('holdout_mean_k'), 'frac_k0': d.get('holdout_frac_k0'),
                             'rho_median': d.get('rho_median'), 'active': d.get('active')})
        if opt.select:
            group = [REFERENCE] + [g for g in opt.select.split(',') if g]
            cands = {g: summary[task][g] for g in group if g in summary[task]}
            # So trên cùng tập fold. MNLI: biến thể chỉ chạy fold 1 còn reference có 5 fold, nên lấy tập fold của biến
            # thể chạy nhiều fold nhất; ứng viên thiếu fold trong tập đó (chưa chạy xong) thì chưa được xét.
            folds_of = {g: {x['fold'] for x in data[g] if x['task'] == task} for g in cands}
            others = [folds_of[g] for g in cands if g != REFERENCE]
            common = max(others, key=len) if others else folds_of.get(REFERENCE, set())
            full = {g: describe([x for x in data[g] if x['fold'] in common], task)
                    for g in cands if common and common <= folds_of[g]}
            if not full:
                continue
            best = min(full, key=lambda g: full[g]['val_loss']['mean'])
            summary[task]['_selection'] = {'group': group, 'considered': sorted(full), 'folds': sorted(common),
                                           'not_complete': sorted(set(cands) - set(full)),
                                           'chosen_by_val_loss': best,
                                           'chosen_holdout_primary': full[best]['holdout_primary']['mean'],
                                           'reference_holdout_primary': (full.get(REFERENCE) or {}).get(
                                               'holdout_primary', {}).get('mean')}
    out = Path(opt.run_dir) / 'variants'
    out.mkdir(parents=True, exist_ok=True)
    with (out / f'compare_{opt.stage}.csv').open('w', newline='', encoding='utf-8') as f:
        if rows_out:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
    (out / f'compare_{opt.stage}.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    for r in sorted(rows_out, key=lambda r: (r['task'], r['val_loss_mean'])):
        diff = '' if r['holdout_diff_vs_ref_x100'] is None else \
            f" | Δholdout {r['holdout_diff_vs_ref_x100']:+.2f} (p={r['holdout_p_signflip']:.3f})"
        print(f"{r['task']:<5} {r['variant']:<22} n={r['n_folds']} val loss {r['val_loss_mean']:.4f} "
              f"| holdout {r['holdout_mean_x100']:.2f}{diff}")
    for task in tasks:
        sel = summary[task].get('_selection')
        if sel:
            print(f"{task}: chọn theo val loss -> {sel['chosen_by_val_loss']} (trong {sel['considered']})")
    print('Đã ghi', out / f'compare_{opt.stage}.json')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=rs.STAGES)
    p.add_argument('--run_dir', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--gate', type=int, default=0, help='gate seed dùng chung cho mọi biến thể')
    p.add_argument('--select', default='', help='nhóm biến thể dùng để chọn hyperparameter, cách nhau bởi dấu phẩy')
    cmd(p.parse_args())


if __name__ == '__main__':
    main()
