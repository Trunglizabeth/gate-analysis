"""So hai giao thức báo cáo trên cùng các run đã có, không cần train thêm.

Giao thức của nhóm: chọn epoch theo val loss của fold (dữ liệu train), báo metric holdout tại epoch đó.
Kiểu code DynMoE (search_glue_no_trainer.py:798-848, 937-951): chấm trên GLUE validation sau mỗi
epoch, giữ giá trị lớn nhất qua các epoch, rồi chọn lr theo chính giá trị đó. Tập dùng để chọn cũng là tập
được báo cáo. Với CoLA/RTE, holdout của nhóm chính là GLUE validation nên "max holdout qua các epoch"
là đúng con số mà code DynMoE sẽ báo cho lượt đó (một lr, một seed).

Chạy:  python scripts/protocol_gap.py results/DynMoE_results_*/run --out results/tables/protocol_gap.csv
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

METRICS = {'mrpc': ['accuracy', 'f1'], 'cola': ['matthews_correlation'], 'rte': ['accuracy'], 'mnli': ['accuracy']}


def label(run_dir):
    exp = json.loads((run_dir / 'run_config.json').read_text())['experiment']
    scale = exp.get('gate_init_scale')
    return f"{exp['gate_init']} ×{scale:g}" if scale is not None else exp['gate_init']


def fold_rows(run_dir):
    for hist in sorted(run_dir.glob('seed_*/*/fold_*/s*_lr*/history.jsonl')):
        task = hist.parts[-4]
        sel_path = hist.parent / 'selection.json'
        rows = [json.loads(line) for line in hist.read_text().splitlines()]
        if sel_path.exists():
            best = json.loads(sel_path.read_text())['selected_epoch']
        else:   # run cũ chọn theo metric fold val
            best = max(rows, key=lambda r: r['fold_val_selection_score'])['epoch']
        sel = rows[best - 1]
        # Code DynMoE giữ epoch có trung bình các metric lớn nhất (MRPC: (acc + f1)/2), cùng một epoch.
        top = max(rows, key=lambda r: st.mean(r['holdout_' + m] for m in METRICS[task]))
        for m in METRICS[task]:
            hk = 'holdout_' + m
            yield {'task': task, 'fold': hist.parts[-3], 'metric': m,
                   'group_protocol': 100 * sel[hk],
                   'dynmoe_style_max': 100 * top[hk],
                   'selected_epoch': best,
                   'argmax_epoch': top['epoch']}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--out')
    a = p.parse_args()
    out = []
    for run in map(Path, a.runs):
        rows = list(fold_rows(run))
        name = label(run)
        for task in METRICS:
            for m in METRICS[task]:
                r = [x for x in rows if x['task'] == task and x['metric'] == m]
                if not r:
                    continue
                g = [x['group_protocol'] for x in r]
                d = [x['dynmoe_style_max'] for x in r]
                gap = [y - x for x, y in zip(g, d)]
                out.append({'run': run.parent.name, 'init': name, 'task': task, 'metric': m, 'n_folds': len(r),
                            'group_mean': st.mean(g), 'dynmoe_style_mean': st.mean(d),
                            'gap_mean': st.mean(gap), 'gap_max': max(gap),
                            'same_epoch_folds': sum(x['selected_epoch'] == x['argmax_epoch'] for x in r)})
    for row in out:
        print(f"{row['init']:<16} {row['task']:<5} {row['metric']:<21} nhóm {row['group_mean']:6.2f}  "
              f"kiểu DynMoE {row['dynmoe_style_mean']:6.2f}  chênh +{row['gap_mean']:.2f} "
              f"(max +{row['gap_max']:.2f}, trùng epoch {row['same_epoch_folds']}/{row['n_folds']})")
    if a.out:
        with open(a.out, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print('Đã ghi', a.out)


if __name__ == '__main__':
    main()
