"""Khởi tạo nhiều lần (src/restart.py, scripts/select_restarts.py). Chạy trên CPU, không cần Tutel.

Dùng log thật của run gaussian ×1 (results/DynMoE_results_e142a3d9377f) để kiểm luật chọn epoch.
Chạy:  python tests/test_restart.py
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from _common import REPO_ROOT, run_tests
import gate as group_gate
import restart as rs

RUN = REPO_ROOT / 'results' / 'DynMoE_results_e142a3d9377f' / 'run'
CFG = json.loads((RUN / 'run_config.json').read_text())


def test_parse_gate_seeds():
    assert rs.parse_gate_seeds('0-3') == [0, 1, 2, 3]
    assert rs.parse_gate_seeds('5, 1,5,2-3') == [5, 1, 2, 3]
    assert len(rs.parse_gate_seeds('0-31')) == 32


def test_stage_dir_layout():
    p = rs.stage_dir('/r', 'screen', 0, 7, 'rte', 0)
    assert p.as_posix() == '/r/restarts/screen/seed_0/gate_07/rte/fold_01'
    assert 'full_smoke' in rs.stage_dir('/r', 'full_smoke', 0, 1, 'rte', 4).as_posix()


def test_trainer_argv_matches_worker_flags():
    argv = rs.trainer_argv(CFG, 'mrpc', 2, 0, 'out', epochs=3, patience=0, min_epochs=3)
    get = lambda flag: argv[argv.index(flag) + 1]
    exp = CFG['experiment']
    assert get('--num_experts') == str(exp['num_experts']) and get('--max_expert_num') == str(exp['max_expert_num'])
    assert get('--expert_repeat') == '16' and '--random_cluster' in argv and '--adaptive_experts' in argv
    assert get('--num_train_epochs') == '3' and get('--cv_patience') == '0' and get('--cv_min_epochs') == '3'
    assert get('--cv_fold') == '2' and get('--seeds') == '0' and get('--weight_decay') == str(exp['weight_decay'])
    assert '--cv_w_diagnostics' in argv and '--cv_router_no_decay' in argv and '--use_fp16' in argv
    assert '--max_train_steps' not in argv
    env = rs.gate_env(exp, 12)
    assert env['DYNMOE_GATE_INIT_SEED'] == '12' and env['DYNMOE_GATE_INIT'] == 'gaussian'


def test_routing_proxies_match_gate_forward():
    torch.manual_seed(0)
    d, P, n_active = 32, 16, 8
    x = torch.randn(500, d)
    for g in (0, 5):
        os.environ.update({'DYNMOE_GATE_INIT': 'gaussian', 'DYNMOE_GATE_INIT_SCALE': '1.0',
                           'DYNMOE_GATE_INIT_SEED': str(g), 'DYNMOE_GATE_BACKWARD': 'formula',
                           'DYNMOE_GATE_EVAL_K0': 'argmax_weight1'})
        gate = group_gate.GAMoEGate(d, n_active, True, P, True).train()
        m, k = gate(x)
        W = group_gate.init_router_matrix(d, P, 'gaussian', 1.0, g)
        assert torch.equal(W, gate.sim_matrix.detach())
        prox = rs.routing_proxies(x, W, n_active)
        assert abs(prox['mean_k'] - float(k.double().mean())) < 1e-9
        assert abs(prox['frac_k0'] - float((k == 0).double().mean())) < 1e-9
        assert float(m[:, n_active:].sum()) == 0.0
    a = rs.routing_proxies(x, group_gate.init_router_matrix(d, P, 'gaussian', 1.0, 0), n_active)
    b = rs.routing_proxies(x, group_gate.init_router_matrix(d, P, 'gaussian', 1.0, 1), n_active)
    assert a != b                                   # gate seed khác -> routing khác


def test_select_epoch_rule():
    h = [{'epoch': 1, 'val_task_loss': 0.50}, {'epoch': 2, 'val_task_loss': 0.49995},
         {'epoch': 3, 'val_task_loss': 0.40}, {'epoch': 4, 'val_task_loss': 0.30}]
    assert rs.select_epoch(h, min_delta=1e-4) == 4
    assert rs.select_epoch(h, max_epoch=2, min_delta=1e-4) == 1   # cải thiện < min_delta không tính
    assert rs.select_epoch(h, max_epoch=3, min_delta=1e-4) == 3


def test_select_epoch_matches_trainer_on_real_runs():
    md = CFG['experiment']['early_stopping_min_delta']
    n = 0
    for hist in RUN.glob('seed_0/*/fold_*/s0_lr2e-05/history.jsonl'):
        sel = json.loads((hist.parent / 'selection.json').read_text())
        rows = rs.read_history(hist)
        assert rs.select_epoch(rows, min_delta=md) == sel['selected_epoch'], hist
        s = rs.summarize_history(rows, hist.parts[-4], min_delta=md, layer=10)
        assert s['selected_val_task_loss'] == sel['selected_val_task_loss']
        assert s['router']['active'] >= 1
        n += 1
    assert n == 15, n


def test_rank_and_top_k():
    rows = [{'task': 'rte', 'gate_seed': g, 'selected_val_task_loss': v}
            for g, v in [(0, 0.6), (1, 0.5), (2, 0.5), (3, 0.7)]] + \
           [{'task': 'mrpc', 'gate_seed': 4, 'selected_val_task_loss': 0.3}]
    assert [r['gate_seed'] for r in rs.rank(rows[:4])] == [1, 2, 0, 3]
    assert rs.top_k_by_task(rows, 2) == {'mrpc': [4], 'rte': [1, 2]}
    assert abs(rs.primary_score('mrpc', {'accuracy': 0.8, 'f1': 0.9}) - 0.85) < 1e-12


def _fake_result(stage, task, fold, gate, history, epochs):
    s = rs.summarize_history(history, task, max_epoch=epochs, min_delta=1e-4, layer=10)
    return {'status': 'completed', 'stage': stage, 'epochs': epochs, 'config_hash': 'x', 'task': task,
            'fold': fold, 'model_seed': 0, 'gate_seed': gate, **s}


def test_select_restarts_end_to_end():
    """Dựng thư mục giả: baseline thật của RTE + kết quả tầng 1/2 giả, chạy hai lệnh của select_restarts."""
    tmp = Path(tempfile.mkdtemp())
    try:
        shutil.copy(RUN / 'run_config.json', tmp / 'run_config.json')
        for fold in range(1, 6):
            src = RUN / 'seed_0' / 'rte' / f'fold_{fold:02d}' / 's0_lr2e-05'
            dst = tmp / 'seed_0' / 'rte' / f'fold_{fold:02d}' / 's0_lr2e-05'
            dst.mkdir(parents=True)
            shutil.copy(src / 'history.jsonl', dst / 'history.jsonl')
        base1 = rs.read_history(tmp / 'seed_0/rte/fold_01/s0_lr2e-05/history.jsonl')

        def shifted(hist, dv, dh):
            return [dict(r, val_task_loss=r['val_task_loss'] + dv, holdout_accuracy=r['holdout_accuracy'] + dh)
                    for r in hist]
        # Tầng 1: gate 0 tái lập đúng baseline; gate 1 tốt hơn, gate 2 tệ hơn, gate 3 tốt nhất.
        for g, dv in [(0, 0.0), (1, -0.02), (2, +0.05), (3, -0.04)]:
            p = rs.stage_dir(tmp, 'screen', 0, g, 'rte', 0)
            p.mkdir(parents=True)
            (p / 'result.json').write_text(json.dumps(_fake_result('screen', 'rte', 1, g, shifted(base1[:1], dv, 0), 1)))
        script = REPO_ROOT / 'scripts' / 'select_restarts.py'
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        subprocess.run([sys.executable, str(script), 'screen', '--run_dir', str(tmp), '--k', '3'],
                       check=True, capture_output=True, env=env)
        plan = json.loads((tmp / 'restarts' / 'full_plan.json').read_text())
        info = plan['tasks']['rte']
        assert info['top'] == [3, 1, 0] and info['train'] == [3, 1] and info['gate0_source'] == 'baseline'
        assert info['gate0_vs_baseline_epoch1_val_loss_diff'] == 0.0
        # Tầng 2: gate 3 có val loss thấp nhất ở mọi fold nhưng holdout thấp hơn baseline 1 điểm.
        for fold in range(1, 6):
            hist = rs.read_history(tmp / 'seed_0' / 'rte' / f'fold_{fold:02d}' / 's0_lr2e-05' / 'history.jsonl')
            for g, dv, dh in [(3, -0.03, -0.01), (1, -0.01, +0.02)]:
                p = rs.stage_dir(tmp, 'full', 0, g, 'rte', fold - 1)
                p.mkdir(parents=True)
                (p / 'result.json').write_text(json.dumps(_fake_result('full', 'rte', fold, g, shifted(hist, dv, dh), 3)))
        subprocess.run([sys.executable, str(script), 'full', '--run_dir', str(tmp)],
                       check=True, capture_output=True, env=env)
        summ = json.loads((tmp / 'restarts' / 'full_summary.json').read_text())['rte']
        assert summ['folds'] == 5
        assert abs(summ['best_of_k_holdout']['mean'] - (summ['gate0_holdout']['mean'] - 0.01)) < 1e-9
        rows = list(csv.DictReader((tmp / 'restarts' / 'full_per_fold.csv').open(encoding='utf-8')))
        chosen = [r for r in rows if r['chosen'] == 'True']
        assert len(chosen) == 5 and all(r['gate_seed'] == '3' for r in chosen)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    run_tests(dict(globals()))
