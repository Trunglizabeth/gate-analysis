"""Runner trong scripts/runner/ (trainer, worker) và notebook runner. Chạy trên CPU, không cần GPU/transformers.

  * Trainer mới chỉ khác bản đã chạy e142a3d9377f ở các chỗ đã định (MNLI), nên MRPC/CoLA/RTE chạy như cũ.
  * fold_worker và restart_worker chạy thật với một trainer giả có cùng giao diện (parse_args, main) và ghi
    history.jsonl đúng định dạng: kiểm tra cờ truyền cho trainer (MNLI: 3 epoch, holdout phụ), result.json,
    gate seed, rồi chạy select_restarts trên kết quả đó.
  * Notebook runner không còn mã nhúng; mọi file nó đọc đều có trong repo.

Chạy:  python tests/test_runner.py
"""
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from _common import REPO_ROOT, run_tests

RUNNER = REPO_ROOT / 'scripts' / 'runner'
OLD = REPO_ROOT / 'results' / 'DynMoE_results_e142a3d9377f' / 'runner_scripts'
ENV = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')

FAKE_TRAINER = r'''
"""Trainer giả: cùng giao diện với dynmoe_cv_train (parse_args, main). Ghi history theo đúng định dạng."""
import argparse, json, math, os, sys
from pathlib import Path

METRICS = {'mrpc': ['accuracy', 'f1'], 'cola': ['matthews_correlation'], 'rte': ['accuracy'], 'mnli': ['accuracy']}


def parse_args():
    p = argparse.ArgumentParser()
    for name in ['task_name', 'output_dir', 'cv_holdout_split', 'cv_holdout2_split', 'model_name_or_path',
                 'cv_data_root', 'cache_dir']:
        p.add_argument('--' + name, default=None)
    for name in ['num_train_epochs', 'cv_patience', 'cv_min_epochs', 'cv_fold', 'max_train_steps']:
        p.add_argument('--' + name, type=int, default=None)
    p.add_argument('--learning_rates', type=float, nargs='+')
    p.add_argument('--weight_decay', type=float)
    p.add_argument('--cv_min_delta', type=float, default=1e-4)
    p.add_argument('--use_fp16', action='store_true')
    p.add_argument('--to_MoE', action='store_true')
    p.add_argument('--save_model', action='store_true')
    args, _ = p.parse_known_args()
    args.argv = list(sys.argv)
    return args


def main(args, seed=0, lr=3e-5):
    out = Path(args.output_dir) / f's{seed}_lr{lr}'
    out.mkdir(parents=True, exist_ok=True)
    gate_seed = int(os.environ['DYNMOE_GATE_INIT_SEED'])
    (out / 'argv.json').write_text(json.dumps({'argv': args.argv, 'gate_seed': gate_seed,
                                               'env_aux': os.environ.get('DYNMOE_AUX_COMPONENTS')}))
    metrics = METRICS[args.task_name]
    n_ho = int(os.environ['FAKE_HOLDOUT_N'])
    n_ho2 = int(os.environ.get('FAKE_HOLDOUT2_N', '0'))
    epochs = 1 if args.max_train_steps else args.num_train_epochs
    best, best_epoch, best_metrics, rows = math.inf, None, None, []
    for e in range(1, epochs + 1):
        val = 0.6 - 0.05 * e + 0.08 * max(0, e - 2) + 0.001 * gate_seed    # đáy ở epoch 2
        score = {m: 0.7 + 0.01 * e - 0.001 * gate_seed for m in metrics}
        row = {'epoch': e, 'optimizer_step': 10 * e, 'train_examples_seen': 100,
               'train_task_loss': 0.7 - 0.1 * e, 'val_task_loss': val, **score,
               'fold_val_selection_score': sum(score.values()) / len(score),
               'holdout_split': args.cv_holdout_split, 'holdout_examples': n_ho,
               'holdout_task_loss': val + 0.01, **{'holdout_' + m: v - 0.02 for m, v in score.items()},
               'router': {'10': {'params': {'active': [1] * 9 + [0] * 7, 'w_norm': [1.0] * 16, 'G': [0.0] * 16},
                                 'holdout': {'mean_k': 4.0, 'frac_k0': 0.0},
                                 'grad': {'rho_median': 0.02}}} if args.to_MoE else {},
               'epoch_seconds': 1.0, 'peak_vram_gib': 1.0}
        if args.cv_holdout2_split:
            row.update({'holdout2_split': args.cv_holdout2_split, 'holdout2_examples': n_ho2,
                        'holdout2_task_loss': val + 0.02, **{'holdout2_' + m: v - 0.03 for m, v in score.items()}})
        rows.append(row)
        if val < best - args.cv_min_delta:
            best, best_epoch, best_metrics = val, e, score
            (out / 'selection.json').write_text(json.dumps({
                'selected_epoch': e, 'selected_val_task_loss': val, 'selected_metrics': score,
                'selection_protocol': 'validation_loss_min_delta', 'checkpoint_estimated_bytes': 1,
                'checkpoint': None}))
    (out / 'history.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (out / 'router_init.json').write_text(json.dumps({
        'gate_init': os.environ['DYNMOE_GATE_INIT'] if args.to_MoE else 'dense',
        'gate_init_scale': float(os.environ['DYNMOE_GATE_INIT_SCALE']),
        'model_seed': seed, 'training_rng_reset_to_model_seed': True}))
    (out / 'done').write_text(json.dumps(best_metrics))
    return best_metrics, sum(best_metrics.values()) / len(best_metrics)
'''


def _setup(tmp):
    lang = tmp / 'Language'
    lang.mkdir()
    (lang / 'dynmoe_cv_train.py').write_text(FAKE_TRAINER, encoding='utf-8')
    cfg = json.loads((REPO_ROOT / 'configs' / 'glue4_mnli25k_gaussian_x1.json').read_text(encoding='utf-8'))
    exp = {k: v for k, v in cfg['experiment'].items() if k != 'seeds'}
    run = tmp / 'runs' / 'bs32_k5_test'
    run.mkdir(parents=True)
    data = {'mnli': {'holdout': {'split': 'validation_matched', 'num_examples': 9815},
                     'holdout2': {'split': 'validation_mismatched', 'num_examples': 9832}},
            'rte': {'holdout': {'split': 'validation', 'num_examples': 277}}}
    config = {'experiment': exp, 'execution': cfg['execution'], 'data': data,
              'paths': {'language': str(lang), 'model_snapshot': 'bert', 'prepared_data': str(tmp / 'data'),
                        'cache': str(tmp / 'cache')}}
    (run / 'run_config.json').write_text(json.dumps(config, indent=2))
    return run / 'run_config.json'


def _run(args, env):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, env=env, encoding='utf-8')
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def _flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def test_trainer_only_changes_planned_spots():
    old = (OLD / 'dynmoe_cv_train.py').read_text(encoding='utf-8').splitlines()
    new = (RUNNER / 'dynmoe_cv_train.py').read_text(encoding='utf-8').splitlines()
    removed = [l for l in difflib.ndiff(old, new) if l.startswith('- ')]
    allowed = ("assert len(set(part['label'])) == 2", "raw_datasets = DatasetDict({'train': sub_train",
               'eval_dataset = processed_datasets["validation_matched"', 'if args.task_name == "mnli":',
               "for part in (sub_train, sub_val, sub_holdout):",
               # Việc 3–5: nhánh dense / đóng băng router bọc quanh hai dòng cũ (thụt lề thêm một mức).
               'from router_logging import RouterMonitor', '_cv_reset_training_rng(model, seed, output_dir)',
               'router_monitor = RouterMonitor(model, args.moe_layers', 'capture_examples=args.cv_router_capture)',
               "'active_experts': _cv_active_experts(model, args.moe_layers),")
    assert len(removed) == 10, removed
    for line in removed:
        assert any(a in line for a in allowed), line


def test_runner_copies_are_otherwise_verbatim():
    # prepare/plot đổi có chủ đích; plot_trend_smoke giữ nguyên byte.
    assert (RUNNER / 'plot_trend_smoke.py').read_bytes() == (OLD / 'plot_trend_smoke.py').read_bytes()
    old = (OLD / 'plot_results.py').read_text(encoding='utf-8').splitlines()
    new = (RUNNER / 'plot_results.py').read_text(encoding='utf-8').splitlines()
    assert len([l for l in difflib.ndiff(old, new) if l.startswith('- ')]) == 2


def test_fold_worker_mnli_and_rte():
    tmp = Path(tempfile.mkdtemp())
    try:
        cfg = _setup(tmp)
        env = dict(ENV, FAKE_HOLDOUT_N='9815', FAKE_HOLDOUT2_N='9832')
        _run([RUNNER / 'fold_worker.py', '--config', cfg, '--task', 'mnli', '--fold', 0, '--seed', 0], env)
        base = cfg.parent / 'seed_0' / 'mnli' / 'fold_01'
        res = json.loads((base / 'result.json').read_text())
        argv = json.loads(next(base.glob('s0_lr*/argv.json')).read_text())['argv']
        assert _flag(argv, '--num_train_epochs') == '3' and _flag(argv, '--cv_patience') == '0'
        assert _flag(argv, '--cv_min_epochs') == '3' and _flag(argv, '--cv_holdout2_split') == 'validation_mismatched'
        assert _flag(argv, '--cv_holdout_split') == 'validation_matched'
        assert res['epochs_completed'] == 3 and res['best_epoch'] == 2
        assert set(res['holdout_best']) == {'accuracy'} and set(res['holdout2_best']) == {'accuracy'}
        assert res['holdout2_split'] == 'validation_mismatched' and res['holdout2_examples'] == 9832
        # RTE giữ cấu hình chung: 10 epoch, patience 2, min 5, không có holdout phụ.
        env = dict(ENV, FAKE_HOLDOUT_N='277')
        _run([RUNNER / 'fold_worker.py', '--config', cfg, '--task', 'rte', '--fold', 1, '--seed', 0], env)
        base = cfg.parent / 'seed_0' / 'rte' / 'fold_02'
        argv = json.loads(next(base.glob('s0_lr*/argv.json')).read_text())['argv']
        assert _flag(argv, '--num_train_epochs') == '10' and _flag(argv, '--cv_patience') == '2'
        assert _flag(argv, '--cv_min_epochs') == '5' and '--cv_holdout2_split' not in argv
        res = json.loads((base / 'result.json').read_text())
        assert 'holdout2_best' not in res and res['holdout_examples'] == 277
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_restart_worker_and_selection_mnli():
    tmp = Path(tempfile.mkdtemp())
    try:
        cfg = _setup(tmp)
        env = dict(ENV, FAKE_HOLDOUT_N='9815', FAKE_HOLDOUT2_N='9832')
        out = _run([REPO_ROOT / 'scripts' / 'restart_worker.py', '--config', cfg, '--task', 'mnli', '--fold', 0,
                    '--stage', 'screen', '--gate_seeds', '0-3'], env)
        assert out.count('RESTART_FINISHED') == 4
        root = cfg.parent / 'restarts' / 'screen' / 'seed_0'
        for g in range(4):
            res = json.loads((root / f'gate_{g:02d}' / 'mnli' / 'fold_01' / 'result.json').read_text())
            argv = json.loads(next((root / f'gate_{g:02d}' / 'mnli' / 'fold_01').glob('s0_lr*/argv.json')).read_text())
            assert argv['gate_seed'] == g == res['gate_seed']
            assert _flag(argv['argv'], '--num_train_epochs') == '1'
            assert _flag(argv['argv'], '--cv_holdout2_split') == 'validation_mismatched'
            assert set(res['holdout2']) == {'accuracy'} and res['trainer_sha256']
        # Chạy lại: bỏ qua lượt đã xong.
        assert _run([REPO_ROOT / 'scripts' / 'restart_worker.py', '--config', cfg, '--task', 'mnli', '--fold', 0,
                     '--stage', 'screen', '--gate_seeds', '0-3'], env).count('SKIP_COMPLETED') == 4
        sel = REPO_ROOT / 'scripts' / 'select_restarts.py'
        _run([sel, 'screen', '--run_dir', cfg.parent, '--k', 2], env)
        plan = json.loads((cfg.parent / 'restarts' / 'full_plan.json').read_text())['tasks']['mnli']
        # Val loss tăng theo gate seed trong trainer giả -> top 2 = [0, 1]; không có baseline nên gate 0 được train.
        assert plan['top'] == [0, 1] and plan['train'] == [0, 1] and plan['gate0_source'] == 'full'
        for fold in range(5):
            _run([REPO_ROOT / 'scripts' / 'restart_worker.py', '--config', cfg, '--task', 'mnli', '--fold', fold,
                  '--stage', 'full', '--gate_seeds', '0,1'], env)
        _run([sel, 'full', '--run_dir', cfg.parent], env)
        summ = json.loads((cfg.parent / 'restarts' / 'full_summary.json').read_text())['mnli']
        assert summ['folds'] == 5 and summ['gate0_holdout']['n'] == 5
        assert abs(summ['best_of_k_holdout']['mean'] - summ['gate0_holdout']['mean']) < 1e-12   # gate 0 tốt nhất
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_runner_notebook_reads_repo_files():
    nb = json.loads((REPO_ROOT / 'notebooks' / '2026-11-29_group-gate_runner.ipynb').read_text(encoding='utf-8'))
    text = '\n'.join(''.join(c['source']) for c in nb['cells'])
    for marker in ["_SOURCE = r'''", "GROUP_SOURCES['gate.py'] = r'''", 'def build_group_trainer', "EXP = {\n"]:
        assert marker not in text, marker
    for rel in ['scripts/runner/prepare_assets.py', 'scripts/runner/dynmoe_cv_train.py', 'scripts/runner/fold_worker.py',
                'scripts/runner/plot_results.py', 'scripts/runner/plot_trend_smoke.py', 'src/gate.py', 'src/losses.py',
                'src/router_logging.py', 'configs/glue4_mnli25k_gaussian_x1.json']:
        assert (REPO_ROOT / rel).exists(), rel
    for name in ['prepare_assets.py', 'dynmoe_cv_train.py', 'fold_worker.py', 'plot_results.py', 'plot_trend_smoke.py']:
        assert f"RUNNER / '{name}'" in text, name
    for script in ['audit_model.py', 'screen_inits.py', 'restart_worker.py', 'select_restarts.py']:
        assert f"'{script}'" in text, script
    assert all(not c.get('outputs') for c in nb['cells'] if c['cell_type'] == 'code')


def test_configs_consistent():
    cfg = json.loads((REPO_ROOT / 'configs' / 'glue4_mnli25k_gaussian_x1.json').read_text(encoding='utf-8'))
    old = json.loads((REPO_ROOT / 'configs' / 'glue3_gaussian_x1_e142.json').read_text(encoding='utf-8'))
    run = json.loads((REPO_ROOT / 'results' / 'DynMoE_results_e142a3d9377f' / 'run' / 'run_config.json').read_text())
    assert {k: v for k, v in old['experiment'].items() if k != 'seeds'} == run['experiment']
    exp = cfg['experiment']
    assert exp['tasks'] == ['mrpc', 'cola', 'rte', 'mnli'] and exp['train_subsample'] == {'mnli': 25000}
    assert exp['holdout_split']['mnli'] == 'validation_matched'
    assert exp['holdout2_split'] == {'mnli': 'validation_mismatched'}
    # Ngoài các khóa thêm cho MNLI, mọi giá trị giống run e142a3d9377f.
    added = {'holdout2_split', 'train_subsample', 'subsample_seed', 'task_overrides', 'log_router_epoch0'}
    for k, v in run['experiment'].items():
        if k not in ('tasks', 'holdout_split'):
            assert exp[k] == v, k
    assert set(exp) - set(run['experiment']) - {'seeds'} == added


if __name__ == '__main__':
    run_tests(dict(globals()))
