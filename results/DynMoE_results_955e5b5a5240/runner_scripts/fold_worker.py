
"""One process = one fresh model/optimizer for one (seed, task, fold). Incomplete runs restart from epoch 1."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--task', choices=['mrpc', 'cola', 'rte'], required=True)
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    # smoke: 8 bước để thử đường chạy. trend: tập con nhiều epoch để xem xu hướng loss (Cell 12b). full: kết quả thật.
    p.add_argument('--mode', choices=['smoke', 'trend', 'full'], default='full')
    options = p.parse_args()
    cfg_path = Path(options.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    exp = cfg['experiment']
    seed = options.seed
    assert seed >= 0
    assert exp['batch_size'] == 32 and exp['gradient_accumulation_steps'] == 1
    assert options.task in exp['tasks'] and 0 <= options.fold < exp['n_splits']
    holdout_split = exp['holdout_split'][options.task]
    holdout_info = cfg['data'][options.task]['holdout']
    assert holdout_info['split'] == holdout_split
    trend = cfg['execution']['trend_smoke']
    # Số mẫu holdout mong đợi trong history: đủ bộ, trừ chế độ trend dùng tập con.
    expected_holdout = (min(trend['holdout_examples'], holdout_info['num_examples'])
                        if options.mode == 'trend' else holdout_info['num_examples'])
    # runs/<RUN_ID>/seed_<s>/<task>/fold_<k>/ ; smoke nằm riêng trong runs/<RUN_ID>/smoke/...
    root = cfg_path.parent
    if options.mode != 'full':
        root = root / ('smoke' if options.mode == 'smoke' else 'smoke_trend')
    base = root / f'seed_{seed}' / options.task / f'fold_{options.fold + 1:02d}'
    base.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    success = base / 'result.json'
    if success.exists():
        existing = json.loads(success.read_text())
        assert existing['config_hash'] == config_hash
        assert existing['model_seed'] == seed
        print('SKIP_COMPLETED', base)
        return
    # Seed của bản vá khởi tạo router: gán TRƯỚC khi dựng model, cùng giá trị với model_seed.
    os.environ['DYNMOE_GATE_INIT_SEED'] = str(seed)
    language = Path(cfg['paths']['language'])
    sys.path.insert(0, str(language))
    # Windows: import torch TRƯỚC datasets/pyarrow. pyarrow mang msvcp140.dll cũ; nếu nạp trước,
    # c10.dll của torch lỗi WinError 1114. Trên Linux/Colab dòng này vô hại.
    import torch  # noqa: F401
    import dynmoe_cv_train as train
    argv = [
        'dynmoe_cv_train.py', '--task_name', options.task,
        '--model_name_or_path', cfg['paths']['model_snapshot'],
        '--to_MoE', '--gate_type', 'gated_multi_gate', '--adaptive_experts',
        '--num_experts', str(exp['num_experts']), '--max_expert_num', str(exp['max_expert_num']),
        '--expert_repeat', str(exp['expert_repeat']), '--random_cluster',
        '--moe_layers', *map(str, exp['moe_layers']),
        '--seeds', str(seed), '--learning_rates', str(exp['learning_rate']),
        '--aux_loss_weight', str(exp['aux_loss_weight']),
        '--per_device_train_batch_size', '32',
        '--per_device_eval_batch_size', str(exp['eval_batch_size']),
        '--gradient_accumulation_steps', '1', '--max_length', str(exp['max_length']),
        '--num_train_epochs', str(exp['epochs']), '--use_fp16',
        '--cv_data_root', cfg['paths']['prepared_data'], '--cv_fold', str(options.fold),
        '--cv_holdout_split', holdout_split,
        '--cv_patience', str(exp['early_stopping_patience']),
        '--cv_min_delta', str(exp['early_stopping_min_delta']),
        '--cache_dir', cfg['paths']['cache'], '--output_dir', str(base),
    ]
    if exp['log_router_weights']:
        argv.append('--cv_w_diagnostics')
    if options.mode == 'smoke':
        argv += ['--max_train_steps', str(cfg['execution']['smoke_steps'])]
    elif options.mode == 'trend':
        # argparse lấy giá trị cuối: ghi đè số epoch; không đặt max_train_steps, không lưu checkpoint.
        argv += ['--num_train_epochs', str(trend['epochs']),
                 '--cv_trend_train', str(trend['train_examples']), '--cv_trend_val', str(trend['val_examples']),
                 '--cv_trend_holdout', str(trend['holdout_examples']), '--cv_trend_seed', str(trend['subsample_seed'])]
    elif exp['save_best_model']:
        argv.append('--save_model')
    sys.argv = argv
    args = train.parse_args()
    args.with_tracking = True
    run = base / f"s{seed}_lr{exp['learning_rate']}"
    # Chưa có result.json => train lại từ epoch 1: xóa mọi file ghi nối/đánh dấu của lần chạy dở.
    for name in ['history.jsonl', 'train.log', 'best_epoch.json', 'done']:
        (run / name).unlink(missing_ok=True)
    started = time.perf_counter()
    atomic_json(base / 'status.json', {'status': 'running', 'mode': options.mode, 'model_seed': seed})
    try:
        best, score = train.main(args, seed, exp['learning_rate'])
        history = [json.loads(line) for line in (run / 'history.jsonl').read_text().splitlines()]
        assert history and all(row['train_examples_seen'] > 0 for row in history)
        assert [row['epoch'] for row in history] == list(range(1, len(history) + 1))
        metric_names = ['accuracy', 'f1'] if options.task == 'mrpc' else [
            'matthews_correlation' if options.task == 'cola' else 'accuracy']
        # Mọi epoch phải có đủ cột holdout, đúng split và đúng số mẫu.
        holdout_columns = ['holdout_task_loss'] + ['holdout_' + key for key in metric_names]
        for row in history:
            for column in holdout_columns:
                value = row.get(column)
                assert isinstance(value, (int, float)) and math.isfinite(value), \
                    f"history thiếu cột {column} ở epoch {row['epoch']}."
            assert row['holdout_split'] == holdout_split
            assert row['holdout_examples'] == expected_holdout
        # Best epoch: CHỈ theo fold validation (điểm chọn của script gốc); epoch sớm nhất nếu bằng điểm.
        scores = [row['fold_val_selection_score'] for row in history]
        best_epoch = scores.index(max(scores)) + 1
        best_info = json.loads((run / 'best_epoch.json').read_text())
        assert best_info['best_epoch'] == best_epoch, 'Best epoch của trainer khác history.'
        best_row, last_row = history[best_epoch - 1], history[-1]
        assert all(best_row[key] == best[key] for key in metric_names)
        record = {
            'status': 'completed', 'mode': options.mode, 'config_hash': config_hash,
            'task': options.task, 'fold': options.fold + 1,
            'model_seed': seed, 'gate_init_seed': seed,
            'epochs_completed': len(history),
            'selection': exp['selection'], 'best_epoch': best_epoch,
            'fold_val_best': {key: best_row[key] for key in metric_names},
            'fold_val_last': {key: last_row[key] for key in metric_names},
            # Cùng một dòng history => với MRPC, Acc và F1 lấy tại cùng một epoch.
            'holdout_split': holdout_split, 'holdout_examples': expected_holdout,
            'holdout_best': {key: best_row['holdout_' + key] for key in metric_names},
            'holdout_last': {key: last_row['holdout_' + key] for key in metric_names},
            'total_epoch_seconds': sum(r['epoch_seconds'] for r in history),
            'wall_seconds_this_process': time.perf_counter() - started,
            'peak_vram_gib': max(r['peak_vram_gib'] for r in history),
            'run_directory': str(run),
        }
        if options.mode == 'full' and exp['early_stopping_patience'] == 0:
            assert len(history) == exp['epochs'], 'Chưa hoàn thành đủ epoch.'
        if options.mode == 'trend':
            assert len(history) == trend['epochs'], 'Smoke xu hướng loss chưa chạy đủ epoch.'
        atomic_json(success, record)
        atomic_json(base / 'status.json', {'status': 'completed', 'mode': options.mode, 'model_seed': seed})
        print('FOLD_FINISHED ' + json.dumps(record), flush=True)
    except BaseException as error:
        atomic_json(base / 'status.json', {
            'status': 'failed', 'mode': options.mode, 'model_seed': seed, 'error': repr(error),
            'traceback': traceback.format_exc(),
        })
        raise


if __name__ == '__main__':
    main()
