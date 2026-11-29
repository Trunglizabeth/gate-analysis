
"""One process = one fresh model/optimizer for one (seed, task, fold). Incomplete runs restart from epoch 1.

Nguồn gốc: Cell 11 notebook 2026-11-24 (bản chạy e142a3d9377f, sha256 34443026…), chuyển ra file. Thêm: task MNLI,
holdout phụ `holdout2_split`, ghi đè theo task `task_overrides` (epochs / early_stopping_patience / min_epochs).
"""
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
    p.add_argument('--task', choices=['mrpc', 'cola', 'rte', 'mnli'], required=True)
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
    assert exp['precision'] == exp['checkpoint_precision'] == 'fp16'
    assert options.task in exp['tasks'] and 0 <= options.fold < exp['n_splits']
    should_save = options.mode == 'full' and exp['save_best_model']
    holdout_split = exp['holdout_split'][options.task]
    holdout_info = cfg['data'][options.task]['holdout']
    assert holdout_info['split'] == holdout_split
    holdout2_split = (exp.get('holdout2_split') or {}).get(options.task)
    holdout2_info = cfg['data'][options.task].get('holdout2')
    assert (holdout2_split is None) == (holdout2_info is None)
    assert holdout2_info is None or holdout2_info['split'] == holdout2_split
    # Ghi đè theo task (MNLI: 3 epoch, không dừng sớm). Task khác giữ đúng giá trị chung.
    tcfg = {**exp, **(exp.get('task_overrides') or {}).get(options.task, {})}
    trend = cfg['execution']['trend_smoke']
    # Số mẫu holdout mong đợi trong history: đủ bộ, trừ chế độ trend dùng tập con.
    expected_holdout = (min(trend['holdout_examples'], holdout_info['num_examples'])
                        if options.mode == 'trend' else holdout_info['num_examples'])
    expected_holdout2 = None if holdout2_info is None else (
        min(trend['holdout_examples'], holdout2_info['num_examples'])
        if options.mode == 'trend' else holdout2_info['num_examples'])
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
        if should_save:
            validate_checkpoint(existing)
        print('SKIP_COMPLETED', base)
        return
    # Seed của bản vá khởi tạo router: gán TRƯỚC khi dựng model, cùng giá trị với model_seed.
    os.environ['DYNMOE_GATE_INIT_SEED'] = str(seed)
    # Cấu hình gate của nhóm (đọc khi Tutel tạo gate).
    os.environ['DYNMOE_GATE_INIT'] = exp['gate_init']
    os.environ['DYNMOE_GATE_INIT_SCALE'] = str(float(exp['gate_init_scale']))
    os.environ['DYNMOE_GATE_BACKWARD'] = exp['gate_backward']
    os.environ['DYNMOE_GATE_EVAL_K0'] = exp['eval_k0_rule']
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
        '--weight_decay', str(exp['weight_decay']),
        '--per_device_train_batch_size', '32',
        '--per_device_eval_batch_size', str(exp['eval_batch_size']),
        '--gradient_accumulation_steps', '1', '--max_length', str(exp['max_length']),
        '--num_train_epochs', str(tcfg['epochs']), '--use_fp16',
        '--cv_data_root', cfg['paths']['prepared_data'], '--cv_fold', str(options.fold),
        '--cv_holdout_split', holdout_split,
        '--cv_patience', str(0 if options.mode == 'trend' else tcfg['early_stopping_patience']),
        '--cv_min_delta', str(exp['early_stopping_min_delta']),
        '--cv_min_epochs', str(tcfg['min_epochs'] if options.mode == 'full' else 1),
        '--cv_router_capture', str(exp['router_capture_examples']),
        '--cache_dir', cfg['paths']['cache'], '--output_dir', str(base),
    ]
    if holdout2_split:
        argv += ['--cv_holdout2_split', holdout2_split]
    if exp['log_router_weights']:
        argv.append('--cv_w_diagnostics')
    if exp['router_no_decay']:
        argv.append('--cv_router_no_decay')
    if exp.get('log_router_epoch0'):
        argv.append('--cv_router_epoch0')
    if options.mode == 'smoke':
        argv += ['--max_train_steps', str(cfg['execution']['smoke_steps'])]
    elif options.mode == 'trend':
        # argparse lấy giá trị cuối: ghi đè số epoch; không đặt max_train_steps, không lưu checkpoint.
        argv += ['--num_train_epochs', str(trend['epochs']),
                 '--cv_trend_train', str(trend['train_examples']), '--cv_trend_val', str(trend['val_examples']),
                 '--cv_trend_holdout', str(trend['holdout_examples']), '--cv_trend_seed', str(trend['subsample_seed'])]
    elif should_save:
        argv.append('--save_model')
    sys.argv = argv
    args = train.parse_args()
    args.with_tracking = True
    assert args.learning_rates == [exp['learning_rate']] and args.weight_decay == exp['weight_decay']
    assert args.use_fp16 and args.save_model == should_save
    run = base / f"s{seed}_lr{exp['learning_rate']}"
    # Chưa có result.json => train lại từ epoch 1: xóa mọi file ghi nối/đánh dấu của lần chạy dở.
    for old_npz in run.glob('router_tokens_*.npz'):
        old_npz.unlink()
    for name in ['history.jsonl', 'train.log', 'selection.json', 'router_init.json',
                 'best_val_loss_ckpt.pth', 'best_val_loss_ckpt.pth.tmp', 'done']:
        (run / name).unlink(missing_ok=True)
    started = time.perf_counter()
    atomic_json(base / 'status.json', {'status': 'running', 'mode': options.mode, 'model_seed': seed})
    try:
        best, _ = train.main(args, seed, exp['learning_rate'])
        history = [json.loads(line) for line in (run / 'history.jsonl').read_text().splitlines()]
        assert history and all(row['train_examples_seen'] > 0 for row in history)
        assert [row['epoch'] for row in history] == list(range(1, len(history) + 1))
        metric_names = {'mrpc': ['accuracy', 'f1'], 'cola': ['matthews_correlation'],
                        'rte': ['accuracy'], 'mnli': ['accuracy']}[options.task]
        # Mọi epoch phải có đủ cột holdout, đúng split và đúng số mẫu.
        holdout_columns = ['holdout_task_loss'] + ['holdout_' + key for key in metric_names]
        if holdout2_split:
            holdout_columns += ['holdout2_task_loss'] + ['holdout2_' + key for key in metric_names]
        for row in history:
            for column in holdout_columns:
                value = row.get(column)
                assert isinstance(value, (int, float)) and math.isfinite(value), \
                    f"history thiếu cột {column} ở epoch {row['epoch']}."
            assert row['holdout_split'] == holdout_split
            assert row['holdout_examples'] == expected_holdout
            if holdout2_split:
                assert row['holdout2_split'] == holdout2_split
                assert row['holdout2_examples'] == expected_holdout2
        selection = json.loads((run / 'selection.json').read_text(encoding='utf-8'))
        best_epoch = selection['selected_epoch']
        assert 1 <= best_epoch <= len(history)
        best_row, last_row = history[best_epoch - 1], history[-1]
        assert selection['selection_protocol'] == exp['selection']
        assert best_row['val_task_loss'] == selection['selected_val_task_loss']
        assert all(best_row[key] == best[key] == selection['selected_metrics'][key] for key in metric_names)
        audit = json.loads((run / 'router_init.json').read_text(encoding='utf-8'))
        assert audit['model_seed'] == seed and audit['training_rng_reset_to_model_seed']
        assert audit['gate_init'] == exp['gate_init'] and audit['gate_init_scale'] == float(exp['gate_init_scale'])
        assert all('router' in row for row in history), 'history thiếu log router.'
        min_train_loss = min(row['train_task_loss'] for row in history)
        record = {
            'status': 'completed', 'mode': options.mode, 'config_hash': config_hash,
            'task': options.task, 'fold': options.fold + 1,
            'model_seed': seed, 'gate_init_seed': seed,
            'router_initialization': audit,
            'variant': exp['variant'], 'learning_rate': exp['learning_rate'],
            'weight_decay': args.weight_decay, 'precision': exp['precision'],
            'gate': {key: exp[key] for key in ['gate_init', 'gate_init_scale', 'gate_backward',
                                                'eval_k0_rule', 'router_no_decay', 'min_epochs']},
            # Lượt hỏng: train loss không xuống dưới 0,6 (mô hình không học được, kiểu kẹt ở ln 2).
            'min_train_task_loss': min_train_loss, 'train_stuck': min_train_loss > 0.6,
            'router_best_epoch': best_row['router'],
            'epochs_completed': len(history),
            'selection': exp['selection'], 'best_epoch': best_epoch,
            'selected_val_task_loss': selection['selected_val_task_loss'],
            'checkpoint': selection['checkpoint'],
            'checkpoint_estimated_bytes': selection['checkpoint_estimated_bytes'],
            'fold_val_best': {key: best_row[key] for key in metric_names},
            'fold_val_last': {key: last_row[key] for key in metric_names},
            # Cùng một dòng history => với MRPC, Acc và F1 lấy tại cùng một epoch.
            'holdout_split': holdout_split, 'holdout_examples': expected_holdout,
            'holdout_best': {key: best_row['holdout_' + key] for key in metric_names},
            'holdout_last': {key: last_row['holdout_' + key] for key in metric_names},
            **({'holdout2_split': holdout2_split, 'holdout2_examples': expected_holdout2,
                'holdout2_best': {key: best_row['holdout2_' + key] for key in metric_names},
                'holdout2_last': {key: last_row['holdout2_' + key] for key in metric_names}}
               if holdout2_split else {}),
            'total_epoch_seconds': sum(r['epoch_seconds'] for r in history),
            'wall_seconds_this_process': time.perf_counter() - started,
            'peak_vram_gib': max(r['peak_vram_gib'] for r in history),
            'run_directory': str(run),
        }
        if options.mode == 'full' and tcfg['early_stopping_patience'] == 0:
            assert len(history) == tcfg['epochs'], 'Chưa hoàn thành đủ epoch.'
        if options.mode == 'trend':
            assert len(history) == trend['epochs'], 'Smoke xu hướng loss chưa chạy đủ epoch.'
        if should_save:
            validate_checkpoint(record)
        else:
            assert record['checkpoint'] is None
        atomic_json(success, record)
        atomic_json(base / 'status.json', {'status': 'completed', 'mode': options.mode, 'model_seed': seed})
        print('FOLD_FINISHED ' + json.dumps({k: v for k, v in record.items() if k != 'router_best_epoch'}), flush=True)
    except BaseException as error:
        atomic_json(base / 'status.json', {
            'status': 'failed', 'mode': options.mode, 'model_seed': seed, 'error': repr(error),
            'traceback': traceback.format_exc(),
        })
        raise



def validate_checkpoint(result):
    info = result['checkpoint']
    if not info or info['precision'] != 'fp16' or info['size_bytes'] <= 0:
        raise RuntimeError(f"Thiếu metadata checkpoint FP16 tại {result['run_directory']}.")
    path = Path(result['run_directory']) / info['filename']
    if not path.is_file() or path.stat().st_size != info['size_bytes']:
        raise RuntimeError(f'Checkpoint thiếu hoặc sai kích thước: {path}. '
                           'Khôi phục checkpoint hoặc bỏ result.json của fold này để chạy lại.')


if __name__ == '__main__':
    main()
