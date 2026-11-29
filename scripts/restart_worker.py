"""Tầng 1–2 — train nhiều gate seed cho một (task, fold), model seed cố định.

Giống fold_worker của notebook (cùng cờ cho trainer, cùng giao thức: chọn epoch theo val task loss của fold,
holdout chỉ để báo cáo), khác ở chỗ:
  * gate seed tách khỏi model seed: DYNMOE_GATE_INIT_SEED = gate seed, còn --seed chỉ là model seed;
  * hai tầng: 'screen' (mặc định 1 epoch) và 'full' (mặc định 3 epoch, không dừng sớm);
  * mặc định chạy nhiều gate seed trong CÙNG một process để khỏi khởi động lại Python/CUDA/Tutel mỗi lần.
    Mỗi lượt vẫn dựng lại model từ pretrained và optimizer mới. --isolate: mỗi gate seed một process.

Kết quả: <run_root>/restarts/<stage>/seed_<s>/gate_<gg>/<task>/fold_<k>/result.json (run_root = thư mục
chứa run_config.json). Lượt đã có result.json khớp hash cấu hình thì bỏ qua; lượt dở thì chạy lại từ đầu.

Chạy (cwd = EMoE/Language, PY = python của venv):
    PY -u scripts/restart_worker.py --config <run_dir>/run_config.json --task mrpc --fold 0 \
        --stage screen --gate_seeds 0-31
"""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

import restart as rs  # noqa: E402


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--task', choices=list(rs.TASK_METRICS), required=True)
    p.add_argument('--fold', type=int, required=True, help='đánh số từ 0 như fold_worker')
    p.add_argument('--seed', type=int, default=0, help='model seed (giữ cố định)')
    p.add_argument('--gate_seeds', required=True, help="ví dụ '0-31' hoặc '3,7,12'")
    p.add_argument('--stage', choices=rs.STAGES, required=True)
    p.add_argument('--epochs', type=int, default=None, help='mặc định: screen 1, full 3')
    p.add_argument('--smoke_steps', type=int, default=0, help='> 0: chỉ chạy thử vài bước, ghi vào stage_smoke')
    p.add_argument('--isolate', action='store_true', help='mỗi gate seed một process riêng')
    p.add_argument('--variant_json', default=None,
                   help='biến thể Việc 3–5, ví dụ \'{"name": "freeze_router", "trainer_args": ["--cv_freeze_router"]}\'')
    return p.parse_args()


def code_versions(cfg):
    """sha256 của trainer thực sự được import và commit của repo nhóm, để truy ngược kết quả về code."""
    trainer = Path(cfg['paths']['language']) / 'dynmoe_cv_train.py'
    try:
        commit = subprocess.check_output(['git', '-C', str(REPO_ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(['git', '-C', str(REPO_ROOT), 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {'trainer_sha256': hashlib.sha256(trainer.read_bytes()).hexdigest() if trainer.exists() else None,
            'group_repo_commit': commit, 'group_repo_dirty': dirty}


def run_one(opt, cfg, cfg_path, config_hash, gate_seed, train, variant=None):
    cfg = rs.apply_variant(cfg, variant)
    exp = cfg['experiment']
    epochs = opt.epochs or (1 if opt.stage == 'screen' else 3)
    stage = opt.stage + ('_smoke' if opt.smoke_steps else '')
    base = rs.stage_dir(cfg_path.parent, stage, opt.seed, gate_seed, opt.task, opt.fold,
                        variant=variant['name'] if variant else None)
    base.mkdir(parents=True, exist_ok=True)
    success = base / 'result.json'
    if success.exists():
        old = json.loads(success.read_text())
        assert old['config_hash'] == config_hash and old['gate_seed'] == gate_seed and old['epochs'] == epochs, \
            f'{success} được tạo với cấu hình khác; xóa thư mục này nếu muốn chạy lại.'
        assert old.get('variant') == variant, f'{success} thuộc biến thể khác; xóa thư mục này nếu muốn chạy lại.'
        print('SKIP_COMPLETED', base, flush=True)
        return old
    run = base / f"s{opt.seed}_lr{exp['learning_rate']}"
    for old_npz in run.glob('router_tokens_*.npz'):
        old_npz.unlink()
    for name in ['history.jsonl', 'train.log', 'selection.json', 'router_init.json', 'router_epoch0.json', 'done',
                 'best_val_loss_ckpt.pth', 'best_val_loss_ckpt.pth.tmp']:
        (run / name).unlink(missing_ok=True)

    os.environ.update(rs.gate_env(exp, gate_seed))
    if variant:
        os.environ.update(variant['env'])
    dense = bool(variant and variant['dense'])
    # Không dừng sớm: chạy đủ `epochs`, chọn epoch theo val loss trong số đó.
    sys.argv = rs.trainer_argv(cfg, opt.task, opt.fold, opt.seed, base, epochs, patience=0,
                               min_epochs=epochs, max_train_steps=opt.smoke_steps or None,
                               dense=dense, extra=variant['trainer_args'] if variant else ())
    args = train.parse_args()
    args.with_tracking = True
    assert not args.save_model
    atomic_json(base / 'status.json', {'status': 'running', 'stage': stage, 'gate_seed': gate_seed})
    started = time.perf_counter()
    try:
        train.main(args, opt.seed, exp['learning_rate'])
        history = rs.read_history(run / 'history.jsonl')
        assert [r['epoch'] for r in history] == list(range(1, len(history) + 1))
        assert opt.smoke_steps or len(history) == epochs, 'Chưa chạy đủ số epoch.'
        audit = json.loads((run / 'router_init.json').read_text(encoding='utf-8'))
        assert audit['gate_init'] == ('dense' if dense else exp['gate_init']) and audit['model_seed'] == opt.seed
        assert os.environ['DYNMOE_GATE_INIT_SEED'] == str(gate_seed)
        layer = int(exp['moe_layers'][0])
        summary = rs.summarize_history(history, opt.task, max_epoch=epochs,
                                       min_delta=exp['early_stopping_min_delta'], layer=layer)
        selection = json.loads((run / 'selection.json').read_text(encoding='utf-8'))
        assert selection['selected_epoch'] == summary['selected_epoch'], 'Luật chọn epoch lệch với trainer.'
        record = {'status': 'completed', 'version': rs.RESTART_VERSION, 'stage': stage, 'epochs': epochs,
                  'config_hash': config_hash, 'task': opt.task, 'fold': opt.fold + 1,
                  'model_seed': opt.seed, 'gate_seed': gate_seed, 'variant': variant,
                  'aux_loss_weight': exp['aux_loss_weight'], 'learning_rate': exp['learning_rate'],
                  'gate_init': exp['gate_init'], 'gate_init_scale': exp['gate_init_scale'],
                  'wall_seconds': time.perf_counter() - started,
                  'epoch_seconds': [r['epoch_seconds'] for r in history],
                  'peak_vram_gib': max(r['peak_vram_gib'] for r in history),
                  'run_directory': str(run), **code_versions(cfg), **summary}
        atomic_json(success, record)
        atomic_json(base / 'status.json', {'status': 'completed', 'stage': stage, 'gate_seed': gate_seed})
        print('RESTART_FINISHED ' + json.dumps({k: record[k] for k in (
            'task', 'fold', 'gate_seed', 'selected_epoch', 'selected_val_task_loss', 'holdout', 'wall_seconds')}),
            flush=True)
        return record
    except BaseException as error:
        atomic_json(base / 'status.json', {'status': 'failed', 'stage': stage, 'gate_seed': gate_seed,
                                           'error': repr(error), 'traceback': traceback.format_exc()})
        raise


def main():
    opt = parse()
    cfg_path = Path(opt.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    config_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    seeds = rs.parse_gate_seeds(opt.gate_seeds)
    variant = rs.parse_variant(opt.variant_json) if opt.variant_json else None
    if opt.isolate and len(seeds) > 1:
        for g in seeds:
            cmd = [sys.executable, '-u', __file__, *[a for a in sys.argv[1:]]]
            i = cmd.index('--gate_seeds')
            cmd[i + 1] = str(g)
            cmd.remove('--isolate')
            subprocess.run(cmd, check=True)
        return
    sys.path.insert(0, cfg['paths']['language'])
    import torch
    import dynmoe_cv_train as train
    failed = []
    for g in seeds:
        try:
            run_one(opt, cfg, cfg_path, config_hash, g, train, variant)
        except Exception as error:  # noqa: BLE001 - ghi lại rồi chạy gate seed kế tiếp
            failed.append((g, repr(error)))
            print(f'RESTART_FAILED gate {g}: {error!r}', flush=True)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f'{len(failed)} gate seed lỗi: {failed}')


if __name__ == '__main__':
    main()
