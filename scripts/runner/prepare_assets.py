
"""Download once, preserve official holdouts, and create audited stratified folds.

Nguồn gốc: Cell 09 của notebook 2026-11-24_group-gate_kfold (bản đã sinh run e142a3d9377f), chuyển ra file.
Thêm cho MNLI, không đổi kết quả với MRPC/CoLA/RTE:
  * nhiều hơn 2 nhãn;
  * holdout phụ `holdout2_split[task]` (MNLI: validation_mismatched), cũng không tham gia chọn;
  * `train_subsample[task]`: lấy mẫu phân tầng theo nhãn N mẫu từ train (seed `subsample_seed`) TRƯỚC khi chia
    fold. Bản lưu trên đĩa chỉ chứa train đã lấy mẫu và các tập holdout; chỉ số gốc ghi ở subsample.json.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_dataset, load_from_disk
from huggingface_hub import HfApi, snapshot_download
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


# Số mẫu holdout chính thức của GLUE; lệch số này nghĩa là sai tập hoặc sai nguồn dữ liệu.
EXPECTED_HOLDOUT = {('mrpc', 'test'): 1725, ('cola', 'validation'): 1043, ('rte', 'validation'): 277,
                    ('mnli', 'validation_matched'): 9815, ('mnli', 'validation_mismatched'): 9832}
EXPECTED_TRAIN = {'mnli': 392702}


def download(task, settings, exp):
    try:
        # Đường tải dữ liệu của notebook cũ.
        ds = load_dataset('./dataset/glue', task,
                          cache_dir=settings['paths']['cache'], trust_remote_code=True)
        origin = {'loader': 'original_local_glue_builder',
                  'code_commit': exp['source_commit']}
    except Exception as error:
        # Fallback cùng benchmark GLUE khi URL cũ không còn tải được.
        # Ghi cả nguyên nhân và revision để không âm thầm đổi nguồn.
        print('LEGACY_GLUE_DOWNLOAD_FAILED', task, repr(error), flush=True)
        revision = HfApi().dataset_info('nyu-mll/glue').sha
        ds = load_dataset('nyu-mll/glue', task, revision=revision,
                          cache_dir=settings['paths']['cache'])
        origin = {'loader': 'nyu-mll/glue', 'revision': revision,
                  'legacy_error': repr(error)}
    return ds, origin


def stratified_subsample(labels, n, seed):
    """Chỉ số (tăng dần) của n mẫu lấy phân tầng theo nhãn, tái lập được theo seed."""
    labels = np.asarray(labels)
    assert 0 < n < len(labels), (n, len(labels))
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
    ids, _ = next(splitter.split(np.zeros(len(labels)), labels))
    return np.sort(ids)


def check_holdout(ds, task, name, n_labels):
    """Holdout chính thức: phải tồn tại và có nhãn gold. Test của GLUE có label = -1 nên bị chặn ở đây."""
    assert name in ds, f'{task}: không có split {name}.'
    holdout = ds[name]
    labels = np.asarray(holdout['label'])
    assert len(holdout) > 0 and int(labels.min()) >= 0, \
        f'{task}/{name}: min(label) < 0, tập này không có nhãn gold.'
    assert set(map(int, labels)) <= set(range(n_labels))
    assert holdout.column_names == ds['train'].column_names
    expected = EXPECTED_HOLDOUT.get((task, name))
    assert expected is None or len(holdout) == expected, \
        f'{task}/{name}: {len(holdout)} mẫu, mong đợi {expected}.'
    return holdout, labels


def holdout_info(holdout, labels, name):
    return {'split': name, 'num_examples': len(holdout),
            'label_counts': dict(collections.Counter(map(int, labels))),
            'dataset_fingerprint': holdout._fingerprint}


def prepare_data(settings):
    exp = settings['experiment']
    root = Path(settings['paths']['prepared_data'])
    root.mkdir(parents=True, exist_ok=True)
    subsample_cfg = exp.get('train_subsample') or {}
    metadata = {}
    for task in exp['tasks']:
        folder = root / task
        folder.mkdir(parents=True, exist_ok=True)
        saved = folder / 'dataset'
        holdout_name = exp['holdout_split'][task]
        holdout2_name = (exp.get('holdout2_split') or {}).get(task)
        n_sub = subsample_cfg.get(task)
        wanted_sub = {'train_examples': int(n_sub), 'seed': int(exp['subsample_seed'])} if n_sub else None
        if saved.exists():
            ds = load_from_disk(str(saved))
            origin = json.loads((folder / 'origin.json').read_text())
            sub_path = folder / 'subsample.json'
            old = json.loads(sub_path.read_text()) if sub_path.exists() else None
            have = None if old is None else {k: old[k] for k in ('train_examples', 'seed')}
            assert have == wanted_sub, \
                f'{task}: dữ liệu đã lưu có lấy mẫu {have}, cấu hình cần {wanted_sub}; dùng ROOT mới.'
        else:
            ds, origin = download(task, settings, exp)
            assert 'train' in ds and holdout_name in ds
            assert hasattr(ds['train'].features['label'], 'names')
            n_labels = len(ds['train'].features['label'].names)
            assert set(ds['train']['label']) == set(range(n_labels))
            if task in EXPECTED_TRAIN:
                assert len(ds['train']) == EXPECTED_TRAIN[task], (task, len(ds['train']))
            if wanted_sub:
                full = ds['train']
                ids = stratified_subsample(full['label'], wanted_sub['train_examples'], wanted_sub['seed'])
                keep = [holdout_name] + ([holdout2_name] if holdout2_name else [])
                ds = DatasetDict({'train': full.select(ids.tolist()).flatten_indices(),
                                  **{k: ds[k] for k in keep}})
                (folder / 'subsample.json').write_text(json.dumps({
                    **wanted_sub, 'method': 'StratifiedShuffleSplit theo nhãn',
                    'full_train_examples': len(full), 'full_train_fingerprint': full._fingerprint,
                    'full_label_counts': dict(collections.Counter(map(int, full['label']))),
                    'original_indices': ids.tolist()}, indent=2))
            ds.save_to_disk(str(saved))
            (folder / 'origin.json').write_text(json.dumps(origin, indent=2))
            ds = load_from_disk(str(saved))
        n_labels = len(ds['train'].features['label'].names)
        holdout, holdout_labels = check_holdout(ds, task, holdout_name, n_labels)
        if holdout2_name:
            holdout2, holdout2_labels = check_holdout(ds, task, holdout2_name, n_labels)
        pool = ds['train']
        labels = np.asarray(pool['label'])
        if wanted_sub:
            assert len(pool) == wanted_sub['train_examples']
        splitter = StratifiedKFold(n_splits=exp['n_splits'], shuffle=True,
                                  random_state=exp['split_seed'])
        visited = []
        for fold, (train_ids, val_ids) in enumerate(splitter.split(np.zeros(len(pool)), labels)):
            assert len(np.intersect1d(train_ids, val_ids)) == 0
            assert len(train_ids) + len(val_ids) == len(pool)
            visited.extend(val_ids.tolist())
            manifest = {
                'task': task, 'official_pool': 'train', 'fold': fold + 1,
                'n_splits': exp['n_splits'], 'split_seed': exp['split_seed'],
                'dataset_fingerprint': pool._fingerprint,
                'train_indices': train_ids.tolist(), 'val_indices': val_ids.tolist(),
                'train_label_counts': dict(collections.Counter(map(int, labels[train_ids]))),
                'val_label_counts': dict(collections.Counter(map(int, labels[val_ids]))),
            }
            out = folder / f'fold_{fold + 1:02d}.json'
            if out.exists():
                assert json.loads(out.read_text()) == json.loads(json.dumps(manifest)), 'Manifest khác; dùng ROOT mới.'
            else:
                out.write_text(json.dumps(manifest, indent=2))
        assert sorted(visited) == list(range(len(pool)))
        metadata[task] = {
            'origin': origin, 'dataset_fingerprint': pool._fingerprint,
            'split_sizes': {key: len(value) for key, value in ds.items()},
            'labels': pool.features['label'].names,
            'n_splits': exp['n_splits'],
            'holdout': holdout_info(holdout, holdout_labels, holdout_name),
        }
        if holdout2_name:
            metadata[task]['holdout2'] = holdout_info(holdout2, holdout2_labels, holdout2_name)
        if wanted_sub:
            metadata[task]['train_subsample'] = wanted_sub
        print('DATA_READY', task, json.dumps(metadata[task]), flush=True)
    (root / 'data_manifest.json').write_text(json.dumps(metadata, indent=2))
    return metadata


def prepare_model(settings):
    exp = settings['experiment']
    # Revision đã xuất hiện trong log BERT của notebook cũ.
    snapshot = snapshot_download(
        repo_id=exp['model_name_or_path'], revision=exp['model_revision'],
        cache_dir=settings['paths']['cache'],
        allow_patterns=['config.json', 'tokenizer.json', 'tokenizer_config.json',
                        'special_tokens_map.json', 'vocab.txt', 'model.safetensors'],
    )
    snapshot = Path(snapshot).resolve()
    assert (snapshot / 'config.json').exists()
    assert (snapshot / 'model.safetensors').exists(), 'Thiếu trọng số BERT.'
    return str(snapshot)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('settings')
    args = p.parse_args()
    settings_path = Path(args.settings)
    settings = json.loads(settings_path.read_text())
    data = prepare_data(settings)
    snapshot = prepare_model(settings)
    result = {'model_snapshot': snapshot, 'data_manifest': data}
    (settings_path.parent / 'assets_ready.json').write_text(json.dumps(result, indent=2))
    print('ALL_ASSETS_READY', snapshot, flush=True)
