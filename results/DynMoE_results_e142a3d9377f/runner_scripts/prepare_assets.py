
"""Download once, preserve official holdouts, and create audited stratified folds."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi, snapshot_download
from sklearn.model_selection import StratifiedKFold


# Số mẫu holdout chính thức của GLUE; lệch số này nghĩa là sai tập hoặc sai nguồn dữ liệu.
EXPECTED_HOLDOUT = {('mrpc', 'test'): 1725, ('cola', 'validation'): 1043, ('rte', 'validation'): 277}


def prepare_data(settings):
    exp = settings['experiment']
    root = Path(settings['paths']['prepared_data'])
    root.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for task in exp['tasks']:
        folder = root / task
        folder.mkdir(parents=True, exist_ok=True)
        saved = folder / 'dataset'
        if saved.exists():
            ds = load_from_disk(str(saved))
            origin = json.loads((folder / 'origin.json').read_text())
        else:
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
            assert 'train' in ds and 'validation' in ds
            assert hasattr(ds['train'].features['label'], 'names')
            assert set(ds['train']['label']) == {0, 1}
            ds.save_to_disk(str(saved))
            (folder / 'origin.json').write_text(json.dumps(origin, indent=2))
            ds = load_from_disk(str(saved))
        # Holdout chính thức: phải tồn tại và có nhãn gold. Test của CoLA/RTE có label = -1 nên bị chặn ở đây.
        holdout_name = exp['holdout_split'][task]
        assert holdout_name in ds, f'{task}: không có split {holdout_name}.'
        holdout = ds[holdout_name]
        holdout_labels = np.asarray(holdout['label'])
        assert len(holdout) > 0 and int(holdout_labels.min()) >= 0, \
            f'{task}/{holdout_name}: min(label) < 0, tập này không có nhãn gold.'
        assert set(map(int, holdout_labels)) <= {0, 1}
        assert holdout.column_names == ds['train'].column_names
        expected = EXPECTED_HOLDOUT.get((task, holdout_name))
        assert expected is None or len(holdout) == expected, \
            f'{task}/{holdout_name}: {len(holdout)} mẫu, mong đợi {expected}.'
        pool = ds['train']
        labels = np.asarray(pool['label'])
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
            'holdout': {
                'split': holdout_name, 'num_examples': len(holdout),
                'label_counts': dict(collections.Counter(map(int, holdout_labels))),
                'dataset_fingerprint': holdout._fingerprint,
            },
        }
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
