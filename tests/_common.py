"""Tiện ích chung cho test. Chạy được trên CPU, không cần build Tutel.

Đường dẫn tới thư mục tutel/tutel của repo DynMoE (commit 4927232) lấy từ biến môi trường
DYNMOE_TUTEL_DIR, ví dụ: D:\\NCKH\\DynMoE\\EMoE\\tutel\\tutel
"""
import importlib.util
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tutel_dir():
    path = os.environ.get('DYNMOE_TUTEL_DIR')
    if not path or not Path(path, 'gates', 'gated_multi_gate.py').exists():
        raise RuntimeError('Đặt DYNMOE_TUTEL_DIR trỏ tới <DynMoE>/EMoE/tutel/tutel (commit 4927232).')
    return Path(path)


def original_gate_module():
    return load_module('original_gate', tutel_dir() / 'gates' / 'gated_multi_gate.py')


def original_losses_module():
    return load_module('original_losses', tutel_dir() / 'impls' / 'losses.py')


def combine_weights(scores, top_k, normalize_gate=True):
    """Chép đúng logic tính trọng số của extract_critical (generalized_fast_dispatch.py:165-208)."""
    from torch.nn.utils.rnn import pad_sequence
    K = scores.size(1)
    top_k = [int(t) for t in top_k]
    max_top_k = max(top_k)
    idx = pad_sequence([torch.topk(scores[i], top_k[i]).indices for i in range(len(scores))],
                       True, padding_value=K)
    ind_s = [x.view(-1) for x in idx.chunk(max_top_k, dim=1)]
    masks = []
    for x in ind_s:
        oh = torch.zeros(x.size(0), K + 1, dtype=scores.dtype)
        oh.scatter_(1, x.unsqueeze(-1), 1)
        masks.append(oh[:, :-1])
    gates_s = [(scores * x).sum(1) for x in masks]
    if max_top_k > 1 and normalize_gate:
        den = torch.clamp(sum(gates_s), min=torch.finfo(gates_s[0].dtype).eps)
        gates_s = [x / den for x in gates_s]
    weights = torch.zeros_like(scores)
    for x, g in zip(masks, gates_s):
        weights = weights + x * g.unsqueeze(1)
    return weights


def run_tests(namespace):
    """Chạy mọi hàm test_* trong module (không cần pytest)."""
    names = [n for n in sorted(namespace) if n.startswith('test_') and callable(namespace[n])]
    failed = 0
    for name in names:
        try:
            namespace[name]()
            print(f'PASS {name}')
        except Exception as error:  # noqa: BLE001
            failed += 1
            print(f'FAIL {name}: {type(error).__name__}: {error}')
    print(f'{len(names) - failed}/{len(names)} test đạt')
    if failed:
        sys.exit(1)
