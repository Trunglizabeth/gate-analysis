"""Các mệnh đề MĐ1–MĐ4 về điểm dừng của router (scripts/check_stationary_point.py) trên mô hình nhỏ.

Chạy:  python tests/test_stationary_point.py   (CPU, vài giây; không cần Tutel)
"""
import sys

import torch

from _common import REPO_ROOT, run_tests

sys.path.insert(0, str(REPO_ROOT / 'scripts'))
import check_stationary_point as csp  # noqa: E402

D, P, C, H, N, ALPHA = 16, 6, 3, 8, 256, 0.01


def _model(seed=0, steps=0):
    csp.set_seed(seed)
    tr, va = csp.make_data(N, D, 4, C, torch.Generator().manual_seed(seed))
    model = csp.ToyMoE(D, P, C, H, csp.init_W('orthogonal', D, P, seed), seed=seed)
    if steps:
        csp.train(model, tr, va, ALPHA, steps, 3e-3)
    return model, tr


def test_md1_true_gradient_is_zero():
    for steps in (0, 30):
        model, tr = _model(steps=steps)
        csp.check_md1(model, tr, ALPHA, n_trials=50)


def test_md2_no_stationary_point():
    for seed in (0, 1):
        for steps in (0, 30):
            model, tr = _model(seed, steps)
            out = csp.check_md2(model, tr, ALPHA)
            assert abs(out['radial_min'] - ALPHA / P) < 1e-12


def test_md2_any_scale():
    """⟨∇_{w_e}L, ŵ_e⟩ = α/P không phụ thuộc độ dài cột (kể cả rất nhỏ hoặc rất lớn)."""
    model, tr = _model()
    for c in (1e-3, 1.0, 1e3):
        with torch.no_grad():
            model.W.copy_(torch.nn.functional.normalize(model.W, dim=0) * c)
        csp.check_md2(model, tr, ALPHA)


def test_md3_md4_linearized_closed_form():
    for steps in (0, 30):
        model, tr = _model(steps=steps)
        csp.check_md3_md4(model, tr, n_random=5000)


if __name__ == '__main__':
    run_tests(globals())
