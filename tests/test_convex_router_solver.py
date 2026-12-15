"""B1–B3 của lời giải đề xuất (scripts/convex_router_solver.py) trên mô hình nhỏ.

Chạy:  python tests/test_convex_router_solver.py   (CPU, vài giây; không cần Tutel)
"""
import sys

import torch

from _common import REPO_ROOT, run_tests

sys.path.insert(0, str(REPO_ROOT / 'scripts'))
import check_stationary_point as csp  # noqa: E402
import convex_router_solver as crs  # noqa: E402

D, P, C, H, N = 12, 6, 3, 8, 300


def _setup(seed=0):
    csp.set_seed(seed)
    tr, _ = csp.make_data(N, D, 4, C, torch.Generator().manual_seed(seed))
    model = csp.ToyMoE(D, P, C, H, csp.init_W('orthogonal', D, P, seed), seed=seed)
    gamma, x_hat = crs.assignment_signal(model, tr)
    x_tld = torch.cat([x_hat, -torch.ones(N, 1, dtype=csp.DTYPE)], 1)
    return gamma, x_hat, x_tld


def test_b1_assignment_rule():
    for lam in (0.0, 0.05):
        gamma, _, _ = _setup()
        crs.check_b1(gamma, lam, n_tokens=N)


def test_b1_every_token_has_an_expert():
    gamma, _, _ = _setup()
    assert (crs.pseudo_labels(gamma, 10.0).sum(1) >= 1).all()


def test_b2_newton_global():
    for seed in (0, 1):
        gamma, _, x_tld = _setup(seed)
        y = crs.pseudo_labels(gamma, 0.0)
        theta, _, g = crs.solve_router(x_tld, y, 1.0, 1e-3)
        assert g < 1e-9
        crs.check_b2(theta, x_tld, y, 1.0, 1e-3, n_pert=300)


def test_b3_same_masks_as_dynmoe():
    gamma, x_hat, x_tld = _setup()
    theta, _, _ = crs.solve_router(x_tld, crs.pseudo_labels(gamma, 0.0), 1.0, 1e-3)
    crs.check_b3(theta, x_hat)


if __name__ == '__main__':
    run_tests(globals())
