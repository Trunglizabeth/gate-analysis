"""Loss phụ của nhóm (src/losses.py) so với Tutel gốc và công thức gradient tường minh.

Chạy:  set DYNMOE_TUTEL_DIR=...\\DynMoE\\EMoE\\tutel\\tutel   (PowerShell: $env:DYNMOE_TUTEL_DIR="...")
       python tests/test_losses.py
"""
import torch

from _common import original_losses_module, run_tests
import losses

torch.set_default_dtype(torch.float64)
D, P = 64, 16


def _setup(n_active=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(D, P, generator=g) * (0.5 + torch.rand(P, generator=g))  # độ dài cột khác nhau
    a = torch.zeros(P)
    a[:n_active] = 1
    return W, a


def test_value_and_grad_match_tutel():
    orig = original_losses_module()
    for n_active in (1, 2, 9, 16):
        W, a = _setup(n_active)
        W1 = W.clone().requires_grad_(True)
        W2 = W.clone().requires_grad_(True)
        L1 = losses.diverse_and_simple_gate_loss(None, None, W1, a)
        L2 = orig.diverse_and_simple_gate_loss(None, None, W2, a)
        L1.backward(); L2.backward()
        assert torch.allclose(L1, L2, atol=1e-10), (n_active, L1.item(), L2.item())
        assert torch.allclose(W1.grad, W2.grad, atol=1e-8), n_active


def test_grad_matches_explicit_formula():
    for n_active in (2, 9, 16):
        W, a = _setup(n_active, seed=1)
        Wg = W.clone().requires_grad_(True)
        losses.diverse_and_simple_gate_loss(None, None, Wg, a).backward()
        assert torch.allclose(Wg.grad, losses.aux_loss_grad(W, a), atol=1e-10), n_active


def test_only_simplicity_changes_norm():
    """Thành phần dọc theo w_e của gradient chỉ đến từ simplicity: bằng 1/P cho mọi cột."""
    W, a = _setup(9, seed=2)
    G = losses.aux_loss_grad(W, a)
    radial = (G * (W / W.norm(dim=0))).sum(0)
    assert torch.allclose(radial, torch.full((P,), 1.0 / P), atol=1e-10)


def test_inactive_expert_only_simplicity():
    W, a = _setup(9, seed=3)
    G = losses.aux_loss_grad(W, a)
    expected = W[:, 9:] / W[:, 9:].norm(dim=0) / P
    assert torch.allclose(G[:, 9:], expected, atol=1e-12)


def test_single_active_expert_no_nan():
    W, a = _setup(1, seed=4)
    Wg = W.clone().requires_grad_(True)
    losses.diverse_and_simple_gate_loss(None, None, Wg, a).backward()
    assert torch.isfinite(Wg.grad).all()


def test_scale_invariance_of_diversity():
    W, a = _setup(9, seed=5)
    c = torch.rand(P) * 10 + 0.1
    assert torch.allclose(losses.diversity_loss(W, a), losses.diversity_loss(W * c, a), atol=1e-10)


if __name__ == '__main__':
    run_tests(globals())
