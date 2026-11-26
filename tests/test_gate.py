"""Gate của nhóm (src/gate.py) so với gate gốc của DynMoE và với autograd.

Chạy:  PowerShell: $env:DYNMOE_TUTEL_DIR="D:\\NCKH\\DynMoE\\EMoE\\tutel\\tutel"
       python tests/test_gate.py
"""
import contextlib
import io
import os

import torch
import torch.nn.functional as F

from _common import combine_weights, original_gate_module, run_tests
import gate as group_gate

D, P, N_ACTIVE, N = 64, 16, 9, 96


def _env(**values):
    keys = {'init': 'DYNMOE_GATE_INIT', 'scale': 'DYNMOE_GATE_INIT_SCALE', 'seed': 'DYNMOE_GATE_INIT_SEED',
            'backward': 'DYNMOE_GATE_BACKWARD', 'eval_k0': 'DYNMOE_GATE_EVAL_K0'}
    for k, v in values.items():
        os.environ[keys[k]] = str(v)


def _make_group(**env):
    _env(**{'init': 'orthogonal', 'scale': 1.0, 'seed': 0, 'backward': 'formula', 'eval_k0': 'argmax_weight1', **env})
    return group_gate.GAMoEGate(model_dim=D, num_global_experts=N_ACTIVE, fp32_gate=True,
                                max_expert_num=P, adaptive_experts=True, normalize_one_score_gate=False)


def _make_original():
    with contextlib.redirect_stdout(io.StringIO()):
        return original_gate_module().GAMoEGate(model_dim=D, num_global_experts=N_ACTIVE, fp32_gate=True,
                                                max_expert_num=P, adaptive_experts=True,
                                                normalize_one_score_gate=False)


def _copy_params(src, dst):
    with torch.no_grad():
        dst.sim_matrix.copy_(src.sim_matrix)
        dst.gates.copy_(src.gates)
        dst.experts_mask.copy_(src.experts_mask)


def _inputs(seed=0, n=N):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, D, generator=g), torch.randn(n, P, generator=g)


def _grads(module, x, up):
    module.zero_grad()
    xg = x.clone().requires_grad_(True)
    with contextlib.redirect_stdout(io.StringIO()):
        m, k = module(xg)
    (m * up).sum().backward()
    return m.detach(), k, xg.grad, module.sim_matrix.grad.clone(), module.gates.grad.clone()


def _random_thresholds(module, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        module.gates.copy_(torch.randn(P, generator=g) * 0.3)
        module.sim_matrix.mul_(0.5 + torch.rand(1, P, generator=g) * 3)  # độ dài cột khác nhau


def test_formula_backward_equals_autograd():
    ours = _make_group(backward='formula')
    ref = _make_group(backward='autograd')
    _random_thresholds(ours)
    _copy_params(ours, ref)
    x, up = _inputs(1)
    for o, r in zip(_grads(ours.train(), x, up), _grads(ref.train(), x, up)):
        assert torch.allclose(o.float(), r.float(), atol=1e-6), 'formula khác autograd'


def test_train_matches_original_dynmoe_gate():
    ours = _make_group()
    orig = _make_original()
    _random_thresholds(ours, seed=2)
    _copy_params(ours, orig)
    x, up = _inputs(2)
    mo, ko, gxo, gwo, ggo = _grads(ours.train(), x, up)
    mr, kr, gxr, gwr, ggr = _grads(orig.train(), x, up)
    assert torch.equal(mo, mr) and torch.equal(ko, kr), 'forward lúc train khác code gốc'
    assert torch.allclose(gwo, gwr, atol=1e-6), 'grad sim_matrix khác code gốc'
    assert torch.allclose(ggo, ggr, atol=1e-6), 'grad gates khác code gốc'
    assert torch.allclose(gxo, gxr, atol=1e-6), 'grad x khác code gốc'


def test_kappa_is_m():
    """Expert đang tắt với token nào thì không nhận gradient từ token đó."""
    ours = _make_group()
    _random_thresholds(ours, seed=3)
    x, _ = _inputs(3)
    for e in range(P):
        up = torch.zeros(N, P)
        up[:, e] = 1.0
        ours.zero_grad()
        with torch.no_grad():
            m, _ = ours.train()(x)
        ours.zero_grad()
        m2, _ = ours(x)
        (m2 * up).sum().backward()
        if m[:, e].sum() == 0:
            assert ours.gates.grad[e] == 0 and ours.sim_matrix.grad[:, e].abs().max() == 0


def _force_k0(module):
    with torch.no_grad():
        module.gates.fill_(3.0)   # ngưỡng σ(3) ≈ 0.95: gần như mọi token có k = 0


def test_eval_original_rule_matches_original_gate():
    ours = _make_group(eval_k0='original')
    orig = _make_original()
    _random_thresholds(ours, seed=4)
    _copy_params(ours, orig)
    x, _ = _inputs(4)
    for adjust in (False, True):
        if adjust:
            _force_k0(ours); _copy_params(ours, orig)
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            mo, ko = ours.eval()(x)
            mr, kr = orig.eval()(x)
        assert torch.allclose(mo, mr.float(), atol=1e-7) and torch.equal(ko, kr.to(ko.dtype))


def test_eval_k0_weight_is_one_in_any_batch():
    ours = _make_group()
    _random_thresholds(ours, seed=5)
    x, _ = _inputs(5)
    with torch.no_grad():
        s = F.normalize(x, dim=1) @ F.normalize(ours.sim_matrix, dim=0)
        k_raw = (torch.sigmoid(s) * ours.experts_mask - torch.sigmoid(ours.gates) > 0).sum(1)
    # tạo 2 loại batch: có token k>=2 và toàn token k=0
    _force_k0(ours)
    with torch.no_grad():
        m_all0, k_all0 = ours.eval()(x)
    w = combine_weights(m_all0, k_all0)
    assert torch.allclose(w.sum(1), torch.ones(N)), 'batch toàn k=0: trọng số phải bằng 1'
    soft = torch.sigmoid(F.normalize(x, dim=1) @ F.normalize(ours.sim_matrix, dim=0)) * ours.experts_mask
    assert torch.equal(w.argmax(1), soft.argmax(1)), 'phải chọn argmax σ(s)'
    _random_thresholds(ours, seed=5)
    with torch.no_grad():
        m_mix, k_mix = ours.eval()(x)
    w = combine_weights(m_mix, k_mix)
    assert torch.allclose(w.sum(1), torch.ones(N)), 'mọi token có tổng trọng số 1'
    assert bool((k_raw >= 2).any())


def test_train_k0_output_zero():
    ours = _make_group()
    with torch.no_grad():
        ours.gates.fill_(0.5)                        # ngưỡng σ(0.5) ≈ 0.62: token ngẫu nhiên có k = 0
    x, _ = _inputs(6)
    x[:8] = ours.sim_matrix.detach()[:, :8].T      # 8 token trùng hướng expert 0..7 → chắc chắn có k >= 1
    m, k = ours.train()(x)
    zero = k == 0
    assert zero.any() and (~zero).any()
    w = combine_weights(m.detach(), k)
    assert torch.all(w[zero] == 0)


def test_init_norm_orthogonality_and_seed():
    for method in ('orthogonal', 'gaussian'):
        for scale in (1.0, 32.0):
            state = torch.random.get_rng_state()
            g0 = _make_group(init=method, scale=scale, seed=0)
            assert torch.equal(state, torch.random.get_rng_state()), 'không được đụng RNG toàn cục'
            g1 = _make_group(init=method, scale=scale, seed=1)
            norms = g0.sim_matrix.norm(dim=0)
            assert torch.allclose(norms, torch.full((P,), scale), rtol=1e-5), (method, scale)
            assert not torch.equal(g0.sim_matrix, g1.sim_matrix), 'seed khác phải cho W khác'
            C = F.normalize(g0.sim_matrix, dim=0).T @ F.normalize(g0.sim_matrix, dim=0)
            off = (C - torch.eye(P)).abs().max().item()
            if method == 'orthogonal':
                assert off < 1e-5, off
    assert torch.equal(_make_group(seed=7).sim_matrix, _make_group(seed=7).sim_matrix)


def test_gradient_scales_with_inverse_norm():
    """Gradient theo w_e tỉ lệ với 1/||w_e||: nhân W với c thì grad chia c."""
    ours = _make_group()
    _random_thresholds(ours, seed=8)
    x, up = _inputs(8)
    _, _, _, g1, _ = _grads(ours.train(), x, up)
    with torch.no_grad():
        ours.sim_matrix.mul_(32.0)
    _, _, _, g32, _ = _grads(ours.train(), x, up)
    assert torch.allclose(g32 * 32.0, g1, atol=1e-6)


def test_keep_routing_record():
    ours = _make_group()
    ours.keep_routing = True
    x, _ = _inputs(9)
    m, k = ours.train()(x)
    rec = ours.last_routing
    assert rec['s'].shape == (N, P) and torch.equal(rec['k'], k) and torch.equal(rec['m'], m.detach())


if __name__ == '__main__':
    torch.manual_seed(0)
    run_tests(globals())
