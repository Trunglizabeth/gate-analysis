"""Lời giải đề xuất: tách bài toán router thành (gán nhãn giả dạng đóng) + (K bài toán lồi mạnh giải ∇ = 0 bằng Newton).

Kiến trúc DynMoE giữ nguyên: mặt nạ vẫn là m_{n,e} = 1[cos(x_n, w_e) > G_e]. Chỉ thay cách tìm (W, G).

Ký hiệu (khớp scripts/check_stationary_point.py và tài liệu):
    x̂_n ∈ R^d                hướng của đầu vào gate                         x_hat: (N, d)
    x̃_n = (x̂_n, −1) ∈ R^{d+1} đặc trưng mở rộng                              x_tld: (N, d+1)
    γ_{n,e} = ∂L_task/∂m_{n,e} (m coi là biến liên tục)                       gamma: (N, P)
    y_{n,e} = 1[γ_{n,e} + λ < 0]  nhãn giả (mỗi token ít nhất một expert)      y: (N, P)
    θ_e = (u_e, b_e) ∈ R^{d+1}   tham số router tuyến tính của expert e        theta: (P, d+1)
    R_e(θ) = (1/N) Σ_n BCE(y_{n,e}, σ(θᵀx̃_n / T)) + (μ/2)||θ||²
    ∇R_e(θ) = (1/(N T)) X̃ᵀ(σ(X̃θ/T) − y_e) + μθ = 0      ⇔  θ = θ_e^* (duy nhất)
    Ánh xạ về DynMoE: w_e = u_e / ||u_e||, G_e = b_e / ||u_e||.

Kiểm chứng (assert): [B1] quy tắc gán là nghiệm của bài toán gán tuyến tính hóa (vét cạn 2^P);
[B2] Newton đạt ||∇R_e|| < 1e-9 và không điểm nào trong 2.000 nhiễu hay 3 lần GD từ khởi tạo khác cho R_e nhỏ hơn;
[B3] mặt nạ của router tuyến tính trùng đúng mặt nạ DynMoE sau khi ánh xạ; [TN] so sánh với DynMoE, 8 seed.

Chạy: python scripts/convex_router_solver.py   (CPU, khoảng 2–3 phút)
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_stationary_point as csp  # noqa: E402

DTYPE = csp.DTYPE


# ----------------------------------------------------------------------------------------------
# Bước 1: tín hiệu gán γ và nhãn giả y (dạng đóng)
# ----------------------------------------------------------------------------------------------
def assignment_signal(model: csp.ToyMoE, data: csp.Data) -> tuple[torch.Tensor, torch.Tensor]:
    """γ = ∂L_task/∂m tại mặt nạ hiện tại, tính cho MỌI expert (kể cả đang tắt). Trả về (γ (N,P), x̂ (N,d))."""
    with torch.no_grad():
        x = model.embed(data.xi)                                                      # (N, d)
        s = F.normalize(x, dim=1) @ F.normalize(model.W, dim=0)                       # (N, P)
        m0 = ((model.a * torch.sigmoid(s) - torch.sigmoid(model.G)) > 0).to(DTYPE)     # (N, P)
        E = torch.einsum('pdh,nph->npd', model.W2, torch.relu(torch.einsum('phd,nd->nph', model.W1, x)))
    m = m0.clone().requires_grad_(True)
    k = m.sum(1, keepdim=True).clamp_min(1.0)                                         # (N, 1)
    h = torch.einsum('np,npd->nd', m / k, E)                                          # (N, d)
    z = (x + h) @ model.V.T + model.c                                                 # (N, C)
    gamma, = torch.autograd.grad(F.cross_entropy(z, data.t, reduction='sum'), m)      # (N, P), tổng theo token
    return gamma.detach(), F.normalize(x, dim=1)


def pseudo_labels(gamma: torch.Tensor, lam: float) -> torch.Tensor:
    """y_{n,e} = 1[γ_{n,e} + λ < 0]; hàng toàn 0 → bật argmin_e γ_{n,e}. Input/Output (N, P)."""
    y = (gamma + lam < 0).to(DTYPE)
    empty = y.sum(1) == 0                                                             # (N,)
    y[empty, gamma[empty].argmin(1)] = 1.0
    return y


def check_b1(gamma: torch.Tensor, lam: float, n_tokens: int = 64) -> dict:
    """[B1] Với mỗi token, y_n cực tiểu Σ_e (γ_{n,e} + λ) y_e trên {0,1}^P \\ {0} (vét cạn)."""
    P = gamma.shape[1]
    Y = torch.tensor(list(itertools.product([0.0, 1.0], repeat=P)), dtype=DTYPE)[1:]  # (2^P − 1, P)
    obj = (gamma[:n_tokens] + lam) @ Y.T                                              # (n_tokens, 2^P − 1)
    y = pseudo_labels(gamma[:n_tokens], lam)
    ours = ((gamma[:n_tokens] + lam) * y).sum(1)
    assert torch.allclose(ours, obj.min(1).values, atol=1e-12)
    return {'tokens_checked': n_tokens, 'max_gap': (ours - obj.min(1).values).abs().max().item()}


# ----------------------------------------------------------------------------------------------
# Bước 2: K bài toán lồi mạnh, giải ∇R_e = 0 bằng Newton có tìm bước Armijo (vector hóa theo expert)
# ----------------------------------------------------------------------------------------------
def router_objective(theta: torch.Tensor, x_tld: torch.Tensor, y: torch.Tensor, T: float, mu: float) -> torch.Tensor:
    """R_e cho mọi e. theta: (P, d+1), x_tld: (N, d+1), y: (N, P). Trả về (P,)."""
    logits = x_tld @ theta.T / T                                                      # (N, P)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction='none').mean(0)     # (P,)
    return bce + 0.5 * mu * (theta ** 2).sum(1)


def router_grad_hess(theta, x_tld, y, T, mu):
    """∇R_e: (P, d+1); ∇²R_e: (P, d+1, d+1)."""
    N, D1 = x_tld.shape
    p = torch.sigmoid(x_tld @ theta.T / T)                                            # (N, P)
    grad = ((p - y).T @ x_tld) / (N * T) + mu * theta                                 # (P, d+1)
    wgt = p * (1 - p) / (N * T * T)                                                   # (N, P)
    hess = torch.einsum('np,ni,nj->pij', wgt, x_tld, x_tld) + mu * torch.eye(D1, dtype=DTYPE)
    return grad, hess


def solve_router(x_tld, y, T: float, mu: float, theta0=None, tol: float = 1e-10, max_iter: int = 100):
    """Newton tắt dần (Armijo, c = 1e-4) cho mọi expert cùng lúc. Trả về (θ* (P, d+1), số vòng, ||∇|| cuối)."""
    P, D1 = y.shape[1], x_tld.shape[1]
    theta = torch.zeros(P, D1, dtype=DTYPE) if theta0 is None else theta0.clone()
    for it in range(max_iter):
        grad, hess = router_grad_hess(theta, x_tld, y, T, mu)
        gnorm = grad.norm(dim=1)                                                      # (P,)
        if gnorm.max() < tol:
            return theta, it, gnorm.max().item()
        step = torch.linalg.solve(hess, grad.unsqueeze(-1)).squeeze(-1)               # (P, d+1)
        f0 = router_objective(theta, x_tld, y, T, mu)
        decr = (grad * step).sum(1)                                                   # (P,) > 0 vì Hessian xác định dương
        t = torch.ones(P, dtype=DTYPE)
        for _ in range(50):                                                           # tìm bước song song theo expert
            ok = router_objective(theta - t[:, None] * step, x_tld, y, T, mu) <= f0 - 1e-4 * t * decr
            if ok.all():
                break
            t = torch.where(ok, t, 0.5 * t)
        theta = theta - t[:, None] * step
    grad, _ = router_grad_hess(theta, x_tld, y, T, mu)
    return theta, max_iter, grad.norm(dim=1).max().item()


def check_b2(theta, x_tld, y, T, mu, n_pert: int = 2000) -> dict:
    """[B2] Kiểm nghiệm toàn cục: nhiễu ngẫu nhiên và GD từ khởi tạo khác không cho giá trị nhỏ hơn."""
    gen = torch.Generator().manual_seed(11)
    f_star = router_objective(theta, x_tld, y, T, mu)                                  # (P,)
    worst = float('inf')
    for scale in (1e-3, 1e-1, 1.0):
        noise = scale * torch.randn(n_pert // 3, *theta.shape, generator=gen, dtype=DTYPE)
        vals = torch.stack([router_objective(theta + dz, x_tld, y, T, mu) for dz in noise])  # (n, P)
        worst = min(worst, (vals - f_star).min().item())
    gd_gap = float('inf')
    for r in range(3):
        th = 3.0 * torch.randn(theta.shape, generator=gen, dtype=DTYPE)
        for _ in range(3000):
            g, _ = router_grad_hess(th, x_tld, y, T, mu)
            th = th - 0.5 * T * T * g / (1 + T * T * mu)
        gd_gap = min(gd_gap, (router_objective(th, x_tld, y, T, mu) - f_star).min().item())
    assert worst >= -1e-12 and gd_gap >= -1e-10, (worst, gd_gap)
    return {'min_f(perturbed)-f*': worst, 'min_f(GD from random)-f*': gd_gap}


def to_dynmoe(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """θ_e = (u_e, b_e) ↦ (w_e = u_e/||u_e||, G_e = b_e/||u_e||). Trả về W (d, P), G (P,)."""
    u, b = theta[:, :-1], theta[:, -1]                                                # (P, d), (P,)
    un = u.norm(dim=1)                                                                # (P,)
    return (u / un[:, None]).T.contiguous(), b / un


def check_b3(theta, x_hat) -> dict:
    """[B3] 1[θᵀx̃ > 0] trùng 1[σ(cos(x, w)) > σ(G)] sau ánh xạ (dùng đúng hàm gate của code DynMoE)."""
    x_tld = torch.cat([x_hat, -torch.ones(len(x_hat), 1, dtype=DTYPE)], 1)
    m_lin = (x_tld @ theta.T > 0).to(DTYPE)
    W, G = to_dynmoe(theta)
    m_dyn = csp.routing_autograd(x_hat, W, G, torch.ones(W.shape[1], dtype=DTYPE))
    margin = (x_tld @ theta.T).abs().min().item()
    assert torch.equal(m_lin, m_dyn), 'mặt nạ không trùng'
    return {'masks_equal': True, 'min_margin': margin}


# ----------------------------------------------------------------------------------------------
# Huấn luyện
# ----------------------------------------------------------------------------------------------
def refit_router(model: csp.ToyMoE, data: csp.Data, lam: float, T: float, mu: float, theta0=None):
    """Một lần (gán nhãn + Newton). Ghi (W, G) mới vào model. Trả về (θ*, thông tin)."""
    gamma, x_hat = assignment_signal(model, data)
    y = pseudo_labels(gamma, lam)
    x_tld = torch.cat([x_hat, -torch.ones(len(x_hat), 1, dtype=DTYPE)], 1)            # (N, d+1)
    theta, iters, gnorm = solve_router(x_tld, y, T, mu, theta0)
    W, G = to_dynmoe(theta)
    with torch.no_grad():
        model.W.copy_(W)
        model.G.copy_(G)
    return theta, {'newton_iters': iters, 'grad_norm': gnorm, 'mean_y': y.sum(1).mean().item()}


def run(method: str, seed: int, cfg: dict) -> dict:
    """method ∈ {'dynmoe', 'convex_init', 'alternating'}."""
    d, P, C, H, n = cfg['d'], cfg['P'], cfg['C'], cfg['hidden'], cfg['n']
    tr, va = csp.make_data(n, d, cfg['n_clusters'], C, torch.Generator().manual_seed(1000 + seed))
    csp.set_seed(seed)
    model = csp.ToyMoE(d, P, C, H, csp.init_W('orthogonal', d, P, seed), seed=seed)
    theta = None
    if method in ('convex_init', 'alternating'):
        theta, _ = refit_router(model, tr, cfg['lam'], cfg['T'], cfg['mu'])
    with torch.no_grad():
        init_L = csp.total_loss(model, tr, cfg['alpha'])[1].item()
    router = [model.W, model.G]
    others = [p for nme, p in model.named_parameters() if nme not in ('W', 'G')]
    groups = [{'params': others}]
    if method != 'alternating':
        groups.append({'params': router})                                             # DynMoE: router học bằng STE
    opt = torch.optim.Adam(groups, lr=cfg['lr'])
    for step in range(cfg['steps']):
        if method == 'alternating' and step > 0 and step % cfg['refit_every'] == 0:
            theta, _ = refit_router(model, tr, cfg['lam'], cfg['T'], cfg['mu'], theta0=theta)
        opt.zero_grad()
        L, _, _, _ = csp.total_loss(model, tr, cfg['alpha'] if method != 'alternating' else 0.0)
        L.backward()
        opt.step()
    with torch.no_grad():
        _, Ltr, _, _ = csp.total_loss(model, tr, 0.0)
        z, mval, _ = model(va.xi)
    return {'init_L_task': init_L, 'train_L_task': Ltr.item(), 'val_L_task': F.cross_entropy(z, va.t).item(),
            'val_acc': (z.argmax(1) == va.t).double().mean().item(), 'mean_k_val': mval.sum(1).mean().item()}


def main() -> None:
    cfg = dict(d=32, P=8, C=4, hidden=16, n=2048, n_clusters=8, alpha=0.01, steps=300, lr=3e-3,
               lam=0.0, T=1.0, mu=1e-3, refit_every=25, seeds=list(range(8)))
    report: dict = {'config': cfg}

    # Kiểm chứng B1–B3 tại seed 0, lúc khởi tạo.
    csp.set_seed(0)
    tr, _ = csp.make_data(cfg['n'], cfg['d'], cfg['n_clusters'], cfg['C'], torch.Generator().manual_seed(1000))
    model = csp.ToyMoE(cfg['d'], cfg['P'], cfg['C'], cfg['hidden'], csp.init_W('orthogonal', cfg['d'], cfg['P'], 0), 0)
    gamma, x_hat = assignment_signal(model, tr)
    report['B1'] = check_b1(gamma, cfg['lam'])
    y = pseudo_labels(gamma, cfg['lam'])
    x_tld = torch.cat([x_hat, -torch.ones(len(x_hat), 1, dtype=DTYPE)], 1)
    theta, iters, gnorm = solve_router(x_tld, y, cfg['T'], cfg['mu'])
    assert gnorm < 1e-9, gnorm
    report['B2'] = {'newton_iters': iters, 'max_grad_norm': gnorm, **check_b2(theta, x_tld, y, cfg['T'], cfg['mu'])}
    report['B3'] = check_b3(theta, x_hat)
    acc_fit = ((x_tld @ theta.T > 0).to(DTYPE) == y).double().mean().item()
    report['B2']['router_fits_pseudo_labels'] = acc_fit

    methods = ['dynmoe', 'convex_init', 'alternating']
    res = {mth: [run(mth, s, cfg) for s in cfg['seeds']] for mth in methods}
    ref = np.array([r['val_acc'] for r in res['dynmoe']])
    summ = {}
    for mth in methods:
        g = lambda key: np.array([r[key] for r in res[mth]])  # noqa: E731
        acc = g('val_acc')
        summ[mth] = {
            'init_L_task': f"{g('init_L_task').mean():.3f} ± {g('init_L_task').std(ddof=1):.3f}",
            'train_L_task': f"{g('train_L_task').mean():.3f} ± {g('train_L_task').std(ddof=1):.3f}",
            'val_L_task': f"{g('val_L_task').mean():.3f} ± {g('val_L_task').std(ddof=1):.3f}",
            'val_acc': f'{100 * acc.mean():.2f} ± {100 * acc.std(ddof=1):.2f}',
            'delta_acc': f'{100 * (acc - ref).mean():+.2f}',
            'p': None if mth == 'dynmoe' else csp.sign_flip_pvalue(acc - ref),
            'mean_k_val': f"{g('mean_k_val').mean():.2f}",
            'p_val_L': None if mth == 'dynmoe' else csp.sign_flip_pvalue(
                g('val_L_task') - np.array([r['val_L_task'] for r in res['dynmoe']])),
            'p_k': None if mth == 'dynmoe' else csp.sign_flip_pvalue(
                g('mean_k_val') - np.array([r['mean_k_val'] for r in res['dynmoe']])),
        }
    report['per_seed'] = res
    report['experiment'] = summ
    print(json.dumps(report, indent=2, ensure_ascii=False))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'tables', 'convex_router_solver.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print('ALL ASSERTS PASSED; saved', os.path.normpath(out))


if __name__ == '__main__':
    main()
