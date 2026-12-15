"""Kiểm chứng ý tưởng "giải ∇L = 0 để có công thức w(x), dùng làm khởi tạo, rồi cập nhật" cho router DynMoE.

Ký hiệu (khớp với tài liệu kiểm chứng và src/gate.py, src/losses.py):
    N            số token;  d  chiều embedding;  P  kích thước pool expert;  C  số lớp
    xi_n ∈ R^d   đầu vào thô của token n                       xi: (N, d)
    x_n  ∈ R^d   đầu vào của gate và expert, x_n = LN(B xi_n)   x:  (N, d)
    W    ∈ R^{d×P}, w_e = W[:, e]; G ∈ R^P; a ∈ {0,1}^P         W: (d, P), G: (P,), a: (P,)
    s_{n,e} = cos(x_n, w_e);  m_{n,e} = 1[a_e σ(s_{n,e}) > σ(G_e)]  s, m: (N, P)
    k_n = Σ_e m_{n,e};  h_n = (1/k_n) Σ_e m_{n,e} E_e(x_n)            h: (N, d)
    z_n = V (x_n + h_n) + c                                          z: (N, C)
    L = L_task + α (L_div + L_simp)

Các kiểm chứng (mỗi mục là một assert, đánh số như trong tài liệu):
    [MĐ1] Gradient thật của L_task theo (W, G) bằng 0 hầu khắp nơi: L_task không đổi khi nhiễu W, G nhỏ,
          trong khi gradient STE khác 0.
    [MĐ2] Với loss phụ bản code DynMoE: ⟨∇_{w_e} L, ŵ_e⟩ = α / P với mọi e, mọi tham số. Do đó
          ||∇_{w_e} L|| ≥ α / P > 0 và phương trình ∇_W L = 0 vô nghiệm.
    [MĐ3] Bài toán tuyến tính hóa min_{||u||=1} Σ_n t_{n,e} ⟨x̂_n, u⟩ có nghiệm dạng đóng u* = −v_e/||v_e||,
          v_e = Σ_n t_{n,e} x̂_n, với t = ∂L_task/∂s (gradient STE).
    [MĐ4] u* không phải công thức tường minh của nghiệm ∇L = 0: thay ŵ_e ← u* thì v_e đổi, nên u* chỉ là
          một bước lặp điểm bất động.
    [TN]  So sánh 5 cách khởi tạo W trên bài toán đồ chơi, nhiều seed, kiểm định hoán vị dấu ghép cặp.

Chạy: python scripts/check_stationary_point.py   (CPU, khoảng 1–2 phút)
"""
from __future__ import annotations

import itertools
import json
import os
import random
import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src.gate import routing_autograd  # noqa: E402  (đúng forward/backward của code DynMoE gốc)
from src.losses import aux_loss_grad, diversity_loss, simplicity_loss  # noqa: E402

DTYPE = torch.float64


def set_seed(seed: int) -> None:
    """Cố định seed cho random, numpy, torch (CPU và CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------------------------
# Dữ liệu đồ chơi: mỗi cụm có một quy tắc gán nhãn riêng, nên định tuyến theo cụm có ích.
# ----------------------------------------------------------------------------------------------
@dataclass
class Data:
    xi: torch.Tensor   # (N, d)
    t: torch.Tensor    # (N,) nhãn lớp


def make_data(n: int, d: int, n_clusters: int, n_classes: int, gen: torch.Generator) -> tuple[Data, Data]:
    """Sinh dữ liệu train/val cùng phân phối. Trả về (train, val), mỗi tập n token."""
    mu = 3.0 * torch.randn(n_clusters, d, generator=gen, dtype=DTYPE)                 # (n_clusters, d)
    rules = torch.randn(n_clusters, n_classes, d, generator=gen, dtype=DTYPE)          # (n_clusters, C, d)

    def sample(m: int) -> Data:
        c = torch.randint(n_clusters, (m,), generator=gen)                            # (m,)
        xi = mu[c] + torch.randn(m, d, generator=gen, dtype=DTYPE)                    # (m, d)
        logits = torch.einsum('mkd,md->mk', rules[c], xi)                             # (m, C)
        return Data(xi=xi, t=logits.argmax(1))

    return sample(n), sample(n)


# ----------------------------------------------------------------------------------------------
# Mô hình: backbone tuyến tính + LayerNorm, lớp MoE top-any (đúng code DynMoE), head tuyến tính.
# ----------------------------------------------------------------------------------------------
class ToyMoE(torch.nn.Module):
    def __init__(self, d: int, P: int, n_classes: int, hidden: int, W0: torch.Tensor, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.B = torch.nn.Parameter(torch.eye(d, dtype=DTYPE) + 0.1 * torch.randn(d, d, generator=gen, dtype=DTYPE))
        self.W = torch.nn.Parameter(W0.clone().to(DTYPE))                              # (d, P)
        self.G = torch.nn.Parameter(torch.zeros(P, dtype=DTYPE))                       # (P,)
        self.register_buffer('a', torch.ones(P, dtype=DTYPE))                          # (P,)
        self.W1 = torch.nn.Parameter(torch.randn(P, hidden, d, generator=gen, dtype=DTYPE) / d ** 0.5)
        self.W2 = torch.nn.Parameter(torch.randn(P, d, hidden, generator=gen, dtype=DTYPE) / hidden ** 0.5)
        self.V = torch.nn.Parameter(torch.randn(n_classes, d, generator=gen, dtype=DTYPE) / d ** 0.5)
        self.c = torch.nn.Parameter(torch.zeros(n_classes, dtype=DTYPE))

    def embed(self, xi: torch.Tensor) -> torch.Tensor:
        """x = LN(B xi). Input (N, d), output (N, d)."""
        return F.layer_norm(xi @ self.B.T, (xi.shape[1],))

    def forward(self, xi: torch.Tensor, W: torch.Tensor | None = None, G: torch.Tensor | None = None):
        """Trả về (z, m, x). z: (N, C) logits; m: (N, P) mặt nạ; x: (N, d)."""
        W = self.W if W is None else W
        G = self.G if G is None else G
        x = self.embed(xi)                                                             # (N, d)
        m = routing_autograd(x, W, G, self.a)                                          # (N, P), giá trị {0,1}
        k = m.sum(1, keepdim=True).clamp_min(1.0)                                      # (N, 1); k=0 → h=0 như Tutel
        E = torch.einsum('pdh,nph->npd', self.W2, torch.relu(torch.einsum('phd,nd->nph', self.W1, x)))  # (N, P, d)
        h = torch.einsum('np,npd->nd', m / k, E)                                       # (N, d)
        z = (x + h) @ self.V.T + self.c                                                # (N, C)
        return z, m, x


def total_loss(model: ToyMoE, data: Data, alpha: float, W=None, G=None):
    """L = L_task + α(L_div + L_simp). Trả về (L, L_task, m, x)."""
    z, m, x = model(data.xi, W, G)
    L_task = F.cross_entropy(z, data.t)
    W_ = model.W if W is None else W
    L_aux = diversity_loss(W_, model.a) + simplicity_loss(W_)
    return L_task + alpha * L_aux, L_task, m, x


def ds_task(model: ToyMoE, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
    """t = ∂L_task/∂s (gradient STE theo cosine), shape (N, P); và x̂, shape (N, d).

    Lấy từ autograd: dùng s làm nút lá bằng cách tách W thành ŵ cố định hướng.
    """
    W = model.W.detach().clone().requires_grad_(True)
    _, L_task, _, x = total_loss(model, data, alpha=0.0, W=W)
    gW, = torch.autograd.grad(L_task, W)                                               # (d, P)
    # Theo src/gate.py: ∂L/∂w_e = (1/||w_e||) Σ_n t_{n,e}(x̂_n − s_{n,e} ŵ_e). Lấy lại t bằng bình phương tối thiểu
    # không ổn định; tính trực tiếp t qua một hàm s → L_task với mặt nạ STE.
    x_hat = F.normalize(x.detach(), dim=1)                                             # (N, d)
    W_hat = F.normalize(model.W.detach(), dim=0)                                       # (d, P)
    s = (x_hat @ W_hat).requires_grad_(True)                                           # (N, P)
    sig = torch.sigmoid(s) * model.a
    m = _sign_ste(torch.relu(sig - torch.sigmoid(model.G.detach())))                   # (N, P)
    k = m.sum(1, keepdim=True).clamp_min(1.0)
    x_ = x.detach()
    E = torch.einsum('pdh,nph->npd', model.W2, torch.relu(torch.einsum('phd,nd->nph', model.W1, x_)))
    h = torch.einsum('np,npd->nd', m / k, E)
    z = (x_ + h) @ model.V.T + model.c
    t, = torch.autograd.grad(F.cross_entropy(z, data.t), s)                           # (N, P)
    # Sanity: ráp lại ∂L/∂W từ t phải khớp autograd.
    w_norm = model.W.detach().norm(dim=0, keepdim=True)
    gW_rebuilt = (x_hat.T @ t - W_hat * (t * s.detach()).sum(0, keepdim=True)) / w_norm
    assert torch.allclose(gW, gW_rebuilt, atol=1e-10), 'ráp lại ∂L/∂W từ t không khớp autograd'
    return t.detach(), x_hat


class _SignSTEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u):
        return torch.sign(u)

    @staticmethod
    def backward(ctx, g):
        return g


_sign_ste = _SignSTEFn.apply


# ----------------------------------------------------------------------------------------------
# Khởi tạo W
# ----------------------------------------------------------------------------------------------
def init_W(method: str, d: int, P: int, seed: int, x_hat: torch.Tensor | None = None,
           model: ToyMoE | None = None, data: Data | None = None) -> torch.Tensor:
    """Trả về W0 ∈ R^{d×P}.

    orthogonal   : như DynMoE (các cột trực chuẩn).
    gaussian_raw : N(0,1) không chuẩn hóa (đề xuất của nhóm ngày 29/10), ||w_e|| ≈ √d.
    gaussian_unit: N(0,1) rồi chuẩn hóa từng cột.
    kmeans       : k-means cầu trên x̂ của backbone lúc khởi tạo (khởi tạo theo dữ liệu, không cần nhãn).
    one_step     : u* = −v_e/||v_e|| của MĐ3, tính từ W orthogonal (một bước "giải ∇L = 0" tuyến tính hóa).
    """
    gen = torch.Generator().manual_seed(seed)
    Z = torch.randn(d, P, generator=gen, dtype=DTYPE)
    if method == 'orthogonal':
        Q, R = torch.linalg.qr(Z)
        return Q * torch.sign(torch.diagonal(R))
    if method == 'gaussian_raw':
        return Z
    if method == 'gaussian_unit':
        return F.normalize(Z, dim=0)
    if method == 'kmeans':
        assert x_hat is not None
        idx = torch.randperm(x_hat.shape[0], generator=gen)[:P]
        U = x_hat[idx].T.clone()                                                       # (d, P)
        for _ in range(50):
            assign = (x_hat @ U).argmax(1)                                             # (N,)
            S = torch.zeros(d, P, dtype=DTYPE).index_add_(1, assign, x_hat.T)          # (d, P)
            empty = S.norm(dim=0) == 0
            S[:, empty] = U[:, empty]
            U = F.normalize(S, dim=0)
        return U
    if method == 'one_step':
        assert model is not None and data is not None
        t, xh = ds_task(model, data)                                                   # (N, P), (N, d)
        v = xh.T @ t                                                                   # (d, P)
        U = -F.normalize(v, dim=0)
        dead = v.norm(dim=0) < 1e-12                                                   # expert không có token: giữ nguyên
        U[:, dead] = F.normalize(model.W.detach(), dim=0)[:, dead]
        return U
    raise ValueError(method)


# ----------------------------------------------------------------------------------------------
# Các kiểm chứng
# ----------------------------------------------------------------------------------------------
def check_md1(model: ToyMoE, data: Data, alpha: float, n_trials: int = 200) -> dict:
    """[MĐ1] Gradient thật của L_task theo (W, G) = 0 hầu khắp nơi.

    Lấy r_min = min_{n,e} |a_e σ(s_{n,e}) − σ(G_e)| (khoảng cách tới biên của mặt nạ). Với nhiễu đủ nhỏ so với r_min,
    không mặt nạ nào đổi nên L_task không đổi: mọi đạo hàm theo hướng bằng 0. Nhiễu chọn eps = 0.1·r_min/√d.
    """
    gen = torch.Generator().manual_seed(123)
    with torch.no_grad():
        x = model.embed(data.xi)
        s = F.normalize(x, dim=1) @ F.normalize(model.W, dim=0)                           # (N, P)
        r_min = (model.a * torch.sigmoid(s) - torch.sigmoid(model.G)).abs().min().item()
    eps = 0.1 * r_min / model.W.shape[0] ** 0.5
    _, L0, m0, _ = total_loss(model, data, alpha)
    L0 = L0.detach()
    unchanged = 0
    for _ in range(n_trials):
        dW = eps * torch.randn(model.W.shape, generator=gen, dtype=DTYPE)
        dG = eps * torch.randn(model.G.shape, generator=gen, dtype=DTYPE)
        with torch.no_grad():
            _, L1, m1, _ = total_loss(model, data, alpha, W=model.W + dW, G=model.G + dG)
        unchanged += int(torch.equal(m0, m1) and L1.item() == L0.item())
    W = model.W.detach().clone().requires_grad_(True)
    G = model.G.detach().clone().requires_grad_(True)
    _, L_task, _, _ = total_loss(model, data, alpha, W=W, G=G)
    gW, gG = torch.autograd.grad(L_task, (W, G))
    out = {'trials': n_trials, 'L_task_unchanged': unchanged, 'r_min': r_min, 'eps': eps,
           'ste_grad_norm_W': gW.norm().item(), 'ste_grad_norm_G': gG.norm().item()}
    assert unchanged == n_trials, out
    assert gW.norm() > 0 and gG.norm() > 0, out
    return out


def check_md2(model: ToyMoE, data: Data, alpha: float) -> dict:
    """[MĐ2] ⟨∇_{w_e}L, ŵ_e⟩ = α/P và ||∇_{w_e}L|| ≥ α/P."""
    P = model.W.shape[1]
    W = model.W.detach().clone().requires_grad_(True)
    L, _, _, _ = total_loss(model, data, alpha, W=W)
    gW, = torch.autograd.grad(L, W)                                                    # (d, P)
    radial = (gW * F.normalize(W.detach(), dim=0)).sum(0)                              # (P,)
    # Đối chiếu thêm công thức tường minh của loss phụ (src/losses.aux_loss_grad).
    W2 = model.W.detach().clone().requires_grad_(True)
    L_aux = diversity_loss(W2, model.a) + simplicity_loss(W2)
    g_aux, = torch.autograd.grad(L_aux, W2)
    assert torch.allclose(g_aux, aux_loss_grad(model.W.detach(), model.a), atol=1e-12)
    out = {'alpha_over_P': alpha / P, 'radial_min': radial.min().item(), 'radial_max': radial.max().item(),
           'grad_col_norm_min': gW.norm(dim=0).min().item()}
    assert torch.allclose(radial, torch.full_like(radial, alpha / P), atol=1e-12), out
    assert gW.norm(dim=0).min() >= alpha / P - 1e-12, out
    return out


def check_md3_md4(model: ToyMoE, data: Data, n_random: int = 20000) -> dict:
    """[MĐ3] u* = −v/||v|| là nghiệm của bài toán tuyến tính hóa trên mặt cầu. [MĐ4] u* không là điểm bất động."""
    t, x_hat = ds_task(model, data)                                                    # (N, P), (N, d)
    v = x_hat.T @ t                                                                    # (d, P)
    e = int(v.norm(dim=0).argmax())                                                    # expert có tín hiệu mạnh nhất
    u_star = -v[:, e] / v[:, e].norm()                                                 # (d,)
    f = lambda u: (x_hat @ u) @ t[:, e]                                                # Σ_n t_{n,e}⟨x̂_n, u⟩
    gen = torch.Generator().manual_seed(7)
    U = F.normalize(torch.randn(n_random, x_hat.shape[1], generator=gen, dtype=DTYPE), dim=1)
    f_rand_min = (U @ x_hat.T @ t[:, e]).min().item()
    f_star = f(u_star).item()
    assert abs(f_star + v[:, e].norm().item()) < 1e-10                                 # f(u*) = −||v||
    assert f_star <= f_rand_min + 1e-12
    riem = v[:, e] - (v[:, e] @ u_star) * u_star                                       # (I − u uᵀ)∇f
    assert riem.norm() < 1e-10
    # MĐ4: đặt w_e ← u* rồi tính lại v'.
    with torch.no_grad():
        W_backup = model.W.detach().clone()
        model.W[:, e] = u_star
    t2, x_hat2 = ds_task(model, data)
    v2 = x_hat2.T @ t2
    cos_fp = (F.normalize(-v2[:, e], dim=0) @ u_star).item()
    with torch.no_grad():
        model.W.copy_(W_backup)
    out = {'expert': e, 'f_star': f_star, 'f_random_min': f_rand_min, 'riemannian_grad_norm': riem.norm().item(),
           'cos(u*, -v(u*)/||v(u*)||)': cos_fp}
    assert cos_fp < 1 - 1e-6, out                                                      # không phải điểm bất động
    return out


def train(model: ToyMoE, train_data: Data, val_data: Data, alpha: float, steps: int, lr: float) -> dict:
    """Adam full-batch trên toàn bộ tham số. Ghi min_t min_e ||∇_{w_e}L|| để đối chiếu MĐ2."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    P = model.W.shape[1]
    min_col_grad = float('inf')
    for _ in range(steps):
        opt.zero_grad()
        L, _, _, _ = total_loss(model, train_data, alpha)
        L.backward()
        min_col_grad = min(min_col_grad, model.W.grad.norm(dim=0).min().item())
        opt.step()
    with torch.no_grad():
        Ltr, Ltr_task, mtr, _ = total_loss(model, train_data, alpha)
        z, mval, _ = model(val_data.xi)
        acc = (z.argmax(1) == val_data.t).double().mean().item()
        Lval = F.cross_entropy(z, val_data.t).item()
    assert min_col_grad >= alpha / P - 1e-12
    return {'train_L': Ltr.item(), 'train_L_task': Ltr_task.item(), 'val_L_task': Lval, 'val_acc': acc,
            'mean_k_val': mval.sum(1).mean().item(), 'min_col_grad_norm': min_col_grad,
            'mean_w_norm': model.W.norm(dim=0).mean().item()}


def sign_flip_pvalue(diff: np.ndarray) -> float:
    """Kiểm định hoán vị dấu hai phía cho trung bình hiệu ghép cặp."""
    obs = abs(diff.mean())
    flips = np.array(list(itertools.product([-1, 1], repeat=len(diff))))
    return float((np.abs((flips * diff).mean(1)) >= obs - 1e-15).mean())


def main() -> None:
    d, P, C, hidden, n, n_clusters = 32, 8, 4, 16, 2048, 8
    alpha, steps, lr = 0.01, 300, 3e-3
    seeds = list(range(8))
    methods = ['orthogonal', 'gaussian_raw', 'gaussian_unit', 'kmeans', 'one_step']
    report: dict = {'config': dict(d=d, P=P, C=C, hidden=hidden, n=n, n_clusters=n_clusters, alpha=alpha,
                                   steps=steps, lr=lr, seeds=seeds)}

    # Các mệnh đề: kiểm tại seed 0, ở lúc khởi tạo và sau 100 bước train.
    set_seed(0)
    tr, va = make_data(n, d, n_clusters, C, torch.Generator().manual_seed(1000))
    model = ToyMoE(d, P, C, hidden, init_W('orthogonal', d, P, 0), seed=0)
    report['MD1_init'] = check_md1(model, tr, alpha)
    report['MD2_init'] = check_md2(model, tr, alpha)
    report['MD3_MD4_init'] = check_md3_md4(model, tr)
    train(model, tr, va, alpha, 100, lr)
    report['MD1_after100'] = check_md1(model, tr, alpha)
    report['MD2_after100'] = check_md2(model, tr, alpha)
    report['MD3_MD4_after100'] = check_md3_md4(model, tr)

    # Thực nghiệm khởi tạo.
    results = {mth: [] for mth in methods}
    for seed in seeds:
        tr, va = make_data(n, d, n_clusters, C, torch.Generator().manual_seed(1000 + seed))
        for mth in methods:
            set_seed(seed)
            base = ToyMoE(d, P, C, hidden, init_W('orthogonal', d, P, seed), seed=seed)
            if mth in ('kmeans',):
                with torch.no_grad():
                    xh = F.normalize(base.embed(tr.xi), dim=1)
                W0 = init_W(mth, d, P, seed, x_hat=xh)
            elif mth == 'one_step':
                W0 = init_W(mth, d, P, seed, model=base, data=tr)
            else:
                W0 = init_W(mth, d, P, seed)
            with torch.no_grad():
                base.W.copy_(W0)
                L0 = total_loss(base, tr, alpha)[1].item()
            r = train(base, tr, va, alpha, steps, lr)
            r['init_L_task'] = L0
            results[mth].append(r)

    summary = {}
    ref = np.array([r['val_acc'] for r in results['orthogonal']])
    ref_init = np.array([r['init_L_task'] for r in results['orthogonal']])
    for mth in methods:
        acc = np.array([r['val_acc'] for r in results[mth]])
        vL = np.array([r['val_L_task'] for r in results[mth]])
        iL = np.array([r['init_L_task'] for r in results[mth]])
        summary[mth] = {
            'init_L_task': f'{iL.mean():.4f} ± {iL.std(ddof=1):.4f}',
            'val_L_task': f'{vL.mean():.4f} ± {vL.std(ddof=1):.4f}',
            'val_acc': f'{100 * acc.mean():.2f} ± {100 * acc.std(ddof=1):.2f}',
            'delta_acc_vs_orth': f'{100 * (acc - ref).mean():+.2f}',
            'p_acc_vs_orth': sign_flip_pvalue(acc - ref) if mth != 'orthogonal' else None,
            'delta_initL_vs_orth': f'{(iL - ref_init).mean():+.4f}',
            'mean_k_val': f"{np.mean([r['mean_k_val'] for r in results[mth]]):.2f}",
            'mean_w_norm_end': f"{np.mean([r['mean_w_norm'] for r in results[mth]]):.3f}",
            'min_col_grad_norm': f"{min(r['min_col_grad_norm'] for r in results[mth]):.2e}",
        }
    report['init_experiment'] = summary
    print(json.dumps(report, indent=2, ensure_ascii=False))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'tables',
                       'check_stationary_point.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print('ALL ASSERTS PASSED; saved', os.path.normpath(out))


if __name__ == '__main__':
    main()
