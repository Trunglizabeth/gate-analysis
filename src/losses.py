"""Loss phụ của router (diversity + simplicity) theo công thức nhóm đã chốt (bản code DynMoE).

Ký hiệu: W = sim_matrix (d x P), P = kích thước pool, a = experts_mask (P), ŵ_e = w_e / ||w_e||.

    L_div  = ( sum_{i != j} a_i a_j (ŵ_iᵀ ŵ_j)^2 )^{1/2}      (chuẩn Frobenius, không bình phương)
    L_simp = (1/P) sum_{e=1}^{P} ||w_e||                         (trung bình trên toàn pool)

File này chỉ phụ thuộc torch: notebook chép nó vào tutel/impls/group_losses.py và
ghi đè `losses.diverse_and_simple_gate_loss` của Tutel.

Ablation thành phần (Việc 5): biến môi trường DYNMOE_AUX_COMPONENTS = 'both' (mặc định, như DynMoE) | 'div' | 'simp',
đọc mỗi lần gọi. Hệ số α nằm ngoài file này (--aux_loss_weight của trainer).
"""
import os

import torch
import torch.nn.functional as F

GROUP_LOSSES_VERSION = 'group-losses-v1'


def diversity_loss(W, a):
    """L_div. Bỏ đường chéo một cách tường minh (Tutel để nó tự triệt tiêu, lệch ~1e-7)."""
    P = W.shape[1]
    W_hat = F.normalize(W, dim=0)
    C = W_hat.T @ W_hat
    a = a.to(W.dtype)
    off = (1.0 - torch.eye(P, dtype=W.dtype, device=W.device)) * torch.outer(a, a)
    # matrix_norm có backward bằng 0 tại điểm 0 (ví dụ khi pool chỉ còn 1 expert), không ra NaN.
    return torch.linalg.matrix_norm(C * off)


def simplicity_loss(W):
    """L_simp: mẫu số là P (cả expert ngoài pool), giống code DynMoE."""
    return W.norm(dim=0).mean()


AUX_COMPONENTS = ('both', 'div', 'simp')


def aux_components():
    """(c_div, c_simp) theo DYNMOE_AUX_COMPONENTS."""
    name = os.environ.get('DYNMOE_AUX_COMPONENTS', 'both')
    assert name in AUX_COMPONENTS, f'DYNMOE_AUX_COMPONENTS không hợp lệ: {name}'
    return {'both': (1.0, 1.0), 'div': (1.0, 0.0), 'simp': (0.0, 1.0)}[name]


def diverse_and_simple_gate_loss(scores_w_noise, top_ids, gates, expert_mask):
    """Cùng chữ ký với tutel.impls.losses.diverse_and_simple_gate_loss.

    `gates` ở đây là sim_matrix (d x P), `expert_mask` là a (P). Hai tham số đầu không dùng.
    Mặc định trả về L_div + L_simp như DynMoE; xem DYNMOE_AUX_COMPONENTS ở đầu file.
    """
    c_div, c_simp = aux_components()
    loss = 0.0
    if c_div:
        loss = loss + c_div * diversity_loss(gates, expert_mask)
    if c_simp:
        loss = loss + c_simp * simplicity_loss(gates)
    return loss


@torch.no_grad()
def aux_loss_grad(W, a):
    """Gradient tường minh của L_div + L_simp theo W (dùng để kiểm chứng và trong phần lý thuyết).

    ∂L_div/∂w_e  = 2 a_e / (L_div ||w_e||) · (I − ŵ_e ŵ_eᵀ) · sum_{j≠e} a_j (ŵ_eᵀŵ_j) ŵ_j
    ∂L_simp/∂w_e = ŵ_e / P
    """
    P = W.shape[1]
    norms = W.norm(dim=0, keepdim=True)
    W_hat = W / norms
    a = a.to(W.dtype)
    C = W_hat.T @ W_hat
    off = (1.0 - torch.eye(P, dtype=W.dtype, device=W.device)) * torch.outer(a, a)
    L_div = torch.sqrt(((C * off) ** 2).sum())
    V = W_hat @ (C * off)                                   # cột e: sum_j a_e a_j c_ej ŵ_j
    V = V - W_hat * (W_hat * V).sum(0, keepdim=True)        # chiếu vuông góc với ŵ_e
    grad_div = torch.zeros_like(W) if L_div == 0 else 2.0 * V / (L_div * norms)
    return grad_div + W_hat / P
