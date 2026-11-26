"""Gate top-any của nhóm. Thay thế tutel/gates/gated_multi_gate.py, giữ nguyên giao diện GAMoEGate.

Khác với gate gốc của DynMoE (commit 4927232):
  1. Backward của router viết theo công thức của nhóm (kappa_e = m_e), không dùng autograd qua ReLU + sign.
     Chế độ 'autograd' giữ đúng cách của code gốc để đối chiếu trong test.
  2. Khởi tạo sim_matrix chọn được: 'orthogonal' hoặc 'gaussian' (chuẩn hóa từng cột), nhân hệ số độ dài c.
     Dùng torch.Generator riêng theo seed; KHÔNG gọi torch.manual_seed(1) như bản gốc.
  3. Lúc eval, token không chọn expert nào (k = 0) được gán one-hot tại argmax_e a_e·σ(s_e),
     nên trọng số kết hợp luôn bằng 1, không phụ thuộc batch. Chế độ 'original' giữ cách của code gốc.
  4. Có thể lưu lại s, ngưỡng σ(G), a, mask của lần forward gần nhất để ghi log (keep_routing).

Cấu hình qua biến môi trường (Tutel tạo gate với tham số cố định nên không truyền thêm được):
  DYNMOE_GATE_INIT        'orthogonal' | 'gaussian'          (mặc định 'orthogonal')
  DYNMOE_GATE_INIT_SCALE  độ dài mỗi cột c                   (mặc định 1.0)
  DYNMOE_GATE_INIT_SEED   seed khởi tạo                      (mặc định 0)
  DYNMOE_GATE_BACKWARD    'formula' | 'autograd'             (mặc định 'formula')
  DYNMOE_GATE_EVAL_K0     'argmax_weight1' | 'original'      (mặc định 'argmax_weight1')
  DYNMOE_GATE_VERBOSE     '1' để in Average Top K như bản gốc

File chỉ phụ thuộc torch.
"""
import os

import torch
import torch.nn.functional as F

GROUP_GATE_VERSION = 'group-gate-v1'


class TopAnyRouting(torch.autograd.Function):
    """m_{n,e} = 1[a_e σ(s_{n,e}) > σ(G_e)], s_{n,e} = cos(x_n, w_e). Backward theo công thức, kappa_e = m_e.

    Gọi g_{n,e} là gradient truyền về m_{n,e}. Khi đó (q = g ⊙ m, t = q ⊙ a ⊙ σ'(s)):
        ∂L/∂w_e = (1/||w_e||) Σ_n t_{n,e} (x̂_n − s_{n,e} ŵ_e)
        ∂L/∂G_e = −σ'(G_e) Σ_n q_{n,e}
        ∂L/∂x_n = (1/||x_n||) Σ_e t_{n,e} (ŵ_e − s_{n,e} x̂_n)
    """

    @staticmethod
    def forward(ctx, x, W, G, a):
        x_norm = x.norm(dim=1, keepdim=True).clamp_min(1e-12)
        w_norm = W.norm(dim=0, keepdim=True).clamp_min(1e-12)
        x_hat, W_hat = x / x_norm, W / w_norm
        s = x_hat @ W_hat
        sig_s, sig_G = torch.sigmoid(s), torch.sigmoid(G)
        m = (a * sig_s - sig_G > 0).to(x.dtype)
        ctx.save_for_backward(x_hat, x_norm, W_hat, w_norm, s, sig_s, sig_G, a, m)
        return m

    @staticmethod
    def backward(ctx, g):
        x_hat, x_norm, W_hat, w_norm, s, sig_s, sig_G, a, m = ctx.saved_tensors
        q = g * m                                   # kappa_e = m_e
        t = q * a * sig_s * (1.0 - sig_s)           # ∂L/∂s
        grad_x = grad_W = grad_G = None
        if ctx.needs_input_grad[0]:
            grad_x = (t @ W_hat.T - x_hat * (t * s).sum(1, keepdim=True)) / x_norm
        if ctx.needs_input_grad[1]:
            grad_W = (x_hat.T @ t - W_hat * (t * s).sum(0, keepdim=True)) / w_norm
        if ctx.needs_input_grad[2]:
            grad_G = -q.sum(0) * sig_G * (1.0 - sig_G)
        return grad_x, grad_W, grad_G, None


class _SignSTE(torch.autograd.Function):
    """Giống GAMoEGateBackward của code gốc: forward = sign, backward = đồng nhất."""

    @staticmethod
    def forward(ctx, scores):
        return torch.sign(scores)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def routing_autograd(x, W, G, a):
    """Đúng cách tính của code gốc (ReLU rồi sign với STE); dùng để đối chiếu."""
    logits = torch.sigmoid(F.normalize(x, dim=1) @ F.normalize(W, dim=0)) * a
    return _SignSTE.apply(F.relu(logits - torch.sigmoid(G)))


def init_router_matrix(model_dim, pool_size, method='orthogonal', scale=1.0, seed=0):
    """Trả về W (model_dim x pool_size), mỗi cột có độ dài đúng bằng `scale`.

    orthogonal: các cột trực giao (QR của ma trận Gaussian). gaussian: Gaussian rồi chuẩn hóa từng cột.
    Dùng Generator riêng: không đụng tới RNG toàn cục của torch.
    """
    assert pool_size <= model_dim, 'Cần pool_size <= model_dim để các cột trực giao.'
    gen = torch.Generator().manual_seed(int(seed))
    Z = torch.randn(model_dim, pool_size, generator=gen, dtype=torch.float64)
    if method == 'orthogonal':
        Q, R = torch.linalg.qr(Z)
        W = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)
    elif method == 'gaussian':
        W = F.normalize(Z, dim=0)
    else:
        raise ValueError(f'DYNMOE_GATE_INIT không hợp lệ: {method}')
    return (W * float(scale)).to(torch.float32).contiguous()


class GAMoEGate(torch.nn.Module):
    def __init__(self, model_dim, num_global_experts, fp32_gate=False, max_expert_num=64,
                 adaptive_experts=False, **options):
        super().__init__()
        for opt in options:
            if opt not in ('capacity_factor', 'gate_noise', 'normalize_one_score_gate'):
                raise Exception('Unrecognized argument provided to Gating module: %s' % opt)

        self.init_method = os.environ.get('DYNMOE_GATE_INIT', 'orthogonal')
        self.init_scale = float(os.environ.get('DYNMOE_GATE_INIT_SCALE', '1.0'))
        self.init_seed = int(os.environ.get('DYNMOE_GATE_INIT_SEED', '0'))
        self.backward_mode = os.environ.get('DYNMOE_GATE_BACKWARD', 'formula')
        self.eval_k0_rule = os.environ.get('DYNMOE_GATE_EVAL_K0', 'argmax_weight1')
        self.verbose = os.environ.get('DYNMOE_GATE_VERBOSE', '0') == '1'
        assert self.backward_mode in ('formula', 'autograd'), self.backward_mode
        assert self.eval_k0_rule in ('argmax_weight1', 'original'), self.eval_k0_rule
        assert self.init_scale > 0

        W = init_router_matrix(model_dim, max_expert_num, self.init_method, self.init_scale, self.init_seed)
        # Giữ đúng tên tham số của bản gốc để Tutel (thêm/bớt expert) và state_dict dùng được.
        self.register_parameter('sim_matrix', torch.nn.Parameter(W, requires_grad=True))
        self.register_parameter('gates', torch.nn.Parameter(torch.zeros(max_expert_num), requires_grad=True))
        self.register_parameter('experts_mask', torch.nn.Parameter(torch.zeros(max_expert_num), requires_grad=False))
        self.experts_mask.data[:num_global_experts] = 1.0

        self.expert_num = num_global_experts
        self.fp32_gate = fp32_gate
        self.max_expert_num = max_expert_num
        self.adaptive_top_k = True
        self.adaptive_experts = adaptive_experts
        self.top_k = 0
        self.normalize_gate = options.get('normalize_one_score_gate', False)
        self.capacity_factor = 0.0  # luôn dùng capacity thích nghi, không bỏ token
        self.gate_noise = 0.0
        self.enable_softmax_logits = False

        self.keep_routing = False   # RouterMonitor bật lên để ghi log
        self.last_routing = None

    def forward(self, x):
        if self.fp32_gate:
            x, W, G = x.float(), self.sim_matrix.float(), self.gates.float()
        else:
            W, G = self.sim_matrix, self.gates
        a = self.experts_mask.detach().to(x.dtype)

        if self.backward_mode == 'formula':
            m = TopAnyRouting.apply(x, W, G, a)
        else:
            m = routing_autograd(x, W, G, a)
        k_raw = m.detach().sum(dim=1).to(torch.int)
        m_raw = m

        need_scores = self.keep_routing or (not self.training and bool((k_raw == 0).any()))
        if need_scores:
            with torch.no_grad():
                s = F.normalize(x.detach(), dim=1) @ F.normalize(W.detach(), dim=0)
                soft = torch.sigmoid(s) * a

        top_k = k_raw
        if not self.training:
            zero = k_raw == 0
            if bool(zero.any()):
                if self.eval_k0_rule == 'argmax_weight1':
                    onehot = F.one_hot(soft.argmax(dim=1), self.max_expert_num).to(m.dtype)
                    m = torch.where(zero.unsqueeze(1), onehot, m)
                else:  # 'original': giống dòng 79 của code gốc, trọng số phụ thuộc batch
                    m = torch.where(zero.unsqueeze(1), soft, m)
            top_k = torch.clamp(k_raw, min=1)

        if self.keep_routing:
            self.last_routing = {
                's': s, 'threshold': torch.sigmoid(G.detach()), 'a': a,
                'm': m_raw.detach(), 'k': k_raw, 'training': self.training,
            }
        if self.verbose:
            print('Average Top K is {}, max is {}'.format(float(top_k.float().mean()), int(top_k.max())))
        return m, top_k

    def add_experts(self, global_rank, expert_local_rank, world_size):
        assert world_size % self.max_expert_num == 0, "the capacity of the expert pool should be the integral multiply of world size"
        num_experts_per_rank = self.max_expert_num // world_size
        self.experts_mask[global_rank * num_experts_per_rank + expert_local_rank] = 1.0

    def remove_experts(self, global_rank, expert_local_rank, world_size):
        assert world_size % self.max_expert_num == 0, "the capacity of the expert pool should be the integral multiply of world size"
        num_experts_per_rank = self.max_expert_num // world_size
        self.experts_mask[global_rank * num_experts_per_rank + expert_local_rank] = 0.0


Gate = GAMoEGate
