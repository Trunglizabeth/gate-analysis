"""Kiểm chứng các điểm mở khi đối chiếu DynMoE (commit 4927232). Chạy trên CPU, float64."""
import sys, importlib.util
import torch
import torch.nn.functional as F

REPO = sys.argv[1] if len(sys.argv) > 1 else 'DynMoE/EMoE/tutel/tutel'  # thư mục tutel/tutel của repo DynMoE
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
losses = load('losses', f'{REPO}/impls/losses.py')
gate_mod = load('gate', f'{REPO}/gates/gated_multi_gate.py')

torch.set_default_dtype(torch.float64)
d, P = 64, 16                       # P = kích thước pool (max_expert_num)
ok = lambda a, b: torch.allclose(a, b, atol=1e-10, rtol=1e-8)

# ---------- 1. Loss phụ: code DynMoE vs công thức tay ----------
def hand_loss(W, m):
    What = W / W.norm(dim=0, keepdim=True)
    C = What.T @ What
    off = (1 - torch.eye(P)) * torch.outer(m, m)
    L_div = torch.sqrt((off * C**2).sum())
    L_simp = W.norm(dim=0).mean()
    return L_div, L_simp

def hand_grad(W, m):
    norms = W.norm(dim=0, keepdim=True); What = W / norms
    C = What.T @ What
    L_div = torch.sqrt(((1 - torch.eye(P)) * torch.outer(m, m) * C**2).sum())
    G = torch.zeros_like(W)
    for e in range(P):
        v = sum(m[j] * C[e, j] * What[:, j] for j in range(P) if j != e)
        proj = v - (What[:, e] @ v) * What[:, e]                       # (I - ŵŵᵀ) v
        G[:, e] = 2 * m[e] / (L_div * norms[0, e]) * proj             # diversity
        G[:, e] += What[:, e] / P                                     # simplicity
    return G

torch.manual_seed(0)
W = torch.randn(d, P, requires_grad=True)
m = torch.zeros(P); m[:9] = 1                                        # 9 expert đang bật như log
L_code = losses.diverse_and_simple_gate_loss(None, None, W, m)
L_div, L_simp = hand_loss(W, m)
L_code.backward()
print('[1a] Giá trị loss khớp:', ok(L_code, L_div + L_simp), f'(code={L_code.item():.6f})')
print('[1b] Gradient khớp công thức tay:', ok(W.grad, hand_grad(W.detach(), m)))
print('[1c] Gradient diversity của expert tắt = 0, simplicity của expert tắt =',
      f'{W.grad[:, 12].norm().item():.6f} (≈ 1/16 = {1/16:.6f})')
print('[1d] Tổng gradient vuông góc với w_e trừ phần simplicity:',
      ok(((W.grad - W.detach() / W.detach().norm(dim=0) / P) * W.detach()).sum(0), torch.zeros(P)))
# Bình phương hay không, chuẩn Frobenius hay phổ
A = ((W / W.norm(dim=0)).T @ (W / W.norm(dim=0)) - torch.eye(P)) * torch.outer(m, m)
print('[1e] Diversity = Frobenius (không bình phương):', ok(L_div, torch.linalg.matrix_norm(A, 'fro')),
      '| = chuẩn phổ?', ok(L_div, torch.linalg.matrix_norm(A, 2)))

# Khởi tạo trực giao của DynMoE: diversity = 0 → gradient tại điểm không khả vi
Wo = torch.nn.init.orthogonal_(torch.empty(P, d)).T.contiguous().requires_grad_(True)
Lo = losses.diverse_and_simple_gate_loss(None, None, Wo, m); Lo.backward()
print('[1f] Khởi tạo trực giao: diversity =', f'{(Lo - Wo.norm(dim=0).mean()).item():.2e},',
      'gradient có NaN:', bool(torch.isnan(Wo.grad).any()))
print('     Độ dài cột khởi tạo trực giao:', Wo.detach().norm(dim=0)[:3].tolist())

# ---------- 2. Gate: forward, κ_e ----------
torch.manual_seed(1)
g = gate_mod.GAMoEGate(model_dim=d, num_global_experts=9, fp32_gate=True, max_expert_num=P, adaptive_experts=True)
with torch.no_grad():
    g.gates.data = torch.randn(P) * 0.3
x = torch.randn(32, d)
g.train()
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    out, k = g(x)
print('[2a] Đầu ra gate nhị phân {0,1}:', set(out.unique().tolist()) <= {0.0, 1.0},
      '| expert ngoài pool luôn 0:', bool((out[:, 9:] == 0).all()))
up = torch.randn_like(out); (out * up).sum().backward()
r = torch.sigmoid(F.normalize(x, dim=1) @ F.normalize(g.sim_matrix, dim=0)) * g.experts_mask - torch.sigmoid(g.gates)
m_mat = (r > 0).double()
# gradient theo G_e với STE κ=m: -Σ_n up_ne m_ne σ'(G_e)
sg = torch.sigmoid(g.gates.detach()); expect_G = -(up * m_mat).sum(0) * sg * (1 - sg)
print('[2b] ∂/∂G khớp κ_e = m_e:', ok(g.gates.grad, expect_G),
      '| khớp κ_e = 1 (paper)?', ok(g.gates.grad, -up.sum(0) * sg * (1 - sg)))

# ---------- 3. Trọng số kết hợp (logic extract_critical, generalized_fast_dispatch.py:165-208) ----------
def combine_weights(scores, top_k, normalize_gate=True):
    K = scores.size(1); top_k = [int(t) for t in top_k]; max_top_k = max(top_k)
    idx = [torch.topk(scores[i], top_k[i]).indices for i in range(len(scores))]
    idx = torch.nn.utils.rnn.pad_sequence(idx, True, padding_value=K)
    ind_s = [x.view(-1) for x in idx.chunk(max_top_k, dim=1)]
    masks = [losses._one_hot_with_dtype_and_padding(x, K, scores.dtype) for x in ind_s]
    gates_s = [(scores * x).sum(1) for x in masks]
    if max_top_k > 1 and normalize_gate:
        den = torch.clamp(sum(gates_s), min=torch.finfo(gates_s[0].dtype).eps)
        gates_s = [x / den for x in gates_s]
    Wt = torch.zeros_like(scores)
    for x, gs in zip(masks, gates_s):
        Wt += x * gs.unsqueeze(1)
    return Wt
scores = out.detach()
Wt = combine_weights(scores, k)
kk = scores.sum(1)
print('[3a] Train: trọng số = m_e / k với token có k ≥ 1:',
      ok(Wt[kk > 0], scores[kk > 0] / kk[kk > 0, None]))
s0 = torch.zeros(3, P); s0[0, :3] = 1; s0[1, :1] = 1               # token 2 có k = 0
print('[3b] Train: token có k=0 nhận trọng số toàn 0 (đầu ra MoE = 0):',
      bool((combine_weights(s0, s0.sum(1))[2] == 0).all()))
# Eval: token không chọn expert nào
g.eval()
xe = torch.randn(64, d)
with contextlib.redirect_stdout(io.StringIO()):
    oe, ke = g(xe)
r_e = torch.sigmoid(F.normalize(xe, dim=1) @ F.normalize(g.sim_matrix, dim=0)).detach() * g.experts_mask
zero_tok = ((r_e - torch.sigmoid(g.gates.detach())) > 0).sum(1) == 0
We = combine_weights(oe.detach(), ke)
if zero_tok.any():
    i = int(zero_tok.nonzero()[0]); j = int(We[i].nonzero()[0])
    print(f'[3c] Eval: token k=0 chọn đúng 1 expert = argmax σ(s):', We[i].count_nonzero().item() == 1 and j == int(r_e[i].argmax()),
          f'| trọng số = {We[i, j].item():.4f} (σ(s)={r_e[i, j].item():.4f}; max_top_k batch = {int(max(ke))})')
else:
    print('[3c] Không có token k=0 trong batch thử')

# ---------- 4. Seed: torch.manual_seed(1) trong gate ----------
def after_gate(seed):
    torch.manual_seed(seed)                 # thay cho set_seed(seed) của script
    head = torch.randn(3)                    # ví dụ: khởi tạo classifier head (trước khi chuyển MoE)
    gate_mod.GAMoEGate(model_dim=d, num_global_experts=8, max_expert_num=P)  # bert_to_MoE
    drop = (torch.rand(5) > 0.1).int()       # ví dụ: dropout mask / thứ tự xáo trộn dữ liệu
    perm = torch.randperm(8)
    return head, drop, perm
h0, d0, p0 = after_gate(0); h1, d1, p1 = after_gate(1)
print('[4a] Trước khi tạo gate, seed 0 và 1 khác nhau:', not torch.equal(h0, h1))
print('[4b] Sau khi tạo gate, dropout/xáo trộn giống hệt nhau giữa seed 0 và 1:',
      torch.equal(d0, d1) and torch.equal(p0, p1), '| perm =', p0.tolist(), p1.tolist())

# ---------- 5. Khởi tạo: trực giao vs Gaussian chuẩn hóa (d = 1024) ----------
D = 1024
Wo = torch.nn.init.orthogonal_(torch.empty(P, D)).T
Wg = F.normalize(torch.randn(P, D), dim=1).T
Wr = torch.randn(D, P)
cos = lambda M: (F.normalize(M, dim=0).T @ F.normalize(M, dim=0) - torch.eye(P)).abs().max().item()
print(f'[5] Độ dài cột: trực giao {Wo.norm(dim=0).mean():.3f}, Gaussian chuẩn hóa {Wg.norm(dim=0).mean():.3f}, '
      f'N(0,1) gốc {Wr.norm(dim=0).mean():.2f}')
print(f'    max |cos| giữa 2 cột: trực giao {cos(Wo):.1e}, Gaussian chuẩn hóa {cos(Wg):.3f}')

# ---------- bổ sung ----------
Wo2 = torch.nn.init.orthogonal_(torch.empty(P, D)).T.contiguous().requires_grad_(True)
mm = torch.zeros(P); mm[:8] = 1
losses.diverse_and_simple_gate_loss(None, None, Wo2, mm).backward()
gdiv = Wo2.grad - Wo2.detach() / Wo2.detach().norm(dim=0) / P
print(f'[1g] Khởi tạo trực giao: chuẩn gradient diversity của 1 expert đang bật = {gdiv[:, 0].norm():.3f}'
      ' (L_div ≈ 0 nhưng gradient không nhỏ: điểm không khả vi)')
with torch.no_grad():
    g.gates.data[:] = 3.0                      # ngưỡng σ(3)=0.95 → hầu hết token k=0
with contextlib.redirect_stdout(io.StringIO()):
    oe, ke = g(xe)
r_e = torch.sigmoid(F.normalize(xe, dim=1) @ F.normalize(g.sim_matrix, dim=0)).detach() * g.experts_mask
We = combine_weights(oe.detach(), ke)
i = 0; j = int(We[i].nonzero()[0])
print(f'[3c] Eval, batch toàn token k=0: chọn 1 expert = argmax:', We[i].count_nonzero().item() == 1 and j == int(r_e[i].argmax()),
      f'| trọng số = {We[i, j].item():.4f}, σ(s) = {r_e[i, j].item():.4f}, max_top_k = {int(max(ke))}')
mix = torch.cat([oe.detach()[:3], torch.zeros(1, P)]); mix[3, :2] = 1   # thêm 1 token có k=2
kmix = torch.cat([ke[:3], torch.tensor([2], dtype=ke.dtype)])
Wm = combine_weights(mix, kmix)
print(f'[3d] Eval, batch có token k≥2: trọng số của token k=0 = {Wm[0][Wm[0] > 0].tolist()} (bị chuẩn hóa thành 1, không còn σ(s))')
