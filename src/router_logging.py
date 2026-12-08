"""Ghi log router làm bằng chứng cho phần lý thuyết.

Trả lời các câu hỏi:
  * Với mỗi token, expert nào có trọng số 0 và vì sao (s_{n,e} so với ngưỡng G_e)?
  * Bao nhiêu token có k = 0 (không nhận gradient, chỉ cơ chế thêm expert xử lý được)?
  * Độ dài ||w_e|| thay đổi thế nào; gradient task có thật sự vuông góc với w_e không;
    rho = ||∇ task|| / ||α ∇ aux|| bằng bao nhiêu?

Dùng với gate của nhóm (src/gate.py): gate lưu s, ngưỡng, a, mask của lần forward gần nhất
(`keep_routing`), monitor đọc qua forward hook. Không thay đổi kết quả tính toán của mô hình.

Cách dùng trong vòng train (xem bản vá trainer trong notebook):
    monitor = RouterMonitor(model, layers=[10], aux_weight=0.01, output_dir=run_dir)
    monitor.set_batch(batch, 'train');   outputs = model(**batch); ...; backward
    monitor.on_after_backward(loss_scale)              # trước optimizer.step()
    monitor.set_batch(batch, 'val')                    # trong vòng eval
    monitor.set_batch(batch, 'holdout', capture=True)  # lưu chi tiết token của vài mẫu đầu
    row['router'] = monitor.end_epoch(epoch)
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

ROUTER_LOGGING_VERSION = 'router-logging-v1'


def _default_aux_parts():
    """(diversity_loss, simplicity_loss, aux_components) cùng nguồn với loss đang train."""
    try:
        from tutel.impls.group_losses import aux_components, diversity_loss, simplicity_loss
    except ImportError:
        from losses import aux_components, diversity_loss, simplicity_loss
    return diversity_loss, simplicity_loss, aux_components


def _cos(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return float((a * b).sum()) / (na * nb) if na > 0 and nb > 0 else float('nan')


def _mean(values):
    vals = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(vals)) if vals else None


EXPERT_TENSORS = ('batched_fc1_w', 'batched_fc1_bias', 'batched_fc2_w', 'batched_fc2_bias')


def find_moe_layers(model, layers):
    base = getattr(model, 'module', model)
    return {int(i): base.bert.encoder.layer[int(i)].mlp for i in layers}


@torch.no_grad()
def expert_divergence(experts, mask, init):
    """Expert tách khỏi nhau bao nhiêu (mọi expert bắt đầu là cùng một bản sao FFN).

    init: {tên tensor: tensor của một expert lúc khởi tạo}. Trả về khoảng cách tương đối
    ||θ_e − θ_init|| / ||θ_init|| cho mỗi expert đang bật và ||θ_e − θ_f|| / ||θ_init|| giữa các cặp đang bật.
    """
    ref = math.sqrt(sum(float(t.float().square().sum()) for t in init.values()))
    active = [int(e) for e in torch.nonzero(mask.cpu() > 0.5, as_tuple=False).view(-1).tolist()]
    tensors = {n: getattr(experts, n).detach() for n in EXPERT_TENSORS}
    # Bản chụp lúc khởi tạo có thể nằm ở CPU (chụp trước khi accelerator đưa model lên GPU).
    init = {n: t.to(tensors[n].device) for n, t in init.items()}

    def dist(x_of, y_of):
        return math.sqrt(sum(float((x_of(n).float() - y_of(n).float()).square().sum())
                             for n in EXPERT_TENSORS)) / ref

    from_init = {e: dist(lambda n, e=e: tensors[n][e], lambda n: init[n]) for e in active}
    pairs = [dist(lambda n, e=e: tensors[n][e], lambda n, f=f: tensors[n][f])
             for i, e in enumerate(active) for f in active[i + 1:]]
    return {'active': active,
            'from_init': {str(e): v for e, v in from_init.items()},
            'from_init_mean': _mean(from_init.values()),
            'pair_mean': _mean(pairs), 'pair_max': max(pairs) if pairs else 0.0}


class NullRouterMonitor:
    """Thay RouterMonitor khi chạy BERT dense (không có MoE): cùng giao diện, không ghi gì."""

    def set_batch(self, batch, phase, capture=False):
        pass

    def on_after_backward(self, loss_scale=1.0):
        pass

    def end_epoch(self, epoch):
        return {}

    def close(self):
        pass


def _default_aux_loss():
    try:
        from tutel.impls.losses import diverse_and_simple_gate_loss  # bản đã được ghi đè bằng loss của nhóm
    except ImportError:
        from losses import diverse_and_simple_gate_loss
    return diverse_and_simple_gate_loss


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _tolist(tensor):
    return [_finite(v) for v in tensor.detach().float().cpu().tolist()]


def _safe_div(num, den):
    num, den = num.detach().double().cpu(), den.detach().double().cpu()
    out = torch.where(den > 0, num / den.clamp_min(1e-300), torch.full_like(num, float('nan')))
    return [None if not math.isfinite(v) else v for v in out.tolist()]


def find_gates(model, layers):
    """Gate của các lớp MoE trong BERT (model.bert.encoder.layer[i].mlp.gates[0])."""
    base = getattr(model, 'module', model)
    return {int(i): base.bert.encoder.layer[int(i)].mlp.gates[0] for i in layers}


class RouterMonitor:
    PHASES = ('train', 'val', 'holdout', 'holdout2')   # holdout2: holdout phụ (MNLI mismatched)

    def __init__(self, model, layers, aux_weight, output_dir, capture_examples=64, aux_loss_fn=None,
                 track_experts=True):
        self.gates = find_gates(model, layers)
        self.aux_weight = float(aux_weight)
        self.aux_loss_fn = aux_loss_fn or _default_aux_loss()
        self.div_fn, self.simp_fn, self.components_fn = _default_aux_parts()
        # Bản sao một expert lúc khởi tạo (mọi expert là cùng một bản sao FFN) để đo độ tách theo epoch.
        self.expert_init = {}
        if track_experts:
            for layer, mlp in find_moe_layers(model, layers).items():
                experts = getattr(mlp, 'experts', None)
                if experts is not None and all(hasattr(experts, n) for n in EXPERT_TENSORS):
                    self.expert_init[layer] = (experts, {n: getattr(experts, n).detach()[0].float().clone()
                                                         for n in EXPERT_TENSORS})
        self.output_dir = Path(output_dir)
        self.capture_examples = int(capture_examples)
        self.phase, self.mask, self.batch = None, None, None
        self.capture = False
        self._handles = []
        for layer, gate in self.gates.items():
            if not hasattr(gate, 'keep_routing'):
                raise RuntimeError('Gate chưa phải bản của nhóm (thiếu keep_routing); kiểm tra bản vá Tutel.')
            gate.keep_routing = True
            self._handles.append(gate.register_forward_hook(self._make_hook(layer)))
        self._reset_epoch()

    # ------------------------------------------------------------------ vòng đời
    def _reset_epoch(self):
        self.stats = {}            # (phase, layer) -> dict tensor
        self.grad = {layer: {'steps': 0, 'skipped': 0, 'task_sq': None, 'aux_sq': None, 'G_sq': None,
                             'rho': [], 'task_radial': [],
                             # Việc 5: tách hai thành phần của loss phụ
                             'L_div': [], 'L_simp': [], 'n_task': [], 'n_div': [], 'n_simp': [],
                             'cos_task_div': [], 'cos_task_simp': [], 'cos_div_simp': []}
                     for layer in self.gates}
        self.captured = {layer: [] for layer in self.gates}
        self.capture_left = self.capture_examples

    def set_batch(self, batch, phase, capture=False):
        assert phase in self.PHASES, phase
        self.phase = phase
        mask = batch.get('attention_mask') if hasattr(batch, 'get') else None
        self.mask = mask.reshape(-1).bool() if mask is not None else None
        self.batch = batch
        self.capture = bool(capture) and self.capture_left > 0

    def close(self):
        for h in self._handles:
            h.remove()
        for gate in self.gates.values():
            gate.keep_routing = False
            gate.last_routing = None

    # ------------------------------------------------------------------ thống kê forward
    def _make_hook(self, layer):
        def hook(module, inputs, output):
            rec = getattr(module, 'last_routing', None)
            if rec is None or self.phase is None:
                return
            self._accumulate(layer, rec)
            if self.capture:
                self._capture(layer, rec)
        return hook

    def _accumulate(self, layer, rec):
        s, m, a, thr, k = rec['s'], rec['m'], rec['a'], rec['threshold'], rec['k']
        N, P = s.shape
        if self.mask is not None and self.mask.numel() == N:
            valid = self.mask.to(s.device)
            s, m, k = s[valid], m[valid], k[valid]
        n = s.shape[0]
        if n == 0:
            return
        off_active = (1.0 - m) * a                       # cặp (token, expert trong pool) có trọng số 0
        below_zero = off_active * (s <= 0).to(s.dtype)   # tắt vì cos <= 0 (token ngược hướng expert)
        key = (self.phase, layer)
        st = self.stats.get(key)
        if st is None:
            z = lambda: torch.zeros(P, dtype=torch.float64, device=s.device)  # noqa: E731
            st = self.stats[key] = {'tokens': 0, 'sum_k': 0.0, 'k0': 0.0, 'pairs_active': 0.0,
                                    'hist_k': torch.zeros(P + 1, dtype=torch.float64, device=s.device),
                                    'on': z(), 's_on': z(), 's_off': z(), 'off': z(), 'off_neg': z(),
                                    'margin_off': z()}
        st['tokens'] += n
        st['sum_k'] += float(k.sum())
        st['k0'] += float((k == 0).sum())
        st['pairs_active'] += float(a.sum()) * n
        st['hist_k'] += torch.bincount(k.long().clamp(0, P), minlength=P + 1).double()
        st['on'] += m.sum(0).double()
        st['s_on'] += (s * m).sum(0).double()
        st['off'] += off_active.sum(0).double()
        st['s_off'] += (s * off_active).sum(0).double()
        st['off_neg'] += below_zero.sum(0).double()
        # Khoảng cách tới ngưỡng ở thang sigmoid: σ(G_e) − σ(s_{n,e}) > 0 với các cặp đang tắt
        st['margin_off'] += ((thr - torch.sigmoid(s)) * off_active).sum(0).double()

    def _capture(self, layer, rec):
        batch = self.batch
        ids = batch.get('input_ids') if hasattr(batch, 'get') else None
        if ids is None:
            return
        B, L = ids.shape
        s = rec['s']
        if s.shape[0] != B * L:
            return
        take = min(B, self.capture_left)
        P = s.shape[1]
        am = batch.get('attention_mask')
        self.captured[layer].append({
            'input_ids': ids[:take].detach().cpu().numpy().astype(np.int32),
            'attention_mask': (am[:take] if am is not None else torch.ones_like(ids[:take])).detach().cpu().numpy().astype(np.int8),
            's': s.reshape(B, L, P)[:take].detach().float().cpu().numpy().astype(np.float16),
            'm': rec['m'].reshape(B, L, P)[:take].detach().cpu().numpy().astype(np.int8),
            'k': rec['k'].reshape(B, L)[:take].detach().cpu().numpy().astype(np.int16),
            'labels': batch['labels'][:take].detach().cpu().numpy() if 'labels' in batch else np.zeros(take),
            'threshold': rec['threshold'].detach().float().cpu().numpy(),
            'a': rec['a'].detach().float().cpu().numpy(),
        })
        if layer == min(self.gates):
            self.capture_left -= take

    # ------------------------------------------------------------------ gradient
    def on_after_backward(self, loss_scale=1.0):
        """Gọi sau backward, trước optimizer.step(). Tách gradient task và aux của sim_matrix."""
        loss_scale = float(loss_scale) if loss_scale else 1.0
        for layer, gate in self.gates.items():
            acc = self.grad[layer]
            gW, gG = gate.sim_matrix.grad, gate.gates.grad
            if gW is None:
                continue
            gW = gW.detach().float() / loss_scale
            if not torch.isfinite(gW).all():
                acc['skipped'] += 1          # bước fp16 bị tràn số, optimizer cũng bỏ qua bước này
                continue
            W = gate.sim_matrix.detach().float()
            a = gate.experts_mask.detach().float()
            with torch.enable_grad():
                Wg = W.clone().requires_grad_(True)
                aux = self.aux_weight * self.aux_loss_fn(None, None, Wg, a)
                g_aux, = torch.autograd.grad(aux, Wg)
            g_task = gW - g_aux
            # Hai thành phần, cùng hệ số α và cùng lựa chọn DYNMOE_AUX_COMPONENTS với loss đang train.
            c_div, c_simp = self.components_fn()
            with torch.enable_grad():
                Wd = W.clone().requires_grad_(True)
                L_div = self.div_fn(Wd, a)
                g_div, = torch.autograd.grad(L_div, Wd)
                Ws = W.clone().requires_grad_(True)
                L_simp = self.simp_fn(Ws)
                g_simp, = torch.autograd.grad(L_simp, Ws)
            g_div, g_simp = self.aux_weight * c_div * g_div, self.aux_weight * c_simp * g_simp
            acc['L_div'].append(float(L_div.detach()))
            acc['L_simp'].append(float(L_simp.detach()))
            acc['n_task'].append(float(g_task.norm()))
            acc['n_div'].append(float(g_div.norm()))
            acc['n_simp'].append(float(g_simp.norm()))
            acc['cos_task_div'].append(_cos(g_task, g_div))
            acc['cos_task_simp'].append(_cos(g_task, g_simp))
            acc['cos_div_simp'].append(_cos(g_div, g_simp))
            W_hat = W / W.norm(dim=0, keepdim=True).clamp_min(1e-12)
            task_col = g_task.norm(dim=0).double()
            aux_col = g_aux.norm(dim=0).double()
            acc['task_sq'] = task_col if acc['task_sq'] is None else acc['task_sq'] + task_col
            acc['aux_sq'] = aux_col if acc['aux_sq'] is None else acc['aux_sq'] + aux_col
            if gG is not None:
                gGv = (gG.detach().float() / loss_scale).abs().double()
                acc['G_sq'] = gGv if acc['G_sq'] is None else acc['G_sq'] + gGv
            tn, an = float(g_task.norm()), float(g_aux.norm())
            acc['rho'].append(tn / an if an > 0 else float('nan'))
            # Theo lý thuyết, gradient task vuông góc với w_e: thành phần dọc theo w_e ≈ 0
            radial = (g_task * W_hat).sum(0).abs().sum()
            acc['task_radial'].append(float(radial) / (float(g_task.abs().sum()) + 1e-30))
            acc['steps'] += 1

    # ------------------------------------------------------------------ tổng hợp
    def _phase_summary(self, st):
        if st is None or st['tokens'] == 0:
            return None
        n = st['tokens']
        on = st['on']
        load = on / n
        load_active = load[load > 0]
        return {
            'tokens': int(n),
            'mean_k': st['sum_k'] / n,
            'frac_k0': st['k0'] / n,
            'hist_k': [int(v) for v in st['hist_k'].cpu().tolist()],
            'frac_off_pairs': (1.0 - st['sum_k'] / st['pairs_active']) if st['pairs_active'] > 0 else None,
            'load': _tolist(load),
            'load_cv': _finite(load_active.std(unbiased=False) / load_active.mean()) if load_active.numel() > 1 else None,
            'mean_s_on': _safe_div(st['s_on'], on),
            'mean_s_off': _safe_div(st['s_off'], st['off']),
            'frac_off_due_to_negative_cos': _safe_div(st['off_neg'], st['off']),
            'mean_sigmoid_gap_off': _safe_div(st['margin_off'], st['off']),
        }

    def end_epoch(self, epoch):
        out = {}
        for layer, gate in self.gates.items():
            W = gate.sim_matrix.detach().float()
            G = gate.gates.detach().float()
            entry = {
                'params': {
                    'w_norm': _tolist(W.norm(dim=0)),
                    'G': _tolist(G),
                    'threshold': _tolist(torch.sigmoid(G)),
                    'active': [int(v) for v in gate.experts_mask.detach().cpu().tolist()],
                },
            }
            for phase in self.PHASES:
                entry[phase] = self._phase_summary(self.stats.get((phase, layer)))
            acc = self.grad[layer]
            if acc['steps']:
                rho = np.array([r for r in acc['rho'] if math.isfinite(r)])
                entry['grad'] = {
                    'steps': acc['steps'], 'skipped_nonfinite': acc['skipped'],
                    'task_norm_mean': _tolist(acc['task_sq'] / acc['steps']),
                    'aux_norm_mean': _tolist(acc['aux_sq'] / acc['steps']),
                    'G_grad_abs_mean': _tolist(acc['G_sq'] / acc['steps']) if acc['G_sq'] is not None else None,
                    'rho_mean': _finite(rho.mean()) if rho.size else None,
                    'rho_median': _finite(np.median(rho)) if rho.size else None,
                    'task_radial_ratio_mean': _finite(np.mean(acc['task_radial'])),
                }
                c_div, c_simp = self.components_fn()
                l_div, l_simp = _mean(acc['L_div']), _mean(acc['L_simp'])
                entry['aux'] = {
                    'components': {'div': c_div, 'simp': c_simp}, 'alpha': self.aux_weight,
                    'L_div_mean': l_div, 'L_simp_mean': l_simp,
                    'weighted_div_mean': None if l_div is None else self.aux_weight * c_div * l_div,
                    'weighted_simp_mean': None if l_simp is None else self.aux_weight * c_simp * l_simp,
                    'grad_norm_task_mean': _mean(acc['n_task']), 'grad_norm_div_mean': _mean(acc['n_div']),
                    'grad_norm_simp_mean': _mean(acc['n_simp']),
                    'cos_task_div_mean': _mean(acc['cos_task_div']),
                    'cos_task_simp_mean': _mean(acc['cos_task_simp']),
                    'cos_div_simp_mean': _mean(acc['cos_div_simp']),
                }
            else:
                entry['grad'] = {'steps': 0, 'skipped_nonfinite': acc['skipped']}
            if layer in self.expert_init:
                experts, init = self.expert_init[layer]
                device = getattr(experts, EXPERT_TENSORS[0]).device
                if any(t.device != device for t in init.values()):
                    # Chuyển một lần rồi giữ lại, khỏi chép CPU -> GPU mỗi epoch.
                    init = {n: t.to(device) for n, t in init.items()}
                    self.expert_init[layer] = (experts, init)
                entry['experts'] = expert_divergence(experts, gate.experts_mask.detach(), init)
            if self.captured[layer]:
                self._write_capture(layer, epoch)
                entry['token_capture'] = f'router_tokens_layer{layer}_epoch{int(epoch):02d}.npz'
            out[str(layer)] = entry
        self._reset_epoch()
        return out

    def _write_capture(self, layer, epoch):
        chunks = self.captured[layer]
        L = max(c['input_ids'].shape[1] for c in chunks)
        P = chunks[0]['s'].shape[2]

        def pad(arr, value, shape_tail=()):
            out = np.full((arr.shape[0], L) + shape_tail, value, dtype=arr.dtype)
            out[:, :arr.shape[1]] = arr
            return out

        data = {
            'input_ids': np.concatenate([pad(c['input_ids'], 0) for c in chunks]),
            'attention_mask': np.concatenate([pad(c['attention_mask'], 0) for c in chunks]),
            's': np.concatenate([pad(c['s'], np.nan, (P,)) for c in chunks]),
            'm': np.concatenate([pad(c['m'], 0, (P,)) for c in chunks]),
            'k': np.concatenate([pad(c['k'], -1) for c in chunks]),
            'labels': np.concatenate([c['labels'] for c in chunks]),
            'threshold': chunks[-1]['threshold'],
            'a': chunks[-1]['a'],
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.output_dir / f'router_tokens_layer{layer}_epoch{int(epoch):02d}.npz', **data)


def explain_token(npz_path, example, position, tokenizer=None):
    """In lý do từng expert bật/tắt với một token đã lưu (dùng khi phân tích sau khi train)."""
    # Đọc hết rồi đóng file ngay (trên Windows, file .npz còn mở sẽ không xóa/ghi đè được).
    with np.load(npz_path) as d:
        s = d['s'][example, position].astype(np.float64)
        thr, a = d['threshold'].copy(), d['a'].copy()
        token = int(d['input_ids'][example, position])
        k = int(d['k'][example, position])
    name = tokenizer.convert_ids_to_tokens(token) if tokenizer is not None else str(token)
    lines = [f'token {name!r} (mẫu {example}, vị trí {position}), k = {k}']
    sig = 1.0 / (1.0 + np.exp(-s))
    for e in range(len(s)):
        if a[e] == 0:
            reason = 'ngoài pool (a_e = 0)'
        elif sig[e] > thr[e]:
            reason = f'BẬT: σ(s)={sig[e]:.3f} > σ(G)={thr[e]:.3f}'
        elif s[e] <= 0:
            reason = f'tắt: cos={s[e]:+.3f} <= 0 (ngược hướng), σ(G)={thr[e]:.3f}'
        else:
            reason = f'tắt: σ(s)={sig[e]:.3f} <= σ(G)={thr[e]:.3f}'
        lines.append(f'  expert {e:2d}: {reason}')
    return '\n'.join(lines)


if __name__ == '__main__':
    import sys
    print(json.dumps({'version': ROUTER_LOGGING_VERSION}))
    if len(sys.argv) >= 4:
        print(explain_token(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])))
