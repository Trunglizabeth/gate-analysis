"""Kiểm kê tham số của BERT sau khi chuyển sang DynMoE: tham số nào có, tham số nào được học.

Phân biệt 4 mức cho mỗi nhóm tham số:
  total          số phần tử có trong model.named_parameters()
  requires_grad  số phần tử có requires_grad=True
  in_optimizer   số phần tử nằm trong một param group của optimizer
  got_grad       số phần tử thực sự nhận gradient khác 0 sau backward (đo bằng batch thật)

"Tham số cần học" theo nghĩa của nhóm là cột got_grad: ví dụ FFN gốc của layer MoE vẫn nằm trong
model.parameters() nhưng không còn được gọi, và expert đang tắt (experts_mask = 0) không nhận gradient.

Expert của Tutel được gộp thành tensor batched_fc*_ có chiều đầu là expert, nên mỗi tensor này được
tách theo expert đang bật / đang tắt dựa vào experts_mask của gate.

File chỉ phụ thuộc torch; tên tham số theo BertForSequenceClassification + Tutel moe_layer.
"""
import re
from collections import OrderedDict

import torch

PARAM_AUDIT_VERSION = 'param-audit-v1'

_LAYER = re.compile(r'(?:^|\.)encoder\.layer\.(\d+)\.')

# Thứ tự hiển thị trong bảng.
GROUPS = (
    'embeddings',
    'encoder_dense_layers',     # các layer không phải MoE (attention + FFN)
    'moe_layer_attention',      # attention + LayerNorm của layer MoE (vẫn dùng)
    'moe_ffn_unused',           # intermediate.dense / output.dense gốc của layer MoE (không còn được gọi)
    'moe_experts_active',
    'moe_experts_inactive',
    'moe_router_W_active',      # cột của sim_matrix ứng với expert đang bật
    'moe_router_W_inactive',    # cột của expert đang tắt (chỉ nhận gradient của L_simp)
    'moe_router_G_active',      # ngưỡng G_e của expert đang bật
    'moe_router_G_inactive',
    'moe_router_mask',          # experts_mask (không học)
    'pooler',
    'classifier',
    'other',
)


def classify(name, moe_layers):
    """Nhóm của một tham số theo tên. Expert, W, G trả về nhóm chưa tách bật/tắt
    ('moe_experts', 'moe_router_W', 'moe_router_G'); parameter_table tách tiếp theo experts_mask."""
    if name.startswith('classifier.') or name.startswith('score.'):
        return 'classifier'
    if '.pooler.' in name or name.startswith('pooler.'):
        return 'pooler'
    if '.embeddings.' in name or name.startswith('embeddings.'):
        return 'embeddings'
    m = _LAYER.search(name)
    if m is None:
        return 'other'
    if int(m.group(1)) not in set(int(i) for i in moe_layers):
        return 'encoder_dense_layers'
    if '.mlp.experts.' in name:
        return 'moe_experts'
    if '.mlp.gates.' in name:
        if name.endswith('sim_matrix'):
            return 'moe_router_W'
        if name.endswith('experts_mask'):
            return 'moe_router_mask'
        if name.endswith('.gates'):
            return 'moe_router_G'
        return 'other'
    if '.intermediate.dense.' in name or '.output.dense.' in name:
        return 'moe_ffn_unused'
    if '.attention.' in name or '.output.LayerNorm.' in name:
        # output.LayerNorm vẫn được _feed_forward_chunk của DynMoE dùng.
        return 'moe_layer_attention'
    return 'other'


def _layer_of(name):
    m = _LAYER.search(name)
    return int(m.group(1)) if m else None


def find_expert_masks(model, moe_layers):
    """{layer: experts_mask (bool, P)} đọc từ tên tham số, không phụ thuộc cấu trúc lớp."""
    masks = {}
    for name, p in model.named_parameters():
        if name.endswith('experts_mask') and _layer_of(name) in set(int(i) for i in moe_layers):
            masks[_layer_of(name)] = p.detach().cpu() > 0.5
    return masks


def _optimizer_ids(optimizer):
    if optimizer is None:
        return None
    return {id(p) for group in optimizer.param_groups for p in group['params']}


def _optimizer_decay(optimizer):
    if optimizer is None:
        return {}
    return {id(p): float(group.get('weight_decay', 0.0)) for group in optimizer.param_groups for p in group['params']}


def _nonzero_grad_count(p, sel=None, dim=0):
    """Số phần tử có gradient khác 0 (sel: mask bool chọn lát cắt theo chiều `dim`)."""
    if p.grad is None:
        return 0
    g = p.grad.detach()
    if sel is not None:
        g = g.index_select(dim, torch.nonzero(sel.to(g.device), as_tuple=False).view(-1))
    return int((g != 0).sum().item())


# Nhóm được tách theo expert bật/tắt: (tên nhóm, chiều mang chỉ số expert).
_SPLIT = {'moe_experts': ('moe_experts', 0), 'moe_router_W': ('moe_router_W', 1),
          'moe_router_G': ('moe_router_G', 0)}


def parameter_table(model, moe_layers, optimizer=None, with_grad=False):
    """Bảng kiểm kê theo nhóm. Trả về (rows, details).

    rows: OrderedDict group -> {total, requires_grad, in_optimizer, got_grad, weight_decay}
    details: danh sách theo từng tham số (tên, shape, nhóm, ...) để soi lại.
    with_grad=True: đọc p.grad hiện có (gọi sau backward, trước optimizer.zero_grad).
    """
    masks = find_expert_masks(model, moe_layers)
    opt_ids = _optimizer_ids(optimizer)
    decay = _optimizer_decay(optimizer)
    rows = OrderedDict((g, {'total': 0, 'requires_grad': 0, 'in_optimizer': 0 if optimizer else None,
                            'got_grad': 0 if with_grad else None, 'weight_decay': set()})
                       for g in GROUPS)
    details = []

    def add(group, n, p, sel=None, dim=0):
        r = rows[group]
        r['total'] += n
        if p.requires_grad:
            r['requires_grad'] += n
        if opt_ids is not None and id(p) in opt_ids:
            r['in_optimizer'] += n
            r['weight_decay'].add(decay[id(p)])
        if with_grad:
            r['got_grad'] += _nonzero_grad_count(p, sel, dim)

    for name, p in model.named_parameters():
        group = classify(name, moe_layers)
        entry = {'name': name, 'shape': list(p.shape), 'numel': p.numel(), 'group': group,
                 'requires_grad': bool(p.requires_grad),
                 'in_optimizer': None if opt_ids is None else id(p) in opt_ids,
                 'weight_decay': decay.get(id(p))}
        if with_grad:
            entry['got_grad'] = _nonzero_grad_count(p)
        details.append(entry)
        if group not in _SPLIT:
            add(group, p.numel(), p)
            continue
        prefix, dim = _SPLIT[group]
        mask = masks.get(_layer_of(name))
        if mask is None or p.dim() <= dim or p.shape[dim] != mask.numel():
            raise RuntimeError(f'Không tách được expert bật/tắt cho {name} (shape {tuple(p.shape)}).')
        per_expert = p.numel() // mask.numel()
        n_on = int(mask.sum())
        add(prefix + '_active', per_expert * n_on, p, mask, dim)
        add(prefix + '_inactive', per_expert * (mask.numel() - n_on), p, ~mask, dim)

    for r in rows.values():
        r['weight_decay'] = sorted(r['weight_decay'])
    rows = OrderedDict((g, r) for g, r in rows.items() if r['total'] > 0)
    return rows, details


ROUTER_GROUPS = ('moe_router_W_active', 'moe_router_W_inactive', 'moe_router_G_active',
                 'moe_router_G_inactive', 'moe_router_mask')


def router_rows(rows):
    """Chỉ phần gate của MoE (W, G, mask), cùng định dạng với parameter_table."""
    return OrderedDict((g, rows[g]) for g in ROUTER_GROUPS if g in rows)


def totals(rows):
    keys = ('total', 'requires_grad', 'in_optimizer', 'got_grad')
    out = {}
    for k in keys:
        vals = [r[k] for r in rows.values()]
        out[k] = None if any(v is None for v in vals) else int(sum(vals))
    return out


def expert_copy_report(experts, mask=None):
    """Các expert có phải bản sao của nhau không.

    experts: module có batched_fc1_w [E, H, d], batched_fc1_bias [E, H], batched_fc2_w [E, H, d],
    batched_fc2_bias [E, d]. Trả về khoảng cách tương đối ||θ_e − θ_0|| / ||θ_0|| cho mỗi expert
    và cặp lớn nhất giữa các expert đang bật.
    """
    names = ('batched_fc1_w', 'batched_fc1_bias', 'batched_fc2_w', 'batched_fc2_bias')
    flat = torch.cat([getattr(experts, n).detach().float().reshape(getattr(experts, n).shape[0], -1)
                      for n in names], dim=1)
    E = flat.shape[0]
    ref = flat[0].norm().clamp_min(1e-30)
    rel_to_0 = [float((flat[e] - flat[0]).norm() / ref) for e in range(E)]
    idx = torch.arange(E) if mask is None else torch.nonzero(mask.cpu(), as_tuple=False).view(-1)
    sub = flat[idx]
    if len(idx) > 1:
        dist = torch.cdist(sub, sub) / sub.norm(dim=1).mean().clamp_min(1e-30)
        max_pair = float(dist.max())
    else:
        max_pair = 0.0
    return {'num_experts': E, 'hidden_per_expert': int(experts.batched_fc1_w.shape[1]),
            'rel_dist_to_expert0': rel_to_0, 'max_rel_pair_dist_active': max_pair,
            'all_identical': max(rel_to_0) == 0.0}


def expected_moe_layer_counts(hidden, intermediate, max_expert_num, expert_repeat, active):
    """Số tham số lý thuyết của một layer MoE theo moe_utils.bert_to_MoE (nhánh adaptive).

    Mỗi expert có H_e = intermediate / P · min(r, P) neuron ẩn khác nhau; code gốc ghép r cụm liên tiếp
    (vòng tròn), nên khi r ≥ P mỗi expert là cả FFN, nhưng kích thước tensor vẫn là intermediate / P · r.
    """
    P = max_expert_num
    assert intermediate % P == 0
    H_e = intermediate // P * expert_repeat
    per_expert = 2 * H_e * hidden + H_e + hidden            # fc1_w, fc2_w, fc1_bias, fc2_bias
    return {
        'hidden_per_expert': H_e,
        'distinct_neurons_per_expert': intermediate // P * min(expert_repeat, P),
        'per_expert': per_expert,
        'experts_total': P * per_expert,
        'experts_active': active * per_expert,
        'experts_inactive': (P - active) * per_expert,
        'router_W': hidden * P, 'router_G': P, 'router_mask': P,
        'router_W_active': hidden * active, 'router_G_active': active,
        # Gate dùng cosine nên độ dài cột không ảnh hưởng routing: mỗi cột có d − 1 bậc tự do (hướng).
        'router_routing_dof_active': (hidden - 1) * active + active,
        'ffn_unused': 2 * hidden * intermediate + intermediate + hidden,
    }


def format_table(rows, title=''):
    """Bảng Markdown (số có dấu phẩy ngăn cách hàng nghìn)."""
    def f(v):
        return '–' if v is None else f'{v:,}'
    lines = ([f'### {title}', ''] if title else []) + [
        '| Nhóm | Tổng | requires_grad | Trong optimizer | Nhận gradient ≠ 0 | Weight decay |',
        '|---|---:|---:|---:|---:|---|',
    ]
    for g, r in rows.items():
        wd = ', '.join(str(x) for x in r['weight_decay']) if r['weight_decay'] else '–'
        lines.append(f"| {g} | {f(r['total'])} | {f(r['requires_grad'])} | {f(r['in_optimizer'])} | "
                     f"{f(r['got_grad'])} | {wd} |")
    t = totals(rows)
    lines.append(f"| **Tổng** | **{f(t['total'])}** | **{f(t['requires_grad'])}** | "
                 f"**{f(t['in_optimizer'])}** | **{f(t['got_grad'])}** | |")
    return '\n'.join(lines)
