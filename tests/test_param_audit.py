"""Kiểm kê tham số (src/param_audit.py) trên một BERT giả có đúng tên tham số như DynMoE + Tutel.

Chạy:  python tests/test_param_audit.py   (không cần Tutel, transformers)
"""
import os

import torch

from _common import combine_weights, run_tests
import gate as group_gate
import param_audit as pa

H, INTER, P, REPEAT, N_ACTIVE, MOE = 16, 64, 8, 8, 5, 1


class Experts(torch.nn.Module):
    """Giống FusedExpertsNetwork: batched_fc*_ có chiều đầu là expert, mỗi expert là bản sao FFN."""

    def __init__(self, fc1, fc2):
        super().__init__()
        H_e = INTER // P * REPEAT
        self.batched_fc1_w = torch.nn.Parameter(fc1.weight.detach()[:H_e].repeat(P, 1, 1).clone())
        self.batched_fc1_bias = torch.nn.Parameter(fc1.bias.detach()[:H_e].repeat(P, 1).clone())
        self.batched_fc2_w = torch.nn.Parameter(fc2.weight.detach().t()[:H_e].repeat(P, 1, 1).clone())
        self.batched_fc2_bias = torch.nn.Parameter((fc2.bias.detach() / P).repeat(P, 1).clone())

    def forward(self, x):   # x [N, H] -> [P, N, H]
        y = torch.einsum('nh,pkh->pnk', x, self.batched_fc1_w) + self.batched_fc1_bias[:, None]
        y = torch.nn.functional.gelu(y)
        return torch.einsum('pnk,pkh->pnh', y, self.batched_fc2_w) + self.batched_fc2_bias[:, None]


class MoE(torch.nn.Module):
    def __init__(self, fc1, fc2):
        super().__init__()
        os.environ.update({'DYNMOE_GATE_INIT': 'gaussian', 'DYNMOE_GATE_INIT_SCALE': '1.0',
                           'DYNMOE_GATE_INIT_SEED': '0', 'DYNMOE_GATE_BACKWARD': 'formula',
                           'DYNMOE_GATE_EVAL_K0': 'argmax_weight1'})
        self.gates = torch.nn.ModuleList([group_gate.GAMoEGate(H, N_ACTIVE, True, P, True)])
        self.experts = Experts(fc1, fc2)

    def forward(self, x):
        m, k = self.gates[0](x)
        w = combine_weights(m, k, normalize_gate=True)        # trọng số chuẩn hóa như Tutel
        return torch.einsum('np,pnh->nh', w, self.experts(x))


class Layer(torch.nn.Module):
    def __init__(self, moe):
        super().__init__()
        self.attention = torch.nn.Module()
        self.attention.dense = torch.nn.Linear(H, H)
        self.intermediate = torch.nn.Module()
        self.intermediate.dense = torch.nn.Linear(H, INTER)
        self.output = torch.nn.Module()
        self.output.dense = torch.nn.Linear(INTER, H)
        self.output.LayerNorm = torch.nn.LayerNorm(H)
        self.moe = moe
        if moe:
            self.mlp = MoE(self.intermediate.dense, self.output.dense)

    def forward(self, x):
        x = x + self.attention.dense(x)
        if self.moe:
            h = self.mlp(x)            # FFN gốc không còn được gọi, giống _feed_forward_chunk
        else:
            h = self.output.dense(torch.nn.functional.gelu(self.intermediate.dense(x)))
        return self.output.LayerNorm(h + x)


class FakeBert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.bert = torch.nn.Module()
        self.bert.embeddings = torch.nn.Module()
        self.bert.embeddings.word_embeddings = torch.nn.Embedding(50, H)
        self.bert.encoder = torch.nn.Module()
        self.bert.encoder.layer = torch.nn.ModuleList([Layer(i == MOE) for i in range(3)])
        self.bert.pooler = torch.nn.Module()
        self.bert.pooler.dense = torch.nn.Linear(H, H)
        self.classifier = torch.nn.Linear(H, 2)

    def forward(self, ids):
        x = self.bert.embeddings.word_embeddings(ids).reshape(-1, H)
        for layer in self.bert.encoder.layer:
            x = layer(x)
        return self.classifier(torch.tanh(self.bert.pooler.dense(x)))


def _model_and_opt():
    model = FakeBert()
    no_decay = ['bias', 'LayerNorm.weight', 'mlp.gates.']
    groups = [{'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
               'weight_decay': 0.01},
              {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
               'weight_decay': 0.0}]
    return model, torch.optim.AdamW(groups, lr=1e-3)


def test_classify_names():
    c = lambda n: pa.classify(n, [10])
    assert c('bert.embeddings.word_embeddings.weight') == 'embeddings'
    assert c('bert.encoder.layer.3.attention.self.query.weight') == 'encoder_dense_layers'
    assert c('bert.encoder.layer.10.attention.self.query.weight') == 'moe_layer_attention'
    assert c('bert.encoder.layer.10.output.LayerNorm.weight') == 'moe_layer_attention'
    assert c('bert.encoder.layer.10.intermediate.dense.weight') == 'moe_ffn_unused'
    assert c('bert.encoder.layer.10.output.dense.bias') == 'moe_ffn_unused'
    assert c('bert.encoder.layer.10.mlp.experts.batched_fc1_w') == 'moe_experts'
    assert c('bert.encoder.layer.10.mlp.gates.0.sim_matrix') == 'moe_router_W'
    assert c('bert.encoder.layer.10.mlp.gates.0.gates') == 'moe_router_G'
    assert c('bert.encoder.layer.10.mlp.gates.0.experts_mask') == 'moe_router_mask'
    assert c('bert.encoder.layer.1.mlp.gates.0.sim_matrix') == 'encoder_dense_layers'
    assert c('bert.pooler.dense.weight') == 'pooler'
    assert c('classifier.bias') == 'classifier'


def test_totals_match_model_and_theory():
    model, opt = _model_and_opt()
    rows, details = pa.parameter_table(model, [MOE], opt)
    t = pa.totals(rows)
    assert t['total'] == sum(p.numel() for p in model.parameters())
    assert t['in_optimizer'] == t['total']                       # trainer đưa mọi tham số vào optimizer
    assert t['requires_grad'] == t['total'] - P                  # chỉ experts_mask không học
    exp = pa.expected_moe_layer_counts(H, INTER, P, REPEAT, N_ACTIVE)
    assert rows['moe_experts_active']['total'] == exp['experts_active']
    assert rows['moe_experts_inactive']['total'] == exp['experts_inactive']
    assert rows['moe_router_W_active']['total'] == exp['router_W_active'] == H * N_ACTIVE
    assert rows['moe_router_W_active']['total'] + rows['moe_router_W_inactive']['total'] == exp['router_W']
    assert rows['moe_router_G_active']['total'] == N_ACTIVE
    assert rows['moe_router_G_active']['total'] + rows['moe_router_G_inactive']['total'] == exp['router_G']
    assert rows['moe_ffn_unused']['total'] == exp['ffn_unused']
    assert rows['moe_router_W_active']['weight_decay'] == [0.0]
    assert list(pa.router_rows(rows)) == list(pa.ROUTER_GROUPS)
    assert len(details) == len(list(model.parameters()))


def test_grad_only_reaches_used_parameters():
    model, opt = _model_and_opt()
    model.train()
    out = model(torch.randint(0, 50, (4, 6)))
    torch.nn.functional.cross_entropy(out, torch.randint(0, 2, (24,))).backward()
    rows, _ = pa.parameter_table(model, [MOE], opt, with_grad=True)
    assert rows['moe_ffn_unused']['got_grad'] == 0               # FFN gốc bị bỏ lại
    assert rows['moe_experts_inactive']['got_grad'] == 0         # expert tắt không nhận gradient
    assert rows['moe_router_mask']['got_grad'] == 0
    assert rows['moe_experts_active']['got_grad'] > 0
    assert rows['moe_router_W_active']['got_grad'] == rows['moe_router_W_active']['total']
    assert rows['moe_router_W_inactive']['got_grad'] == 0      # chưa có loss phụ
    assert rows['moe_router_G_active']['got_grad'] > 0
    assert rows['moe_router_G_inactive']['got_grad'] == 0


def test_aux_loss_reaches_inactive_router_columns():
    """L_simp lấy trung bình trên cả pool, không nhân mask: cột W của expert tắt vẫn nhận gradient, G thì không."""
    import losses
    model, opt = _model_and_opt()
    model.train()
    out = model(torch.randint(0, 50, (4, 6)))
    gate = model.bert.encoder.layer[MOE].mlp.gates[0]
    loss = torch.nn.functional.cross_entropy(out, torch.randint(0, 2, (24,)))
    loss = loss + 0.01 * losses.diverse_and_simple_gate_loss(None, None, gate.sim_matrix, gate.experts_mask)
    loss.backward()
    rows, _ = pa.parameter_table(model, [MOE], opt, with_grad=True)
    assert rows['moe_router_W_inactive']['got_grad'] == rows['moe_router_W_inactive']['total']
    assert rows['moe_router_G_inactive']['got_grad'] == 0
    g_inactive = gate.sim_matrix.grad[:, N_ACTIVE:]
    W_hat = torch.nn.functional.normalize(gate.sim_matrix.detach()[:, N_ACTIVE:], dim=0)
    assert torch.allclose(g_inactive, 0.01 * W_hat / P, atol=1e-7)   # đúng bằng α·ŵ_e/P
    assert rows['classifier']['got_grad'] == rows['classifier']['total']


def test_expert_copy_report():
    model, _ = _model_and_opt()
    experts = model.bert.encoder.layer[MOE].mlp.experts
    rep = pa.expert_copy_report(experts)
    assert rep['all_identical'] and rep['max_rel_pair_dist_active'] == 0.0
    assert rep['hidden_per_expert'] == INTER // P * REPEAT
    with torch.no_grad():
        experts.batched_fc1_w[3] += 0.1
    rep = pa.expert_copy_report(experts)
    assert not rep['all_identical'] and rep['rel_dist_to_expert0'][3] > 0


def test_expected_counts_bert_large_dynmoe():
    # Cấu hình GLUE gốc của DynMoE: BERT-large, P = 16, expert_repeat = 16 -> mỗi expert là cả FFN.
    exp = pa.expected_moe_layer_counts(1024, 4096, 16, 16, 9)
    assert exp['hidden_per_expert'] == 4096 and exp['distinct_neurons_per_expert'] == 4096
    assert exp['per_expert'] == exp['ffn_unused'] == 8_393_728
    assert exp['experts_total'] == 134_299_648
    assert exp['router_W'] + exp['router_G'] == 16_400
    assert exp['router_W_active'] + exp['router_G_active'] == 9_225
    assert exp['router_routing_dof_active'] == 9_216


def test_format_table_runs():
    model, opt = _model_and_opt()
    rows, _ = pa.parameter_table(model, [MOE], opt)
    md = pa.format_table(rows, 'x')
    assert '| moe_router_W_active |' in md and '**Tổng**' in md


if __name__ == '__main__':
    run_tests(dict(globals()))
