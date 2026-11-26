"""RouterMonitor trên một mô hình giả có cùng cấu trúc model.bert.encoder.layer[i].mlp.gates[0].

Chạy:  python tests/test_router_logging.py   (không cần Tutel)
"""
import json
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from _common import combine_weights, run_tests
import gate as group_gate
import losses
from router_logging import RouterMonitor, explain_token

D, P, N_ACTIVE, LAYER = 32, 16, 9, 10


class FakeMoE(torch.nn.Module):
    """Gate của nhóm + trộn expert tuyến tính đơn giản, dùng trọng số kết hợp như Tutel."""

    def __init__(self):
        super().__init__()
        os.environ.update({'DYNMOE_GATE_INIT': 'gaussian', 'DYNMOE_GATE_INIT_SCALE': '1.0',
                           'DYNMOE_GATE_INIT_SEED': '0', 'DYNMOE_GATE_BACKWARD': 'formula',
                           'DYNMOE_GATE_EVAL_K0': 'argmax_weight1'})
        self.gates = torch.nn.ModuleList([group_gate.GAMoEGate(D, N_ACTIVE, True, P, True)])
        self.experts = torch.nn.Parameter(torch.randn(P, D, D) * 0.1)
        self.l_aux = None

    def forward(self, h):
        B, L, _ = h.shape
        x = h.reshape(-1, D)
        m, k = self.gates[0](x)
        w = m / k.clamp_min(1).unsqueeze(1).to(m.dtype)     # = combine_weights khi score nhị phân
        y = torch.einsum('ne,edf,nd->nf', w, self.experts, x)
        self.l_aux = losses.diverse_and_simple_gate_loss(None, None, self.gates[0].sim_matrix,
                                                         self.gates[0].experts_mask)
        return (x + y).reshape(B, L, D)


def make_model():
    layers = [SimpleNamespace(mlp=None) for _ in range(LAYER + 1)]
    moe = FakeMoE()
    layers[LAYER].mlp = moe
    model = torch.nn.Module()
    model.moe = moe
    model.bert = SimpleNamespace(encoder=SimpleNamespace(layer=layers))
    return model, moe


def batch(B=4, L=12, seed=0, pad=3):
    g = torch.Generator().manual_seed(seed)
    am = torch.ones(B, L, dtype=torch.long)
    am[:, L - pad:] = 0
    return {'input_ids': torch.randint(100, 1000, (B, L), generator=g),
            'attention_mask': am, 'labels': torch.randint(0, 2, (B,), generator=g),
            'h': torch.randn(B, L, D, generator=g)}


def test_stats_match_manual_count():
    model, moe = make_model()
    with tempfile.TemporaryDirectory() as tmp:
        mon = RouterMonitor(model, [LAYER], 0.01, tmp, capture_examples=0)
        b = batch()
        mon.set_batch(b, 'val')
        moe.eval()
        with torch.no_grad():
            moe(b['h'])
        rec = moe.gates[0].last_routing
        valid = b['attention_mask'].reshape(-1).bool()
        k = rec['k'][valid]
        out = mon.end_epoch(1)[str(LAYER)]['val']
        assert out['tokens'] == int(valid.sum())
        assert abs(out['mean_k'] - float(k.double().mean())) < 1e-9
        assert abs(out['frac_k0'] - float((k == 0).double().mean())) < 1e-9
        assert sum(out['hist_k']) == out['tokens']
        json.dumps(out, allow_nan=False)


def test_grad_split_and_radial():
    model, moe = make_model()
    with torch.no_grad():
        moe.gates[0].gates.fill_(-0.2)               # đa số expert bật để có gradient task
    with tempfile.TemporaryDirectory() as tmp:
        mon = RouterMonitor(model, [LAYER], 0.01, tmp, capture_examples=0)
        moe.train()
        for step in range(3):
            b = batch(seed=step)
            mon.set_batch(b, 'train')
            out = moe(b['h'])
            loss = out.square().mean() + 0.01 * moe.l_aux
            moe.zero_grad()
            (loss * 128.0).backward()                # mô phỏng loss scale của fp16
            mon.on_after_backward(128.0)
        g = mon.end_epoch(1)[str(LAYER)]['grad']
        assert g['steps'] == 3 and g['rho_mean'] is not None and g['rho_mean'] > 0
        assert g['task_radial_ratio_mean'] < 1e-5, g['task_radial_ratio_mean']


def test_capture_and_explain():
    model, moe = make_model()
    with tempfile.TemporaryDirectory() as tmp:
        mon = RouterMonitor(model, [LAYER], 0.01, tmp, capture_examples=6)
        moe.eval()
        for i in range(3):
            b = batch(seed=10 + i)
            mon.set_batch(b, 'holdout', capture=True)
            with torch.no_grad():
                moe(b['h'])
        entry = mon.end_epoch(2)[str(LAYER)]
        path = os.path.join(tmp, entry['token_capture'])
        with np.load(path) as d:
            assert d['s'].shape == (6, 12, P) and d['m'].shape == (6, 12, P) and d['k'].shape == (6, 12)
        text = explain_token(path, 0, 0)
        assert 'expert' in text and 'k =' in text
        assert entry['holdout']['tokens'] == 3 * 4 * 9


if __name__ == '__main__':
    run_tests(globals())
