"""Việc 3–5: chọn thành phần loss phụ, log router mới, biến thể, compare_variants, analyze_runs. Chạy trên CPU.

Chạy:  python tests/test_viec345.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from _common import REPO_ROOT, run_tests
import losses
import restart as rs
import router_logging as rl
import test_router_logging as trl
from test_runner import FAKE_TRAINER, ENV, _flag, _run, _setup

PY = sys.executable


class _Env:
    def __init__(self, **kv):
        self.kv = kv

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        os.environ.update(self.kv)

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_aux_components_env():
    torch.manual_seed(0)
    W, a = torch.randn(16, 8, dtype=torch.float64), torch.ones(8, dtype=torch.float64)
    div, simp = losses.diversity_loss(W, a), losses.simplicity_loss(W)
    for name, expect in [('both', div + simp), ('div', div), ('simp', simp)]:
        with _Env(DYNMOE_AUX_COMPONENTS=name):
            assert torch.allclose(losses.diverse_and_simple_gate_loss(None, None, W, a), expect)
    os.environ.pop('DYNMOE_AUX_COMPONENTS', None)
    assert torch.allclose(losses.diverse_and_simple_gate_loss(None, None, W, a), div + simp)   # mặc định như DynMoE
    with _Env(DYNMOE_AUX_COMPONENTS='bad'):
        try:
            losses.diverse_and_simple_gate_loss(None, None, W, a)
            raise AssertionError('phải báo lỗi')
        except AssertionError as e:
            assert 'không hợp lệ' in str(e)


def _train_steps(mon, moe, steps=3, alpha=0.01):
    with torch.no_grad():
        moe.gates[0].gates.fill_(-0.2)
    moe.train()
    for step in range(steps):
        b = trl.batch(seed=step)
        mon.set_batch(b, 'train')
        out = moe(b['h'])
        loss = out.square().mean() + alpha * moe.l_aux
        moe.zero_grad()
        loss.backward()
        mon.on_after_backward(1.0)


def test_router_monitor_splits_aux_parts():
    model, moe = trl.make_model()
    with tempfile.TemporaryDirectory() as tmp:
        mon = rl.RouterMonitor(model, [trl.LAYER], 0.01, tmp, capture_examples=0)
        _train_steps(mon, moe)
        e = mon.end_epoch(1)[str(trl.LAYER)]
        aux = e['aux']
        assert aux['components'] == {'div': 1.0, 'simp': 1.0} and aux['alpha'] == 0.01
        W = moe.gates[0].sim_matrix.detach().double()
        a = moe.gates[0].experts_mask.detach().double()
        assert aux['L_simp_mean'] > 0 and aux['L_div_mean'] > 0
        # ‖α∇L_simp‖ = α·sqrt(P)/P vì ∇L_simp = ŵ_e / P cho mọi cột (độ dài cố định).
        P = W.shape[1]
        assert abs(aux['grad_norm_simp_mean'] - 0.01 * (P ** 0.5) / P) < 1e-6
        # cos(task, simp) ≈ 0: gradient task vuông góc với w_e, còn ∇L_simp nằm dọc theo w_e.
        assert abs(aux['cos_task_simp_mean']) < 1e-4, aux['cos_task_simp_mean']
        json.dumps(e, allow_nan=False)


def test_router_monitor_respects_components():
    model, moe = trl.make_model()
    with tempfile.TemporaryDirectory() as tmp, _Env(DYNMOE_AUX_COMPONENTS='div'):
        mon = rl.RouterMonitor(model, [trl.LAYER], 0.01, tmp, capture_examples=0)
        _train_steps(mon, moe)
        aux = mon.end_epoch(1)[str(trl.LAYER)]['aux']
        assert aux['components'] == {'div': 1.0, 'simp': 0.0} and aux['grad_norm_simp_mean'] == 0.0
        assert aux['weighted_simp_mean'] == 0.0 and aux['grad_norm_div_mean'] > 0


class _Experts(torch.nn.Module):
    def __init__(self, P=4, H=6, d=5):
        super().__init__()
        base = [torch.randn(1, H, d), torch.randn(1, H), torch.randn(1, H, d), torch.randn(1, d)]
        for name, t in zip(rl.EXPERT_TENSORS, base):
            self.register_parameter(name, torch.nn.Parameter(t.repeat(P, *([1] * (t.dim() - 1)))))


def test_expert_divergence():
    torch.manual_seed(0)
    ex = _Experts()
    init = {n: getattr(ex, n).detach()[0].clone() for n in rl.EXPERT_TENSORS}
    mask = torch.tensor([1., 1., 1., 0.])
    r = rl.expert_divergence(ex, mask, init)
    assert r['active'] == [0, 1, 2] and r['pair_max'] == 0.0 and r['from_init_mean'] == 0.0
    with torch.no_grad():
        ex.batched_fc1_w[1] += 0.1
        ex.batched_fc2_w[3] += 5.0                       # expert tắt: không tính
    r = rl.expert_divergence(ex, mask, init)
    assert r['pair_max'] > 0 and r['from_init']['1'] > 0 and r['from_init']['0'] == 0.0
    assert '3' not in r['from_init']


def test_null_monitor():
    m = rl.NullRouterMonitor()
    m.set_batch({}, 'train')
    m.on_after_backward(1.0)
    assert m.end_epoch(1) == {}


def test_parse_variant_guards():
    v = rs.parse_variant('{"name": "router_lr_1e-3", "trainer_args": ["--cv_router_lr", "1e-3"]}')
    assert v['trainer_args'] == ['--cv_router_lr', '1e-3'] and v['dense'] is False
    for bad in ['{"name": "X"}', '{"name": "a", "exp": {"moe_layers": [11]}}',
                '{"name": "a", "trainer_args": ["--to_MoE"]}', '{"name": "a", "env": {"PATH": "x"}}',
                '{"name": "a", "env": {"DYNMOE_AUX_COMPONENTS": "both2"}}', '{"name": "a", "foo": 1}']:
        try:
            rs.parse_variant(bad)
            raise RuntimeError(bad)
        except (AssertionError, ValueError):
            pass
    cfg = {'experiment': {'aux_loss_weight': 0.01, 'learning_rate': 2e-5}}
    out = rs.apply_variant(cfg, rs.parse_variant('{"name": "a", "exp": {"aux_loss_weight": 0}}'))
    assert out['experiment']['aux_loss_weight'] == 0 and cfg['experiment']['aux_loss_weight'] == 0.01


def test_trainer_argv_dense_and_epoch0():
    cfg = json.loads((REPO_ROOT / 'configs' / 'glue4_mnli25k_gaussian_x1.json').read_text(encoding='utf-8'))
    cfg['paths'] = {'model_snapshot': 'm', 'prepared_data': 'd', 'cache': 'c'}
    moe = rs.trainer_argv(cfg, 'rte', 0, 0, 'o', 3, 0, 3)
    assert '--to_MoE' in moe and '--cv_router_epoch0' in moe and '--cv_router_no_decay' in moe
    dense = rs.trainer_argv(cfg, 'rte', 0, 0, 'o', 3, 0, 3, dense=True, extra=['--x'])
    assert '--to_MoE' not in dense and '--cv_router_epoch0' not in dense and '--cv_router_no_decay' not in dense
    assert dense[-1] == '--x'


def _variant(name, **spec):
    return json.dumps({'name': name, **spec})


def test_variants_end_to_end():
    """restart_worker chạy biến thể với trainer giả; compare_variants và analyze_runs đọc lại kết quả."""
    tmp = Path(tempfile.mkdtemp())
    try:
        cfg = _setup(tmp)
        env = dict(ENV, FAKE_HOLDOUT_N='277')
        worker = REPO_ROOT / 'scripts' / 'restart_worker.py'
        for fold in range(5):
            _run([worker, '--config', cfg, '--task', 'rte', '--fold', fold, '--stage', 'full', '--gate_seeds', '0'], env)
        specs = {'freeze_router': _variant('freeze_router', trainer_args=['--cv_freeze_router']),
                 'dense': _variant('dense', dense=True),
                 'alpha_0': _variant('alpha_0', exp={'aux_loss_weight': 0.0}),
                 'aux_div_only': _variant('aux_div_only', env={'DYNMOE_AUX_COMPONENTS': 'div'})}
        for name, spec in specs.items():
            for fold in range(5):
                _run([worker, '--config', cfg, '--task', 'rte', '--fold', fold, '--stage', 'full',
                      '--gate_seeds', '0', '--variant_json', spec], env)
        base = lambda v: cfg.parent / 'variants' / v / 'full' / 'seed_0' / 'gate_00' / 'rte' / 'fold_01'
        argv = lambda v: json.loads(next(base(v).glob('s0_lr*/argv.json')).read_text())
        assert '--cv_freeze_router' in argv('freeze_router')['argv']
        d = argv('dense')
        assert '--to_MoE' not in d['argv'] and '--cv_router_no_decay' not in d['argv']
        assert _flag(argv('alpha_0')['argv'], '--aux_loss_weight') == '0.0'
        assert argv('aux_div_only')['env_aux'] == 'div' and argv('alpha_0')['env_aux'] == 'both'
        res = json.loads((base('dense') / 'result.json').read_text())
        assert res['variant']['dense'] is True and res['aux_loss_weight'] == 0.01
        # Chạy lại cùng biến thể: bỏ qua. Biến thể khác cùng thư mục: báo lỗi.
        out = _run([worker, '--config', cfg, '--task', 'rte', '--fold', 0, '--stage', 'full', '--gate_seeds', '0',
                    '--variant_json', specs['dense']], env)
        assert 'SKIP_COMPLETED' in out
        _run([REPO_ROOT / 'scripts' / 'compare_variants.py', 'full', '--run_dir', cfg.parent,
              '--select', 'alpha_0,aux_div_only'], env)
        summ = json.loads((cfg.parent / 'variants' / 'compare_full.json').read_text())['rte']
        assert set(summ) >= {'reference', 'freeze_router', 'dense', 'alpha_0', 'aux_div_only', '_selection'}
        pv = summ['dense']['paired_vs_reference']
        assert pv['n'] == 5 and abs(pv['holdout_diff_mean']) < 1e-12 and pv['holdout_p_signflip'] == 1.0
        assert summ['_selection']['chosen_by_val_loss'] in ('reference', 'alpha_0', 'aux_div_only')
        out_dir = tmp / 'analysis'
        _run([REPO_ROOT / 'scripts' / 'analyze_runs.py', cfg.parent, '--out', out_dir], env)
        runs = (out_dir / 'runs.csv').read_text(encoding='utf-8')
        assert runs.count('\n') - 1 == 25 and 'variant_dense_full' in runs and 'restart_full' in runs
        assert '## Loss phụ (Việc 5)' in (out_dir / 'summary.md').read_text(encoding='utf-8')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_analyze_existing_run():
    tmp = Path(tempfile.mkdtemp())
    try:
        run = REPO_ROOT / 'results' / 'DynMoE_results_e142a3d9377f' / 'run'
        _run([REPO_ROOT / 'scripts' / 'analyze_runs.py', run, '--out', tmp], ENV)
        rows = (tmp / 'runs.csv').read_text(encoding='utf-8').splitlines()
        assert len(rows) == 16                    # tiêu đề + 15 lượt (3 task × 5 fold)
        md = (tmp / 'summary.md').read_text(encoding='utf-8')
        assert 'gaussian x1' in md and '## Router có học không (Việc 3)' in md
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    run_tests(dict(globals()))
