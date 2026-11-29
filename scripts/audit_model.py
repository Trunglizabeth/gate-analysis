"""Bước 1 — Kiểm kê tham số và audit layer MoE của DynMoE trên đúng cấu hình train.

Chạy trên Colab/GPU sau khi notebook đã cài Tutel bản vá của nhóm (Cell 06) và tạo run_config.json:

    cd <LANG>   # thư mục EMoE/Language của repo DynMoE (chứa moe_utils.py, dynmoe_cv_train.py)
    <PY> <repo>/scripts/audit_model.py --config <run_dir>/run_config.json --task mrpc --out <thư mục ra>

Script không train và không cập nhật trọng số (không gọi optimizer.step). Kết quả:
  audit_<task>.json   toàn bộ số liệu (bảng theo nhóm, từng tham số, kiểm tra expert, kiểm tra FFN)
  audit_<task>.md     bảng Markdown để dán vào báo cáo

Các kiểm tra:
  1. Bảng tham số theo nhóm: tổng / requires_grad / trong optimizer / nhận gradient ≠ 0 (một batch thật).
  2. Expert có phải bản sao của nhau không (expert_repeat = max_expert_num thì mỗi expert là cả FFN).
  3. Tại khởi tạo, đầu ra MoE (eval) so với FFN pretrained của layer đó. Với trọng số kết hợp chuẩn hóa
     (tổng bằng 1) và fc2_bias = b / max_expert_num, dự đoán: MoE(x) = FFN(x) − (1 − 1/P)·b.
  4. Tỉ lệ token có k = 0 ở chế độ train (đầu ra MoE của token đó bằng 0) và mean k.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, help='run_config.json do notebook tạo')
    p.add_argument('--task', choices=['mrpc', 'cola', 'rte', 'mnli'], required=True)
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--seed', type=int, default=0, help='model seed')
    p.add_argument('--gate_seed', type=int, default=None, help='mặc định bằng --seed (như fold_worker)')
    p.add_argument('--n_examples', type=int, default=32, help='số mẫu train dùng cho batch kiểm tra')
    p.add_argument('--out', required=True)
    return p.parse_args()


def set_gate_env(exp, gate_seed):
    # Cùng cách fold_worker gán biến môi trường, TRƯỚC khi dựng MoE.
    os.environ['DYNMOE_GATE_INIT_SEED'] = str(gate_seed)
    os.environ['DYNMOE_GATE_INIT'] = exp['gate_init']
    os.environ['DYNMOE_GATE_INIT_SCALE'] = str(float(exp['gate_init_scale']))
    os.environ['DYNMOE_GATE_BACKWARD'] = exp['gate_backward']
    os.environ['DYNMOE_GATE_EVAL_K0'] = exp['eval_k0_rule']


def trainer_argv(cfg, task, fold, seed):
    """Đúng các cờ fold_worker truyền cho dynmoe_cv_train (phần ảnh hưởng tới cấu trúc model)."""
    exp = cfg['experiment']
    return [
        'dynmoe_cv_train.py', '--task_name', task,
        '--model_name_or_path', cfg['paths']['model_snapshot'],
        '--to_MoE', '--gate_type', 'gated_multi_gate', '--adaptive_experts',
        '--num_experts', str(exp['num_experts']), '--max_expert_num', str(exp['max_expert_num']),
        '--expert_repeat', str(exp['expert_repeat']), '--random_cluster',
        '--moe_layers', *map(str, exp['moe_layers']),
        '--seeds', str(seed), '--learning_rates', str(exp['learning_rate']),
        '--aux_loss_weight', str(exp['aux_loss_weight']),
        '--weight_decay', str(exp['weight_decay']),
        '--per_device_train_batch_size', '32', '--max_length', str(exp['max_length']),
        '--cv_data_root', cfg['paths']['prepared_data'], '--cv_fold', str(fold),
        '--cv_holdout_split', exp['holdout_split'][task],
        '--cache_dir', cfg['paths']['cache'], '--output_dir', 'audit_unused',
    ] + (['--cv_router_no_decay'] if exp.get('router_no_decay') else [])


def build_optimizer(model, args):
    """Chép đúng cách dynmoe_cv_train chia param group (no_decay + router không decay)."""
    import torch
    no_decay = ['bias', 'LayerNorm.weight'] + (['mlp.gates.'] if args.cv_router_no_decay else [])
    groups = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0},
    ]
    return torch.optim.AdamW(groups, lr=args.learning_rates[0])


def load_batch(cfg, task, fold, n, tokenizer, max_length, device):
    from datasets import load_from_disk
    from transformers import DataCollatorWithPadding
    data_path = Path(cfg['paths']['prepared_data']) / task
    pool = load_from_disk(str(data_path / 'dataset'))['train']
    split = json.loads((data_path / f'fold_{fold + 1:02d}.json').read_text())
    ids = split['train_indices'][:n]
    rows = pool.select(ids)
    keys = {'cola': ('sentence', None), 'mrpc': ('sentence1', 'sentence2'), 'rte': ('sentence1', 'sentence2'),
            'mnli': ('premise', 'hypothesis')}[task]
    texts = (rows[keys[0]],) if keys[1] is None else (rows[keys[0]], rows[keys[1]])
    enc = tokenizer(*texts, max_length=max_length, truncation=True)
    feats = [{k: enc[k][i] for k in enc} | {'labels': rows['label'][i]} for i in range(len(rows))]
    batch = DataCollatorWithPadding(tokenizer)(feats)
    return {k: v.to(device) for k, v in batch.items()}, len(pool.features['label'].names)


def main():
    opt = parse()
    cfg_path = Path(opt.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    exp = cfg['experiment']
    gate_seed = opt.seed if opt.gate_seed is None else opt.gate_seed
    set_gate_env(exp, gate_seed)
    sys.path.insert(0, cfg['paths']['language'])

    import torch  # noqa: E402  (Windows: import torch trước datasets/pyarrow)
    import dynmoe_cv_train as train
    from moe_utils import bert_to_MoE
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    import param_audit as pa

    sys.argv = trainer_argv(cfg, opt.task, opt.fold, opt.seed)
    args = train.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(opt.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, cache_dir=args.cache_dir)
    batch, num_labels = load_batch(cfg, opt.task, opt.fold, opt.n_examples, tokenizer, args.max_length, device)
    config = AutoConfig.from_pretrained(args.model_name_or_path, num_labels=num_labels,
                                        finetuning_task=opt.task, cache_dir=args.cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name_or_path, config=config,
                                                               cache_dir=args.cache_dir)
    n_dense = sum(p.numel() for p in model.parameters())
    bert_to_MoE(args, model)
    model.to(device)
    layers = [int(i) for i in args.moe_layers]
    report = {'version': pa.PARAM_AUDIT_VERSION, 'config': str(cfg_path), 'task': opt.task,
              'fold': opt.fold + 1, 'model_seed': opt.seed, 'gate_seed': gate_seed,
              'experiment': {k: exp[k] for k in ('gate_init', 'gate_init_scale', 'moe_layers', 'num_experts',
                                                 'max_expert_num', 'expert_repeat', 'aux_loss_weight',
                                                 'weight_decay', 'learning_rate', 'router_no_decay')},
              'dense_bert_params': n_dense, 'layers': {}}

    for i in layers:
        layer = model.bert.encoder.layer[i]
        gate = layer.mlp.gates[0]
        mask = gate.experts_mask.detach().cpu() > 0.5
        info = {'experts': pa.expert_copy_report(layer.mlp.experts, mask),
                'active_experts_at_init': int(mask.sum()), 'pool_size': int(mask.numel())}

        # --- Kiểm tra 3: MoE (eval) so với FFN pretrained, trên token thật của batch ---
        captured = {}
        handle = layer.mlp.register_forward_pre_hook(lambda m, inp: captured.__setitem__('x', inp[0].detach()))
        model.eval()
        gate.keep_routing = True
        with torch.no_grad():
            model(**batch)
            handle.remove()
            x = captured['x']
            y_moe = layer.mlp(x).float()
            k_eval = gate.last_routing['k'].reshape(-1).float().cpu()
            y_ffn = layer.output.dense(layer.intermediate(x)).float()
            b = layer.output.dense.bias.detach().float()
            P = int(mask.numel())
            valid = batch['attention_mask'].bool().reshape(-1)
            d = x.shape[-1]
            diff_raw = (y_moe - y_ffn).reshape(-1, d)[valid]
            diff_pred = (y_moe + (1 - 1 / P) * b - y_ffn).reshape(-1, d)[valid]
            scale = y_ffn.reshape(-1, d)[valid].abs().mean()
        info['ffn_equivalence_eval'] = {
            'tokens': int(valid.sum()),
            'mean_abs_ffn_output': float(scale),
            'max_abs_diff_raw': float(diff_raw.abs().max()),
            'max_abs_diff_after_bias_offset': float(diff_pred.abs().max()),
            'predicted_bias_offset_norm': float(((1 - 1 / P) * b).norm()),
            # k trước khi kẹp về 1: token k = 0 lúc eval được gán one-hot (argmax_weight1).
            'eval_mean_k_raw': float(k_eval[valid.cpu()].mean()),
            'eval_frac_k0_raw': float((k_eval[valid.cpu()] == 0).float().mean()),
        }
        report['layers'][str(i)] = info

    # --- Kiểm tra 1 + 4: một bước forward/backward ở chế độ train, không cập nhật trọng số ---
    optimizer = build_optimizer(model, args)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    outputs = model(**batch)
    loss = outputs.loss.clone()
    aux = {}
    for i in layers:
        l_aux = getattr(model.bert.encoder.layer[i].mlp, 'l_aux', None)
        if l_aux is not None:
            aux[str(i)] = float(l_aux.detach())
            loss = loss + args.aux_loss_weight * l_aux
    loss.backward()
    valid = batch['attention_mask'].bool().reshape(-1).cpu()
    for i in layers:
        k = model.bert.encoder.layer[i].mlp.gates[0].last_routing['k'].reshape(-1).cpu()[valid]
        report['layers'][str(i)]['train_routing'] = {'mean_k': float(k.float().mean()),
                                                     'frac_k0': float((k == 0).float().mean())}
    rows, details = pa.parameter_table(model, layers, optimizer, with_grad=True)
    report.update({'task_loss': float(outputs.loss.detach()), 'aux_loss_unweighted': aux,
                   'table': rows, 'totals': pa.totals(rows), 'parameters': details})
    optimizer.zero_grad(set_to_none=True)

    out = Path(opt.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'audit_{opt.task}.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    md = [f'# Kiểm kê tham số — {opt.task}, fold {opt.fold + 1}, model seed {opt.seed}, gate seed {gate_seed}', '',
          f"BERT dense trước khi chuyển MoE: {n_dense:,} tham số. Cấu hình: `{json.dumps(report['experiment'])}`", '',
          pa.format_table(pa.router_rows(rows), 'Chỉ phần gate MoE: W (sim_matrix), G (gates), mask'), '',
          pa.format_table(rows, 'Toàn mô hình, sau một lần backward trên batch thật (không gọi optimizer.step)'), '']
    for i, info in report['layers'].items():
        e, f = info['experts'], info['ffn_equivalence_eval']
        md += [f'### Layer {i}', '',
               f"- Expert: {e['num_experts']} slot, mỗi expert {e['hidden_per_expert']} neuron ẩn; "
               f"bật lúc đầu {info['active_experts_at_init']}; giống hệt nhau: **{e['all_identical']}** "
               f"(khoảng cách tương đối lớn nhất giữa expert đang bật {e['max_rel_pair_dist_active']:.3g}).",
               f"- MoE so với FFN pretrained (eval, {f['tokens']} token): |chênh| lớn nhất {f['max_abs_diff_raw']:.3g}; "
               f"sau khi bù (1 − 1/P)·b: {f['max_abs_diff_after_bias_offset']:.3g} "
               f"(độ lớn trung bình đầu ra FFN {f['mean_abs_ffn_output']:.3g}).",
               f"- Train: mean k {info['train_routing']['mean_k']:.3f}, tỉ lệ token k = 0 "
               f"{info['train_routing']['frac_k0']:.3f}.", '']
    (out / f'audit_{opt.task}.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n'.join(md))
    print('AUDIT_OK', out / f'audit_{opt.task}.json')


if __name__ == '__main__':
    main()
