"""Tầng 0 — sàng lọc R lần khởi tạo router mà không train.

Lấy token thật của fold train (đầu vào FFN của layer MoE trong BERT pretrained; các layer trước và attention
của layer đó không đổi khi chuyển MoE, nên đây đúng là x mà router nhìn thấy ở bước đầu), rồi với mỗi gate
seed dựng W bằng đúng init_router_matrix của gate nhóm và đo routing: mean k, tỉ lệ token k = 0,
tỉ lệ token bật mọi expert, độ lệch tải, cos lớn nhất giữa các cột.

Không cần Tutel. Chạy trên Colab (GPU cho nhanh) hoặc CPU:

    python scripts/screen_inits.py --config <run_dir>/run_config.json --gate_seeds 0-31 --out <thư mục ra>

Kết quả: screen0_<task>.csv và screen0.json. Tầng 0 chỉ loại lần bốc suy biến (ví dụ nhiều token k = 0),
không thay cho tầng 1: routing tốt tại khởi tạo chưa chắc cho loss tốt.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--tasks', nargs='+', default=None, help='mặc định: mọi task trong cấu hình')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--gate_seeds', default='0-31')
    p.add_argument('--n_examples', type=int, default=1024, help='số mẫu train của fold dùng để lấy token')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--out', required=True)
    return p.parse_args()


def layer_inputs(cfg, task, fold, n, batch_size, device):
    """Token thật (không padding) tại đầu vào FFN của layer MoE, shape [N, d]."""
    import torch
    from datasets import load_from_disk
    from transformers import AutoModel, AutoTokenizer
    exp = cfg['experiment']
    layer = int(exp['moe_layers'][0])
    data_path = Path(cfg['paths']['prepared_data']) / task
    pool = load_from_disk(str(data_path / 'dataset'))['train']
    split = json.loads((data_path / f'fold_{fold + 1:02d}.json').read_text())
    rows = pool.select(split['train_indices'][:n])
    keys = {'cola': ('sentence', None), 'mrpc': ('sentence1', 'sentence2'), 'rte': ('sentence1', 'sentence2'),
            'mnli': ('premise', 'hypothesis')}[task]
    snap = cfg['paths']['model_snapshot']
    tok = AutoTokenizer.from_pretrained(snap, cache_dir=cfg['paths']['cache'])
    model = AutoModel.from_pretrained(snap, cache_dir=cfg['paths']['cache']).to(device).eval()
    captured = []
    handle = model.encoder.layer[layer].intermediate.register_forward_pre_hook(
        lambda m, inp: captured.append(inp[0].detach()))
    xs = []
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            part = rows[i:i + batch_size]
            texts = (part[keys[0]],) if keys[1] is None else (part[keys[0]], part[keys[1]])
            enc = tok(*texts, max_length=exp['max_length'], truncation=True, padding=True,
                      return_tensors='pt').to(device)
            captured.clear()
            model(**enc)
            x = captured[0]
            xs.append(x[enc['attention_mask'].bool()].float().cpu())
    handle.remove()
    del model
    return torch.cat(xs), layer


def main():
    opt = parse()
    cfg = json.loads(Path(opt.config).read_text())
    exp = cfg['experiment']
    import torch
    import gate as group_gate
    import restart as rs
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    seeds = rs.parse_gate_seeds(opt.gate_seeds)
    out = Path(opt.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {'version': rs.RESTART_VERSION, 'config': str(Path(opt.config).resolve()),
              'gate_init': exp['gate_init'], 'gate_init_scale': exp['gate_init_scale'],
              'pool_size': exp['max_expert_num'], 'n_active': exp['num_experts'],
              'fold': opt.fold + 1, 'gate_seeds': seeds, 'tasks': {}}
    for task in (opt.tasks or exp['tasks']):
        x, layer = layer_inputs(cfg, task, opt.fold, opt.n_examples, opt.batch_size, device)
        rows = []
        for g in seeds:
            W = group_gate.init_router_matrix(x.shape[1], exp['max_expert_num'], exp['gate_init'],
                                              exp['gate_init_scale'], g)
            rows.append({'task': task, 'gate_seed': g, **rs.routing_proxies(x, W, exp['num_experts'])})
        with (out / f'screen0_{task}.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        report['tasks'][task] = {'layer': layer, 'n_tokens': int(x.shape[0]), 'rows': rows}
        mk = [r['mean_k'] for r in rows]
        k0 = [r['frac_k0'] for r in rows]
        print(f"{task}: {x.shape[0]} token | mean k {min(mk):.2f}–{max(mk):.2f} | "
              f"k=0 {min(k0):.4f}–{max(k0):.4f}", flush=True)
    (out / 'screen0.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('SCREEN0_OK', out / 'screen0.json')


if __name__ == '__main__':
    main()
