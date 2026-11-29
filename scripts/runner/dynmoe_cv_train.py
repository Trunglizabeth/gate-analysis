# coding=utf-8
# Trainer K-fold của nhóm dynmoe-gate-analysis. Sinh từ EMoE/Language/search_glue_no_trainer.py của DynMoE
# (commit 4927232, sha256 ce250606…) bằng các phép thay thế ở Cell 10 notebook 2026-11-24 (bản chạy e142a3d9377f,
# sha256 1b4f7bf4…), rồi sửa trực tiếp trong file này. Thay đổi sau đó: holdout phụ --cv_holdout2_split cho MNLI,
# fold val luôn là split 'validation', smoke trend kiểm đủ số lớp nhãn. MRPC/CoLA/RTE chạy như bản cũ.
# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" Finetuning a 🤗 Transformers model for sequence classification on GLUE."""
import argparse
import shutil
from router_logging import NullRouterMonitor, RouterMonitor
import time
from datasets import DatasetDict, load_from_disk
import json
import logging
import math
import os
import random
from pathlib import Path

import datasets
import evaluate
import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset
from huggingface_hub import Repository, create_repo
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import transformers
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PretrainedConfig,
    SchedulerType,
    default_data_collator,
    get_scheduler,
    BertForSequenceClassification,
    GPT2ForSequenceClassification,
)
from transformers.utils import check_min_version, get_full_repo_name, send_example_telemetry
from transformers.utils.versions import require_version

import numpy as np

# Will error if the minimal version of Transformers is not installed. Remove at your own risks.
check_min_version("4.31.0.dev0")

logger = get_logger(__name__)

require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/text-classification/requirements.txt")

task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a text classification task")
    parser.add_argument(
        "--task_name",
        type=str,
        default=None,
        help="The name of the glue task to train on.",
        choices=list(task_to_keys.keys()),
    )
    parser.add_argument(
        "--train_file", type=str, default=None, help="A csv or a json file containing the training data."
    )
    parser.add_argument(
        "--cache_dir", type=str, default='./.cache'
    )
    parser.add_argument(
        "--validation_file", type=str, default=None, help="A csv or a json file containing the validation data."
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help=(
            "The maximum total input sequence length after tokenization. Sequences longer than this will be truncated,"
            " sequences shorter will be padded if `--pad_to_max_length` is passed."
        ),
    )
    parser.add_argument(
        "--pad_to_max_length",
        action="store_true",
        help="If passed, pad all samples to `max_length`. Otherwise, dynamic padding is used.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If passed, will use a slow tokenizer (not backed by the 🤗 Tokenizers library).",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=32,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--learning_rates",
        type=float,
        default=[2e-5, 3e-5, 5e-5],
        nargs="+",
        help="Initial learning rates (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=10, help="Total number of training epochs to perform.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument(
        "--num_warmup_steps", type=int, default=0, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument("--output_dir", type=str, default="", help="Where to store the final model.")
    parser.add_argument("--seeds", type=int, default=[0, 1, 2], nargs="+", help="seeds for reproducible training.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument(
        "--hub_model_id", type=str, help="The name of the repository to keep in sync with the local `output_dir`."
    )
    parser.add_argument("--hub_token", type=str, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--checkpointing_steps",
        type=str,
        default=None,
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="If the training should continue from a checkpoint folder.",
    )
    parser.add_argument(
        "--with_tracking",
        action="store_true",
        help="Whether to enable experiment trackers for logging.",
    )
    parser.set_defaults(with_tracking=True)
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`,'
            ' `"wandb"`, `"comet_ml"` and `"clearml"`. Use `"all"` (default) to report to all integrations.'
            "Only applicable when `--with_tracking` is passed."
        ),
    )
    parser.add_argument(
        "--ignore_mismatched_sizes",
        action="store_true",
        help="Whether or not to enable to load a pretrained model whose head dimensions are different.",
    )
    
    parser.add_argument(
        "--load_model",
        default=None,)
    
    parser.add_argument('--use_fp16', action='store_true', help='Use fp16 precision.')
    parser.add_argument('--to_MoE', action='store_true')
    # parser.add_argument('--moe_layers', type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 
    #                                                     12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
    #                                                     ], nargs='*')
    parser.add_argument('--moe_layers', type=int, default=[10,11], nargs='*')
    
    parser.add_argument('--num_experts', type=int, default=16)
    # parser.add_argument('--add_expert_size', type=float, default=0)
    parser.add_argument('--top_k', type=int, default=4)
    parser.add_argument('--expert_repeat', type=int, default=1)
    parser.add_argument('--add_expert_size', type=int, default=0)
    parser.add_argument('--key_gate', action='store_true')
    parser.add_argument('--gate_type', type=str, default='top', choices=['top', 'cosine_top', 'gated_multi_gate', 'gated_multi_gate_t'])
    parser.add_argument('--one_score', action='store_true')
    parser.add_argument('--random_init_gate', action='store_true')
    parser.add_argument('--normalize_one_score_gate', action='store_true')
    parser.add_argument('--one_score_gate_update_momentum', type=float, default=0.0)
    parser.add_argument('--moe_drop', type=float, default=0.1)
    
    parser.add_argument('--freeze', default=[], nargs='*', type=str, help='freeze part in backbone model') # ['embeddings', 'attention', 'blocks', 'patch_embed', 'cls_token', 'norm', 'pos_embed']
    parser.add_argument('--freeze_layer', default=[], nargs='*', type=int, help='freeze part in backbone model') # ['blocks', 'patch_embed', 'cls_token', 'norm', 'pos_embed']
    parser.add_argument('--tune_moe_layers_only', action='store_true')
    
    
    parser.add_argument('--aux_loss_weight', type=float, default=0.01)
    parser.add_argument('--gate_noise', type=float, default=1.0)
    parser.add_argument('--capacity_factor', type=float, default=1.5)
    parser.add_argument('--save_model', action='store_true')
    
    parser.add_argument('--noise_tuning', type=float, default=0.0)
    
    parser.add_argument('--random_cluster', action='store_true')
    
    # adaptive moe
    parser.add_argument('--max_expert_num', default=8, type=int, help='max number of experts')
    parser.add_argument('--adaptive_experts', action='store_true')
    parser.add_argument('--is_gshard_loss', action='store_true')
    
    
    

    parser.add_argument('--cv_data_root', required=True)
    parser.add_argument('--cv_fold', type=int, required=True)
    parser.add_argument('--cv_holdout_split', required=True)
    # Holdout phụ (MNLI: validation_mismatched). Chỉ chấm và ghi log, không tham gia chọn epoch.
    parser.add_argument('--cv_holdout2_split', default=None)
    # Chế độ smoke xu hướng loss: > 0 thì chỉ dùng tập con cố định (xem Cell 12b). Mặc định 0 = dùng đủ dữ liệu.
    parser.add_argument('--cv_trend_train', type=int, default=0)
    parser.add_argument('--cv_trend_val', type=int, default=0)
    parser.add_argument('--cv_trend_holdout', type=int, default=0)
    parser.add_argument('--cv_trend_seed', type=int, default=0)
    parser.add_argument('--cv_patience', type=int, default=0)
    parser.add_argument('--cv_min_epochs', type=int, default=1)
    parser.add_argument('--cv_router_no_decay', action='store_true')
    parser.add_argument('--cv_router_capture', type=int, default=64)
    parser.add_argument('--cv_min_delta', type=float, default=1e-4)
    parser.add_argument('--cv_w_diagnostics', action='store_true')
    # Biến thể cho Việc 3–5 (mặc định tắt: chạy đúng như bản cũ).
    parser.add_argument('--cv_router_lr', type=float, default=None,
                        help='learning rate riêng cho router (sim_matrix, gates); mặc định dùng lr chung')
    parser.add_argument('--cv_freeze_router', action='store_true', help='giữ router cố định tại khởi tạo')
    parser.add_argument('--cv_router_epoch0', action='store_true',
                        help='chấm holdout trước khi train để lưu routing ở epoch 0 (router_epoch0.json + npz)')
    args = parser.parse_args()

    # Sanity checks
    if args.task_name is None and args.train_file is None and args.validation_file is None:
        raise ValueError("Need either a task name or a training/validation file.")
    else:
        if args.train_file is not None:
            extension = args.train_file.split(".")[-1]
            assert extension in ["csv", "json"], "`train_file` should be a csv or a json file."
        if args.validation_file is not None:
            extension = args.validation_file.split(".")[-1]
            assert extension in ["csv", "json"], "`validation_file` should be a csv or a json file."

    if args.push_to_hub:
        assert args.output_dir is not None, "Need an `output_dir` to create a repo when `--push_to_hub` is passed."

    return args

def average_metric(metrics):
    if len(metrics) == 0:
        return 0.0
    else:
        return sum(metrics.values()) / len(metrics)



def _cv_weight_snapshot(model):
    # W ở đây được định nghĩa rõ là ma trận router sim_matrix.
    return {name: p.detach().float().cpu().clone()
            for name, p in model.named_parameters() if 'sim_matrix' in name}

def _cv_weight_stats(model, before):
    current = _cv_weight_snapshot(model)
    old_norm = sum(float(w.square().sum()) for w in before.values()) ** 0.5
    new_norm = sum(float(w.square().sum()) for w in current.values()) ** 0.5
    delta = sum(float((current[n] - w).square().sum())
                for n, w in before.items()) ** 0.5
    return {'router_W_norm': new_norm,
            'router_W_relative_change': delta / (old_norm + 1e-12)}

def _cv_gate_grad_norm(model, scale):
    values = [float((p.grad.detach().float() / scale).square().sum())
              for n, p in model.named_parameters()
              if 'sim_matrix' in n and p.grad is not None]
    norm = sum(values) ** 0.5
    return norm if math.isfinite(norm) else None

def _cv_active_experts(model, layers):
    return {str(i): int(model.bert.encoder.layer[i].mlp.gates[0]
                        .experts_mask.detach().sum().item()) for i in layers}

def _cv_reset_training_rng(model, seed, output_dir):
    router = _cv_weight_snapshot(model)
    if not router:
        raise RuntimeError('Không tìm thấy router sim_matrix sau khi tạo MoE.')
    column_norms = [torch.linalg.vector_norm(w, dim=0) for w in router.values()]
    for norms in column_norms:
        expected = float(os.environ.get('DYNMOE_GATE_INIT_SCALE', '1.0'))
        if not torch.allclose(norms, torch.full_like(norms, expected), atol=1e-5 * expected, rtol=1e-5):
            raise RuntimeError(f'Router phải có độ dài cột {expected} lúc khởi tạo.')
    expected = float(os.environ.get('DYNMOE_GATE_INIT_SCALE', '1.0'))
    report = {'gate_init': os.environ.get('DYNMOE_GATE_INIT', 'orthogonal'),
              'gate_init_scale': expected,
              'gate_backward': os.environ.get('DYNMOE_GATE_BACKWARD', 'formula'),
              'eval_k0_rule': os.environ.get('DYNMOE_GATE_EVAL_K0', 'argmax_weight1'),
              'model_seed': int(seed),
              'training_rng_reset_to_model_seed': True,
              'routers': list(router),
              'max_column_norm_error': max((norms - expected).abs().max().item() for norms in column_norms)}
    # Gate upstream gọi torch.manual_seed(1). Khôi phục seed sau khi tạo tất cả layer MoE.
    set_seed(int(seed))
    Path(output_dir, 'router_init.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('ROUTER_INIT_OK ' + json.dumps(report), flush=True)

def _cv_router_brief(router):
    brief = {}
    for layer, entry in router.items():
        tr, ho, gr = entry.get('train') or {}, entry.get('holdout') or {}, entry.get('grad') or {}
        brief[layer] = {'train_mean_k': tr.get('mean_k'), 'train_frac_k0': tr.get('frac_k0'),
                        'holdout_mean_k': ho.get('mean_k'), 'holdout_frac_k0': ho.get('frac_k0'),
                        'rho_median': gr.get('rho_median'),
                        'w_norm_mean': sum(entry['params']['w_norm']) / len(entry['params']['w_norm']),
                        'active': sum(entry['params']['active'])}
    return brief

def _cv_checkpoint_bytes(state):
    # Dự phòng 8 MiB cho metadata của PyTorch và các file tokenizer.
    return 8 * 1024**2 + sum(
        value.numel() * (2 if value.is_floating_point() else value.element_size())
        for value in state.values() if torch.is_tensor(value)
    )

def _cv_save_fp16(model, output_dir):
    path = Path(output_dir, 'best_val_loss_ckpt.pth')
    temporary_path = path.with_suffix('.pth.tmp')
    state = model.state_dict()
    required = _cv_checkpoint_bytes(state)
    available = shutil.disk_usage(path.parent).free
    if available < required:
        raise OSError(f'Checkpoint FP16 cần {required / 1024**3:.2f} GiB trống, '
                      f'còn {available / 1024**3:.2f} GiB tại {path.parent}.')
    # Giữ dtype của tensor nguyên/bool và metadata của state_dict.
    for name, value in state.items():
        if torch.is_tensor(value):
            dtype = torch.float16 if value.is_floating_point() else value.dtype
            state[name] = value.detach().to(device='cpu', dtype=dtype)
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return {'filename': path.name, 'precision': 'fp16', 'size_bytes': path.stat().st_size}

def main(args, seed=0, lr=3e-5):

    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    # If we're using tracking, we also need to initialize it here and it will by default pick up all supported trackers
    # in the environment
    output_dir = os.path.join(args.output_dir, f"s{seed}_lr{lr}")
    print(output_dir)

    accelerator = (
        Accelerator(log_with=args.report_to, project_dir=output_dir, mixed_precision= "fp16" if args.use_fp16 else None) if args.with_tracking else Accelerator(mixed_precision= "fp16" if args.use_fp16 else None)
    )

    if accelerator.is_local_main_process:   
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S",
            level=logging.WARN,
            # filename=os.path.join(output_dir, "default.log"),
        )
        
        if 'done' in os.listdir(output_dir):
            print("task already done")
            with open(os.path.join(output_dir, 'done'), 'r') as f:
                best_eval_metric = json.load(f)
                return best_eval_metric, average_metric(best_eval_metric)
    accelerator.wait_for_everyone()
        
    # Make one log on every process with the configuration for debugging.
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    set_seed(seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.push_to_hub:
            if args.hub_model_id is None:
                repo_name = get_full_repo_name(Path(output_dir).name, token=args.hub_token)
            else:
                repo_name = args.hub_model_id
            create_repo(repo_name, exist_ok=True, token=args.hub_token)
            repo = Repository(output_dir, clone_from=repo_name, token=args.hub_token)

            with open(os.path.join(output_dir, ".gitignore"), "w+") as gitignore:
                if "step_*" not in gitignore:
                    gitignore.write("step_*\n")
                if "epoch_*" not in gitignore:
                    gitignore.write("epoch_*\n")
        elif output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # Get the datasets: you can either provide your own CSV/JSON training and evaluation files (see below)
    # or specify a GLUE benchmark task (the dataset will be downloaded automatically from the datasets Hub).

    # For CSV/JSON files, this script will use as labels the column called 'label' and as pair of sentences the
    # sentences in columns called 'sentence1' and 'sentence2' if such column exists or the first two columns not named
    # label if at least two columns are provided.

    # If the CSVs/JSONs contain only one non-label column, the script does single sentence classification on this
    # single column. You can easily tweak this behavior (see below)

    # In distributed training, the load_dataset function guarantee that only one local process can concurrently
    # download the dataset.
    if args.task_name is not None:
        # Downloading and loading a dataset from the hub.

        data_path = Path(args.cv_data_root) / args.task_name
        full = load_from_disk(str(data_path / 'dataset'))
        split = json.loads((data_path / f'fold_{args.cv_fold + 1:02d}.json').read_text())
        pool = full['train']
        assert split['dataset_fingerprint'] == pool._fingerprint
        train_ids, val_ids = split['train_indices'], split['val_indices']
        assert not set(train_ids).intersection(val_ids)
        assert len(train_ids) + len(val_ids) == len(pool)
        assert sorted(train_ids + val_ids) == list(range(len(pool)))
        # Holdout chính thức: đưa vào cùng DatasetDict để được tokenize bằng đúng preprocess_function của train.
        holdout = full[args.cv_holdout_split]
        assert len(holdout) > 0 and min(holdout['label']) >= 0, 'Holdout không có nhãn gold.'
        assert holdout.column_names == pool.column_names
        raw_datasets = DatasetDict({'train': pool.select(train_ids),
                                    'validation': pool.select(val_ids),
                                    'holdout': holdout})
        if args.cv_holdout2_split:
            holdout2 = full[args.cv_holdout2_split]
            assert len(holdout2) > 0 and min(holdout2['label']) >= 0, 'Holdout phụ không có nhãn gold.'
            assert holdout2.column_names == pool.column_names
            raw_datasets['holdout2'] = holdout2
        if args.cv_trend_train > 0:
            # Smoke xu hướng loss: tập con cố định theo seed riêng. Chỉ để xem dạng đường loss, không phải kết quả.
            rng = np.random.RandomState(args.cv_trend_seed)

            def _subset(ds, n):
                ids = np.sort(rng.choice(len(ds), size=min(n, len(ds)), replace=False))
                return ds.select(ids.tolist())

            sub_train = _subset(raw_datasets['train'], args.cv_trend_train)
            sub_val = _subset(raw_datasets['validation'], args.cv_trend_val)
            sub_holdout = _subset(raw_datasets['holdout'], args.cv_trend_holdout)
            parts = {'train': sub_train, 'validation': sub_val, 'holdout': sub_holdout}
            if 'holdout2' in raw_datasets:
                parts['holdout2'] = _subset(raw_datasets['holdout2'], args.cv_trend_holdout)
            n_classes = len(pool.features['label'].names)
            for part in parts.values():
                assert len(set(part['label'])) == n_classes, 'Tập con smoke thiếu lớp nhãn.'
            raw_datasets = DatasetDict(parts)
            print(f"TREND_SMOKE subset: train={len(sub_train)}, val={len(sub_val)}, holdout={len(sub_holdout)}", flush=True)
        Path(output_dir, 'split.json').write_text(json.dumps(split, indent=2))
        print(f"FOLD {args.cv_fold+1}: train={len(train_ids)}, val={len(val_ids)}, "
              f"holdout[{args.cv_holdout_split}]={len(holdout)}", flush=True)

    else:
        # Loading the dataset from local csv or json file.
        data_files = {}
        if args.train_file is not None:
            data_files["train"] = args.train_file
        if args.validation_file is not None:
            data_files["validation"] = args.validation_file
        extension = (args.train_file if args.train_file is not None else args.validation_file).split(".")[-1]
        raw_datasets = load_dataset(extension, data_files=data_files, cache_dir=args.cache_dir)
    # See more about loading any type of standard or custom dataset at
    # https://huggingface.co/docs/datasets/loading_datasets.html.

    # Labels
    if args.task_name is not None:
        is_regression = args.task_name == "stsb"
        if not is_regression:
            label_list = raw_datasets["train"].features["label"].names
            num_labels = len(label_list)
        else:
            num_labels = 1
    else:
        # Trying to have good defaults here, don't hesitate to tweak to your needs.
        is_regression = raw_datasets["train"].features["label"].dtype in ["float32", "float64"]
        if is_regression:
            num_labels = 1
        else:
            # A useful fast method:
            # https://huggingface.co/docs/datasets/package_reference/main_classes.html#datasets.Dataset.unique
            label_list = raw_datasets["train"].unique("label")
            label_list.sort()  # Let's sort it for determinism
            num_labels = len(label_list)

    # Load pretrained model and tokenizer
    #
    # In distributed training, the .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.
    config = AutoConfig.from_pretrained(args.model_name_or_path, 
                                        num_labels=num_labels, 
                                        finetuning_task=args.task_name,
                                        cache_dir=args.cache_dir,)
    if args.load_model and os.path.exists(args.load_model):
        print('load model from', args.load_model)
        tokenizer = torch.load(args.load_model+'/tokenizer.pth')
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, 
                                                use_fast=not args.use_slow_tokenizer,
                                                cache_dir=args.cache_dir,)

    if args.load_model and os.path.exists(args.load_model+'/best_model.pth'):
        model = torch.load(args.load_model+'/best_model.pth')
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name_or_path,
            from_tf=bool(".ckpt" in args.model_name_or_path),
            config=config,
            ignore_mismatched_sizes=args.ignore_mismatched_sizes,
            cache_dir=args.cache_dir,
        )
        
    if args.to_MoE:
        from moe_utils import bert_to_MoE, gpt_to_MoE
        if 'bert' in args.model_name_or_path:
            bert_to_MoE(args, model)
        elif 'gpt' in args.model_name_or_path:
            gpt_to_MoE(args, model)
        if args.one_score:
            for name, param in model.named_parameters():
                if 'gate' in name:
                    print('freeze', name)
                    param.requires_grad = False
        # print(model)
    
    if args.to_MoE:
        _cv_reset_training_rng(model, seed, output_dir)
        if args.cv_freeze_router:
            frozen = [n for n, p in model.named_parameters()
                      if 'mlp.gates.' in n and (n.endswith('sim_matrix') or n.endswith('.gates'))]
            assert frozen, 'Không thấy tham số router để đóng băng.'
            for n, p in model.named_parameters():
                if n in frozen:
                    p.requires_grad = False
            print('ROUTER_FROZEN', frozen, flush=True)
        router_monitor = RouterMonitor(model, args.moe_layers, args.aux_loss_weight, output_dir,
                                       capture_examples=args.cv_router_capture)
    else:
        # BERT dense (đối chứng của Việc 3): không có router; vẫn đặt lại RNG như nhánh MoE.
        set_seed(int(seed))
        Path(output_dir, 'router_init.json').write_text(json.dumps(
            {'gate_init': 'dense', 'model_seed': int(seed), 'training_rng_reset_to_model_seed': True}, indent=2),
            encoding='utf-8')
        router_monitor = NullRouterMonitor()

    if args.freeze or args.freeze_layer or args.tune_moe_layers_only:
        print("====== Freeze ======")
        print("freeze", args.freeze)
        print("freeze_layer", args.freeze_layer)
        for n, p in model.named_parameters():
            n_list = n.split('.')
            freeze_flag = False
            if set(args.freeze).intersection(set(n_list)):
                freeze_flag = True
            if 'gpt' in args.model_name_or_path:
                if 'h' in n_list:
                    temp_layer = int(n_list[n_list.index('h') + 1])
                    if temp_layer in args.freeze_layer:
                        freeze_flag = True
                    if args.tune_moe_layers_only:
                        if temp_layer not in args.moe_layers:
                            freeze_flag = True
                if args.tune_moe_layers_only and ('wte' in n_list or 'wpe' in n_list):
                    freeze_flag = True
            elif 'bert' in args.model_name_or_path:
                if 'layer' in n_list:
                    temp_layer = int(n_list[n_list.index('layer') + 1])
                    if temp_layer in args.freeze_layer:
                        freeze_flag = True
                    if args.tune_moe_layers_only:
                        if temp_layer not in args.moe_layers:
                            freeze_flag = True
                if args.tune_moe_layers_only and 'embeddings' in n_list:
                    freeze_flag = True
            if freeze_flag:
                p.requires_grad = False
                logger.warning(f'freeze: {n}')
            else:
                p.requires_grad = True
                logger.warning(f'****train: {n}')

        
    if args.noise_tuning:
        print("====== Noise Tuning ======")
        for name, param in model.named_parameters():
            if 'classifier' not in name and 'score' not in name:
                model.state_dict()[name][:] += ((torch.rand(param.size())-0.5)*args.noise_tuning*torch.std(param)).to(param.device)
                        
    if args.load_model and os.path.exists(args.load_model+'/best_model_ckpt.pth'):
        print('load model check point from', args.load_model)
        model.load_state_dict(torch.load(args.load_model+'/best_model_ckpt.pth'))
    
    if 'gpt' in args.model_name_or_path:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    # Preprocessing the datasets
    if args.task_name is not None:
        sentence1_key, sentence2_key = task_to_keys[args.task_name]
    else:
        # Again, we try to have some nice defaults but don't hesitate to tweak to your use case.
        non_label_column_names = [name for name in raw_datasets["train"].column_names if name != "label"]
        if "sentence1" in non_label_column_names and "sentence2" in non_label_column_names:
            sentence1_key, sentence2_key = "sentence1", "sentence2"
        else:
            if len(non_label_column_names) >= 2:
                sentence1_key, sentence2_key = non_label_column_names[:2]
            else:
                sentence1_key, sentence2_key = non_label_column_names[0], None

    # Some models have set the order of the labels to use, so let's make sure we do use it.
    label_to_id = None
    if (
        model.config.label2id != PretrainedConfig(num_labels=num_labels).label2id
        and args.task_name is not None
        and not is_regression
    ):
        # Some have all caps in their config, some don't.
        label_name_to_id = {k.lower(): v for k, v in model.config.label2id.items()}
        if sorted(label_name_to_id.keys()) == sorted(label_list):
            logger.info(
                f"The configuration of the model provided the following label correspondence: {label_name_to_id}. "
                "Using it!"
            )
            label_to_id = {i: label_name_to_id[label_list[i]] for i in range(num_labels)}
        else:
            logger.warning(
                "Your model seems to have been trained with labels, but they don't match the dataset: ",
                f"model labels: {sorted(label_name_to_id.keys())}, dataset labels: {sorted(label_list)}."
                "\nIgnoring the model labels as a result.",
            )
    elif args.task_name is None and not is_regression:
        label_to_id = {v: i for i, v in enumerate(label_list)}

    if label_to_id is not None:
        model.config.label2id = label_to_id
        model.config.id2label = {id: label for label, id in config.label2id.items()}
    elif args.task_name is not None and not is_regression:
        model.config.label2id = {l: i for i, l in enumerate(label_list)}
        model.config.id2label = {id: label for label, id in config.label2id.items()}

    padding = "max_length" if args.pad_to_max_length else False

    def preprocess_function(examples):
        # Tokenize the texts
        texts = (
            (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
        )
        result = tokenizer(*texts, padding=padding, max_length=args.max_length, truncation=True)

        if "label" in examples:
            if label_to_id is not None:
                # Map labels to IDs (not necessary for GLUE tasks)
                result["labels"] = [label_to_id[l] for l in examples["label"]]
            else:
                # In all cases, rename the column to labels because the model will expect that.
                result["labels"] = examples["label"]
        return result

    with accelerator.main_process_first():
        processed_datasets = raw_datasets.map(
            preprocess_function,
            batched=True,
            remove_columns=raw_datasets["train"].column_names,
            desc="Running tokenizer on dataset",
        )

    train_dataset = processed_datasets["train"]
    eval_dataset = processed_datasets["validation"]  # fold val của CV, mọi task (kể cả MNLI)

    # Log a few random samples from the training set:
    for index in random.sample(range(len(train_dataset)), 3):
        logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")

    # DataLoaders creation:
    if args.pad_to_max_length:
        # If padding was already done ot max length, we use the default data collator that will just convert everything
        # to tensors.
        data_collator = default_data_collator
    else:
        # Otherwise, `DataCollatorWithPadding` will apply dynamic padding for us (by padding to the maximum length of
        # the samples passed). When using mixed precision, we add `pad_to_multiple_of=8` to pad all tensors to multiple
        # of 8s, which will enable the use of Tensor Cores on NVIDIA hardware with compute capability >= 7.5 (Volta).
        data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=(8 if accelerator.use_fp16 else None))

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=data_collator, batch_size=args.per_device_train_batch_size
    )
    eval_dataloader = DataLoader(eval_dataset, collate_fn=data_collator, batch_size=args.per_device_eval_batch_size)
    holdout_dataloader = DataLoader(processed_datasets['holdout'], shuffle=False, collate_fn=data_collator,
                                    batch_size=args.per_device_eval_batch_size,
                                    generator=torch.Generator().manual_seed(seed))

    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "LayerNorm.weight"] + (["mlp.gates."] if args.cv_router_no_decay else [])
    if args.cv_router_no_decay:
        router_names = [n for n, _ in model.named_parameters() if "mlp.gates." in n]
        assert any(n.endswith("sim_matrix") for n in router_names), "Không thấy tham số router."
        print("ROUTER_NO_DECAY", router_names, flush=True)
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    if args.cv_router_lr is not None:
        # Router thành nhóm riêng với lr riêng; scheduler tuyến tính giảm mọi nhóm theo cùng tỉ lệ.
        router_ids = {id(p) for n, p in model.named_parameters() if 'mlp.gates.' in n}
        assert router_ids, 'Không thấy tham số router.'
        router_group = {'params': [p for n, p in model.named_parameters() if id(p) in router_ids],
                        'weight_decay': 0.0 if args.cv_router_no_decay else args.weight_decay,
                        'lr': args.cv_router_lr}
        for group in optimizer_grouped_parameters:
            group['params'] = [p for p in group['params'] if id(p) not in router_ids]
        optimizer_grouped_parameters.append(router_group)
        print('ROUTER_LR', args.cv_router_lr, flush=True)
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=lr)

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    # Prepare everything with our `accelerator`.
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )
    holdout_dataloader = accelerator.prepare(holdout_dataloader)
    holdout2_dataloader = None
    if 'holdout2' in processed_datasets:
        holdout2_dataloader = accelerator.prepare(DataLoader(
            processed_datasets['holdout2'], shuffle=False, collate_fn=data_collator,
            batch_size=args.per_device_eval_batch_size))

    # We need to recalculate our total training steps as the size of the training dataloader may have changed
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # Figure out how many steps we should save the Accelerator states
    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if args.with_tracking:
        experiment_config = vars(args)
        # TensorBoard cannot log Enums, need the raw value
        # try:
        #     experiment_config["lr_scheduler_type"] = experiment_config["lr_scheduler_type"].value
        # except AttributeError:
        #     experiment_config["lr_scheduler_type"] = experiment_config["lr_scheduler_type"]
        accelerator.init_trackers("glue_no_trainer")

    # Get the metric function
    if args.task_name is not None:
        # metric = evaluate.load("glue", args.task_name, cache_dir=args.cache_dir)
        metric = evaluate.load("./dataset/glue/metrics.py", args.task_name)
    else:
        metric = evaluate.load("accuracy")

    # Train!
    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    completed_steps = 0
    starting_epoch = 0
    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint is not None or args.resume_from_checkpoint != "":
            accelerator.print(f"Resumed from checkpoint: {args.resume_from_checkpoint}")
            accelerator.load_state(args.resume_from_checkpoint)
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = [f.name for f in os.scandir(os.getcwd()) if f.is_dir()]
            dirs.sort(key=os.path.getctime)
            path = dirs[-1]  # Sorts folders by date modified, most recent checkpoint is the last
        # Extract `epoch_{i}` or `step_{i}`
        training_difference = os.path.splitext(path)[0]

        if "epoch" in training_difference:
            starting_epoch = int(training_difference.replace("epoch_", "")) + 1
            resume_step = None
            completed_steps = starting_epoch * num_update_steps_per_epoch
        else:
            # need to multiply `gradient_accumulation_steps` to reflect real steps
            resume_step = int(training_difference.replace("step_", "")) * args.gradient_accumulation_steps
            starting_epoch = resume_step // len(train_dataloader)
            resume_step -= starting_epoch * len(train_dataloader)
            completed_steps = resume_step // args.gradient_accumulation_step

    # update the progress_bar if load from checkpoint
    progress_bar.update(completed_steps)
    
    best_metric = -float('inf')
    best_val_loss = float('inf')
    plateau_epochs = 0
    checkpoint_estimated_bytes = _cv_checkpoint_bytes(accelerator.unwrap_model(model).state_dict())
    best_eval_metric = {}
    all_eval_results = {}

    # adaptive begin record
    # if args.to_MoE and args.adaptive_experts:
    #     if 'bert' in args.model_name_or_path:
    #         for i, layer in enumerate(model.bert.encoder.layer):
    #             if i in args.moe_layers:
    #                 layer.mlp.begin_record_routing()
    #     elif 'gpt' in args.model_name_or_path:
    #         for i, layer in enumerate(model.transformer.h):
    #             if i in args.moe_layers:
    #                 layer.mlp.begin_record_routing()

    if args.to_MoE and args.cv_router_epoch0:
        # Routing trước khi train (epoch 0) trên holdout; giữ nguyên trạng thái RNG để phần train không đổi.
        rng_state = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                     torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        model.eval()
        with torch.no_grad():
            for holdout_batch in holdout_dataloader:
                router_monitor.set_batch(holdout_batch, 'holdout', capture=True)
                model(**holdout_batch)
        epoch0 = router_monitor.end_epoch(0)
        Path(output_dir, 'router_epoch0.json').write_text(json.dumps(epoch0, allow_nan=False), encoding='utf-8')
        random.setstate(rng_state[0]); np.random.set_state(rng_state[1]); torch.set_rng_state(rng_state[2])
        if rng_state[3] is not None:
            torch.cuda.set_rng_state_all(rng_state[3])
        print('ROUTER_EPOCH0 ' + json.dumps(_cv_router_brief(epoch0)), flush=True)

    for epoch in range(starting_epoch, args.num_train_epochs):
        
        epoch_started = time.perf_counter()
        train_examples_seen = 0
        train_task_sum, train_aux_sum = 0.0, 0.0
        grad_norms = []
        w_before = _cv_weight_snapshot(model) if args.cv_w_diagnostics else {}
        torch.cuda.reset_peak_memory_stats()
        model.train()
        if args.with_tracking:
            total_loss = 0
        if args.resume_from_checkpoint and epoch == starting_epoch and resume_step is not None:
            # We skip the first `n` batches in the dataloader when resuming from a checkpoint
            active_dataloader = accelerator.skip_first_batches(train_dataloader, resume_step)
        else:
            active_dataloader = train_dataloader            
        
        for step, batch in enumerate(active_dataloader):

            # adaptive begin
            if args.to_MoE and args.adaptive_experts and step == len(train_dataloader) // 2:
                if 'bert' in args.model_name_or_path:
                    # print('aaa')
                    for i, layer in enumerate(model.bert.encoder.layer):
                        if i in args.moe_layers:
                            layer.mlp.begin_record_routing()
                elif 'gpt' in args.model_name_or_path:
                    for i, layer in enumerate(model.transformer.h):
                        if i in args.moe_layers:
                            layer.mlp.begin_record_routing()

            router_monitor.set_batch(batch, 'train')
            outputs = model(**batch)
            task_loss = outputs.loss
            # Clone để việc cộng auxiliary loss không sửa outputs.loss tại chỗ.
            loss = task_loss.clone()

            # print(model)
            
            if args.to_MoE and  args.aux_loss_weight > 0:
                if 'bert' in args.model_name_or_path:
                    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                        for i, layer in enumerate(model.module.bert.encoder.layer):
                            if i in args.moe_layers and getattr(layer.mlp, 'l_aux', None) is not None:
                     
                                loss += layer.mlp.l_aux * args.aux_loss_weight
                    else:
                        for i, layer in enumerate(model.bert.encoder.layer):
                            if i in args.moe_layers and getattr(layer.mlp, 'l_aux', None) is not None:
                     
                                loss += layer.mlp.l_aux * args.aux_loss_weight
                            
                elif 'gpt' in args.model_name_or_path:
                    for i, layer in enumerate(model.transformer.h):
                        if i in args.moe_layers and getattr(layer.mlp, 'l_aux', None) is not None:
    
                            loss += layer.mlp.l_aux * args.aux_loss_weight
            
            # We keep track of the loss at each epoch
            if args.with_tracking:
                n = batch['labels'].shape[0]
                if not torch.isfinite(loss):
                    raise FloatingPointError('Loss không hữu hạn; dừng để kiểm tra.')
                total_loss += loss.detach().float() * n
                train_examples_seen += n
                train_task_sum += task_loss.detach().float().item() * n
                train_aux_sum += (loss.detach().float().item() - task_loss.detach().float().item()) * n
            loss = loss / args.gradient_accumulation_steps
            accelerator.backward(loss)
            if step % args.gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                if args.cv_w_diagnostics:
                    scale = accelerator.scaler.get_scale() if accelerator.scaler is not None else 1.0
                    norm = _cv_gate_grad_norm(model, scale)
                    if norm is not None:
                        grad_norms.append(norm)
                router_monitor.on_after_backward(
                    accelerator.scaler.get_scale() if accelerator.scaler is not None else 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                progress_bar.update(1)
                completed_steps += 1
            
            if args.to_MoE and args.one_score:
                if 'bert' in args.model_name_or_path:
                    for i, layer in enumerate(model.bert.encoder.layer):
                        if i in args.moe_layers:
                            layer.mlp.update_one_score_gate()
                elif 'gpt' in args.model_name_or_path:
                    for i, layer in enumerate(model.transformer.h):
                        if i in args.moe_layers:
                            layer.mlp.update_one_score_gate()
               
            if isinstance(checkpointing_steps, int):
                if completed_steps % checkpointing_steps == 0:
                    temp_output_dir = f"step_{completed_steps }"
                    if output_dir is not None:
                        temp_output_dir = os.path.join(output_dir, temp_output_dir)
                    accelerator.save_state(temp_output_dir)

            # adaptive update
            if args.to_MoE and args.adaptive_experts and step == (len(train_dataloader) * 3) // 4:
                if 'bert' in args.model_name_or_path:
                    # print('aaa')
                    for i, layer in enumerate(model.bert.encoder.layer):
                        if i in args.moe_layers:
                            layer.mlp.adaptive_update_experts()
                elif 'gpt' in args.model_name_or_path:
                    for i, layer in enumerate(model.transformer.h):
                        if i in args.moe_layers:
                            layer.mlp.adaptive_update_experts()

            if completed_steps >= args.max_train_steps:
                break
        
         
        model.eval()
        samples_seen = 0
        val_loss_sum, val_examples_seen = 0.0, 0
        val_predictions, val_labels = [], []
        for step, batch in enumerate(eval_dataloader):
            router_monitor.set_batch(batch, 'val')
            with torch.no_grad():
                outputs = model(**batch)
                n = batch['labels'].shape[0]
                val_loss_sum += outputs.loss.detach().float().item() * n
                val_examples_seen += n
            predictions = outputs.logits.argmax(dim=-1) if not is_regression else outputs.logits.squeeze()
            predictions, references = accelerator.gather((predictions, batch["labels"]))
            # If we are in a multiprocess environment, the last batch has duplicates
            if accelerator.num_processes > 1:
                if step == len(eval_dataloader) - 1:
                    predictions = predictions[: len(eval_dataloader.dataset) - samples_seen]
                    references = references[: len(eval_dataloader.dataset) - samples_seen]
                else:
                    samples_seen += references.shape[0]
            metric.add_batch(
                predictions=predictions,
                references=references,
            )

        eval_metric = metric.compute()
        # Holdout chính thức được ghi riêng; chọn epoch theo val_task_loss của fold.
        # Dừng ghi routing trước khi chấm. Thêm/bớt expert xảy ra ở 3/4 epoch và bộ đếm được reset ở giữa
        # epoch sau (begin_record_routing), nên holdout vốn không ảnh hưởng quyết định đó; gọi cho chắc chắn.
        if args.to_MoE and args.adaptive_experts:
            for i in args.moe_layers:
                model.bert.encoder.layer[i].mlp.end_record_routing()
        holdout_loss_sum, holdout_examples_seen = 0.0, 0
        for holdout_batch in holdout_dataloader:
            router_monitor.set_batch(holdout_batch, 'holdout', capture=True)
            with torch.no_grad():
                holdout_outputs = model(**holdout_batch)
            n = holdout_batch['labels'].shape[0]
            holdout_loss_sum += holdout_outputs.loss.detach().float().item() * n
            holdout_examples_seen += n
            holdout_predictions = (holdout_outputs.logits.argmax(dim=-1) if not is_regression
                                   else holdout_outputs.logits.squeeze())
            # Cùng hàm metric với fold validation; metric.compute() ở trên đã xóa trạng thái cũ.
            metric.add_batch(predictions=holdout_predictions, references=holdout_batch['labels'])
        holdout_metric = metric.compute()
        assert holdout_examples_seen == len(holdout_dataloader.dataset)
        holdout2_row = {}
        if holdout2_dataloader is not None:
            holdout2_loss_sum, holdout2_examples_seen = 0.0, 0
            for holdout2_batch in holdout2_dataloader:
                router_monitor.set_batch(holdout2_batch, 'holdout2')
                with torch.no_grad():
                    holdout2_outputs = model(**holdout2_batch)
                n = holdout2_batch['labels'].shape[0]
                holdout2_loss_sum += holdout2_outputs.loss.detach().float().item() * n
                holdout2_examples_seen += n
                metric.add_batch(predictions=holdout2_outputs.logits.argmax(dim=-1),
                                 references=holdout2_batch['labels'])
            holdout2_metric = metric.compute()
            assert holdout2_examples_seen == len(holdout2_dataloader.dataset)
            holdout2_row = {'holdout2_split': args.cv_holdout2_split,
                            'holdout2_examples': holdout2_examples_seen,
                            'holdout2_task_loss': holdout2_loss_sum / holdout2_examples_seen,
                            **{'holdout2_' + key: value for key, value in holdout2_metric.items()}}
        row = {
            'epoch': epoch + 1, 'optimizer_step': completed_steps,
            'train_examples_seen': train_examples_seen,
            'train_task_loss': train_task_sum / train_examples_seen,
            'train_weighted_aux_loss': train_aux_sum / train_examples_seen,
            'train_total_loss': total_loss.item() / train_examples_seen,
            'val_task_loss': val_loss_sum / val_examples_seen,
            'active_experts': _cv_active_experts(model, args.moe_layers) if args.to_MoE else {},
            'peak_vram_gib': torch.cuda.max_memory_allocated() / 1024**3,
            **eval_metric,
            # Điểm tổng hợp trên fold validation, dùng để theo dõi.
            'fold_val_selection_score': average_metric(eval_metric),
            'holdout_split': args.cv_holdout_split,
            'holdout_examples': holdout_examples_seen,
            'holdout_task_loss': holdout_loss_sum / holdout_examples_seen,
            **{'holdout_' + key: value for key, value in holdout_metric.items()},
            **holdout2_row,
        }
        if args.cv_w_diagnostics:
            row.update(_cv_weight_stats(model, w_before))
            row['router_grad_norm_mean'] = float(np.mean(grad_norms)) if grad_norms else None
        row['router'] = router_monitor.end_epoch(epoch + 1)
        row['epoch_seconds'] = time.perf_counter() - epoch_started
        with open(os.path.join(output_dir, 'history.jsonl'), 'a') as f:
            f.write(json.dumps(row, allow_nan=False) + '\n')
        print('EPOCH_RESULT ' + json.dumps({k: v for k, v in row.items() if k != 'router'}, allow_nan=False), flush=True)
        print('ROUTER_SUMMARY ' + json.dumps(_cv_router_brief(row['router'])), flush=True)
        all_eval_results[epoch] = eval_metric
        average_result = average_metric(eval_metric)
        logger.info(f"epoch {epoch}: {eval_metric}")
        logger.info(f"epoch {epoch}: {average_result}")

        if args.with_tracking:
            with open(output_dir + "/train.log", "a") as f:
                f.write(f"epoch {epoch}: {total_loss.item() / train_examples_seen}\n")
                f.write(f"epoch {epoch}: {eval_metric}\n")
                f.write("\n")
            accelerator.log(
                {
                    "accuracy" if args.task_name is not None else "glue": eval_metric,
                    "train_loss": total_loss.item() / train_examples_seen,
                    "epoch": epoch,
                    "step": completed_steps,
                },
                step=completed_steps,
            )


        if args.push_to_hub and epoch < args.num_train_epochs - 1:
            accelerator.wait_for_everyone()
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.save_pretrained(
                output_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save
            )
            if accelerator.is_main_process:
                tokenizer.save_pretrained(output_dir)
                repo.push_to_hub(
                    commit_message=f"Training in progress epoch {epoch}", blocking=False, auto_lfs_prune=True
                )

        if args.checkpointing_steps == "epoch":
            temp_output_dir = f"epoch_{epoch}"
            if output_dir is not None:
                temp_output_dir = os.path.join(output_dir, temp_output_dir)
            accelerator.save_state(temp_output_dir)
            unwrapped_model = accelerator.unwrap_model(model)


        current_val_loss = row['val_task_loss']
        if not math.isfinite(current_val_loss):
            raise FloatingPointError('Validation loss không hữu hạn.')
        if current_val_loss < best_val_loss - args.cv_min_delta:
            best_val_loss = current_val_loss
            plateau_epochs = 0
            best_eval_metric = eval_metric
            best_metric = average_result
            selection = {'selected_epoch': epoch + 1, 'selected_val_task_loss': current_val_loss,
                         'selected_metrics': dict(eval_metric),
                         'selection_protocol': 'validation_loss_min_delta',
                         'checkpoint_estimated_bytes': checkpoint_estimated_bytes, 'checkpoint': None}
            if args.save_model:
                selection['checkpoint'] = _cv_save_fp16(accelerator.unwrap_model(model), output_dir)
                if not Path(output_dir, 'tokenizer').is_dir():
                    tokenizer.save_pretrained(Path(output_dir, 'tokenizer'))
            Path(output_dir, 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
        else:
            plateau_epochs += 1
        if args.cv_patience > 0 and plateau_epochs >= args.cv_patience and epoch + 1 >= args.cv_min_epochs:
            print(f'EARLY_STOPPING epoch={epoch+1} best_val_loss={best_val_loss:.6f}', flush=True)
            break
            
    if args.with_tracking:
        accelerator.end_training()

    # if args.output_dir is not None:
    #     accelerator.wait_for_everyone()
    #     unwrapped_model = accelerator.unwrap_model(model)
    #     unwrapped_model.save_pretrained(
    #         args.output_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save
    #     )
        
    #     if accelerator.is_main_process:
    #         tokenizer.save_pretrained(args.output_dir)
    #         if args.push_to_hub:
    #             repo.push_to_hub(commit_message="End of training", auto_lfs_prune=True)

    if args.task_name == "mnli" and "validation_mismatched" in processed_datasets:
        # Final evaluation on mismatched validation set
        eval_dataset = processed_datasets["validation_mismatched"]
        eval_dataloader = DataLoader(
            eval_dataset, collate_fn=data_collator, batch_size=args.per_device_eval_batch_size
        )
        eval_dataloader = accelerator.prepare(eval_dataloader)

        model.eval()
        for step, batch in enumerate(eval_dataloader):
            outputs = model(**batch)
            predictions = outputs.logits.argmax(dim=-1)
            metric.add_batch(
                predictions=accelerator.gather(predictions),
                references=accelerator.gather(batch["labels"]),
            )

        eval_metric = metric.compute()
        logger.info(f"mnli-mm: {eval_metric}")

    if output_dir is not None:
        with open(os.path.join(output_dir, "all_results.json"), "w") as f:
            json.dump(all_eval_results, f)
        with open(os.path.join(output_dir, "args.json"), "w") as f:
            json.dump(args.__dict__, f)
        with open(os.path.join(output_dir, "done"), "w") as f:
            json.dump(best_eval_metric, f)

    if args.output_dir is not None:
        all_results = {f"lr{lr}_s{seed}_eval_{k}_best": v for k, v in best_eval_metric.items()}
        with open(os.path.join(args.output_dir, "all_results.json"), "a") as f:
            json.dump(all_results, f)
            f.write("\n")
    
    return best_eval_metric, best_metric


if __name__ == "__main__":
    args = parse_args()
    # Sending telemetry. Tracking the example usage helps us better allocate resources to maintain them. The
    # information sent is the one passed as arguments along with your Python/PyTorch versions.
    
    if args.task_name in ["mnli", "qqp", "qnli"]:
        args.num_train_epochs = min(args.num_train_epochs, 3)
    
    send_example_telemetry("run_glue_no_trainer", args)
    if args.save_model:
        args.output_dir = os.path.join('./results', args.model_name_or_path+"_save", args.task_name + (f'/{args.output_dir}' if args.output_dir else ''))
    else:
        args.output_dir = os.path.join('./results', args.model_name_or_path, args.task_name + (f'/{args.output_dir}' if args.output_dir else ''))
    
    if args.noise_tuning:
        args.output_dir = args.output_dir + f'/noise_tuning_{args.noise_tuning}'
    
    if args.to_MoE:
        if not args.key_gate:
            args.output_dir = args.output_dir + f'/learn_gate_random_{args.random_init_gate}'
        if args.expert_repeat>1:
            args.output_dir = args.output_dir + f"_repeat{args.expert_repeat}"
    if args.freeze or args.freeze_layer:
        args.output_dir = args.output_dir + f'/freeze_{str(args.freeze_layer)}_freeze_{str(args.freeze)}'
    if args.tune_moe_layers_only:
        args.output_dir = args.output_dir + f'/tune_{str(args.moe_layers)}'
    
    if args.to_MoE:
        args.output_dir = args.output_dir + f'/MoE_{args.moe_layers}_experts_{args.num_experts}_top_k_{args.top_k}_key_gate_{args.key_gate}_{args.gate_type}_aux_{args.aux_loss_weight}_noise_{args.gate_noise}_capacity_{args.capacity_factor}'

    
    results = {}
    all_results = {}
    best_results = 0
    best_lr = 0
    for lr in args.learning_rates:
        results[f'lr{lr}'] = 0
        temp_results = []
        for seed in args.seeds:
            best_eval_metric, best_metric = main(args, seed, lr)
            torch.cuda.empty_cache()
            temp_results.append(best_metric*100)
            all_results[f'lr{lr}_s{seed}'] = best_eval_metric
        results[f'lr{lr}'] = np.mean(temp_results)
        results[f'lr{lr}_std'] = np.std(temp_results)
        if results[f'lr{lr}'] > best_results:
            best_results = results[f'lr{lr}']
            best_results_std = results[f'lr{lr}_std']
            best_lr = lr
    
    if args.output_dir is not None:
        with open(os.path.join(args.output_dir, "all_results.json"), "w") as f:
            json.dump(results, f)
            json.dump(all_results, f)
        with open(os.path.join(args.output_dir, f"best_lr_{best_lr}_{best_results}_{best_results_std}.txt"), "w") as f:
            f.write(f'best_lr: {best_lr}')
            f.write(f'best_results: {best_results}')