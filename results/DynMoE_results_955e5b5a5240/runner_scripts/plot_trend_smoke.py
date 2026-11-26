
"""Vẽ loss và điểm theo epoch của lần chạy smoke xu hướng loss."""
import json, os, sys, warnings
from pathlib import Path

# Phải ghi đè trước import: matplotlib đọc MPLBACKEND ngay khi nạp module.
os.environ['MPLBACKEND'] = 'Agg'
warnings.filterwarnings('ignore', category=DeprecationWarning, module=r'(matplotlib|pyparsing)')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

history = [json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines() if s.strip()]
out, title = Path(sys.argv[2]), sys.argv[3]
epochs = [row['epoch'] for row in history]
val = [row['val_task_loss'] for row in history]
val_min_epoch = epochs[val.index(min(val))]
fig, (ax_loss, ax_score) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

ax_loss.plot(epochs, [row['train_task_loss'] for row in history], marker='o', label='Train task loss')
ax_loss.plot(epochs, val, marker='o', label='Validation task loss')
ax_loss.plot(epochs, [row['holdout_task_loss'] for row in history], marker='o', linestyle='--',
             label='Holdout task loss')
ax_loss.axvline(val_min_epoch, color='gray', linestyle=':', label=f'Val loss thấp nhất (epoch {val_min_epoch})')
if val_min_epoch < epochs[-1]:
    # Vùng sau đáy val loss: nếu ở đây train giảm còn val tăng thì là dấu hiệu overfit.
    ax_loss.axvspan(val_min_epoch, epochs[-1], color='red', alpha=0.07, label='Sau đáy val loss')
ax_loss.set_title('Loss theo epoch'); ax_loss.set_xlabel('Epoch'); ax_loss.set_ylabel('Loss')

short = {'accuracy': 'Acc', 'f1': 'F1', 'matthews_correlation': 'MCC'}
for index, (key, name) in enumerate((k, n) for k, n in short.items() if k in history[0]):
    color = f'C{index}'
    ax_score.plot(epochs, [row[key] * 100 for row in history], marker='o', color=color,
                  label=f'Validation {name}')
    ax_score.plot(epochs, [row['holdout_' + key] * 100 for row in history], marker='s', linestyle='--',
                  color=color, label=f'Holdout {name}')
ax_score.set_title('Điểm x100 theo epoch (tập con, nhiễu)'); ax_score.set_xlabel('Epoch'); ax_score.set_ylabel('Điểm x100')

for ax in (ax_loss, ax_score):
    ax.set_xticks(epochs); ax.grid(alpha=.25); ax.legend(fontsize=8)
fig.suptitle(title)
fig.savefig(out, dpi=140)
plt.close(fig)
print(out)
