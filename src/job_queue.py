"""Hàng đợi các lượt train cho notebook: chạy tiếp sau khi runtime bị ngắt. Chỉ dùng thư viện chuẩn.

  * Mỗi lượt (biến thể, tầng, task, fold, gate seed) là một process; xong lượt nào thì result.json của lượt đó nằm trên
    ổ bền vững. Chạy lại thì bỏ qua lượt có result.json hợp lệ mà không cần khởi động Python của lượt đó.
  * result.json hỏng (runtime ngắt lúc đang ghi) được đổi tên sang .corrupt_* rồi lượt đó chạy lại.
  * Lượt đang dở khi runtime ngắt phải chạy lại từ epoch 1 (không lưu optimizer giữa chừng).
  * Có hạn giờ: không bắt đầu lượt ước tính sẽ vượt hạn, để khỏi mất CU cho một lượt không kịp xong.
  * Một lượt lỗi không chặn các lượt sau; bấm dừng (KeyboardInterrupt) thì process con cũng bị dừng.
"""
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

EPOCHS = {'screen': 1, 'full': 3}
# Phút mỗi lượt, đo trên L4 (run 4eb4291c0b30). MNLI full chưa đo: 3 × 14 phút/epoch + nạp model.
MINUTES = {('screen', 'mrpc'): 2.1, ('screen', 'cola'): 2.0, ('screen', 'rte'): 1.5, ('screen', 'mnli'): 14.7,
           ('full', 'mrpc'): 5.2, ('full', 'cola'): 5.4, ('full', 'rte'): 3.9, ('full', 'mnli'): 43.0}
SHOW = re.compile(r'(EPOCH_RESULT |RESTART_|SKIP_|ROUTER_FROZEN|ROUTER_LR|FOLD_FINISHED|EARLY_STOPPING|Traceback)')


def read_json(path, quarantine=True):
    """dict, hoặc None nếu không có / hỏng. File hỏng được đổi tên để lượt đó chạy lại, không bị xóa."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError('không phải object')
        return data
    except FileNotFoundError:
        return None
    except ValueError as error:        # gồm JSONDecodeError và UnicodeDecodeError
        print(f'FILE_HỎNG {path}: {error}', flush=True)
        if quarantine:
            path.replace(path.with_name(f'{path.name}.corrupt_{int(time.time())}'))
        return None


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        f.write(json.dumps(data, indent=2, ensure_ascii=False))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


# ----------------------------------------------------------------------------- run_config
def check_run_config(old, new):
    """So run_config.json đã lưu với cấu hình của runtime này -> (lỗi, cảnh báo).

    Khác bản vá lỗi của Python (3.10.x) hoặc nguồn tải dữ liệu chỉ là cảnh báo; mọi thứ khác phải trùng.
    """
    errors, warnings = [], []
    for key in ('experiment', 'execution', 'trainer_sha256', 'worker_sha256', 'paths'):
        if old.get(key) != new.get(key):
            errors.append(f'{key}: đã lưu {old.get(key)!r} | hiện tại {new.get(key)!r}')
    for task in sorted(set(old['data']) | set(new['data'])):
        a, b = (dict(c['data'].get(task) or {}) for c in (old, new))
        if a.pop('origin', None) != b.pop('origin', None):
            warnings.append(f'data.{task}.origin khác (chỉ là nguồn tải)')
        if a != b:
            errors.append(f'data.{task} khác')
    for key in sorted(set(old['environment']) | set(new['environment'])):
        a, b = old['environment'].get(key), new['environment'].get(key)
        if a != b:
            (warnings if key == 'python' else errors).append(f'environment.{key}: đã lưu {a!r} | hiện tại {b!r}')
    return errors, warnings


# ----------------------------------------------------------------------------- lượt train
def job(task, fold, stage, gate=0, variant=None, seed=0):
    """fold đánh số từ 0. variant: dict đã chuẩn hóa (restart.parse_variant) hoặc None = cấu hình gốc."""
    assert stage in EPOCHS
    return {'task': task, 'fold': int(fold), 'stage': stage, 'gate': int(gate), 'variant': variant, 'seed': int(seed)}


def label(j):
    name = j['variant']['name'] if j['variant'] else 'gốc'
    return f"{j['task']} fold {j['fold'] + 1} {j['stage']} gate {j['gate']} [{name}]"


def result_path(run_dir, j):
    """Cùng bố cục với restart.stage_dir."""
    root = Path('restarts') if j['variant'] is None else Path('variants') / j['variant']['name']
    return (Path(run_dir) / root / j['stage'] / f"seed_{j['seed']}" / f"gate_{j['gate']:02d}" / j['task']
            / f"fold_{j['fold'] + 1:02d}" / 'result.json')


class Queue:
    def __init__(self, python, group, config_file, cwd, env, session_start=None, session_hours=None):
        self.python, self.group = str(python), Path(group)
        self.config_file = Path(config_file)
        self.run_dir = self.config_file.parent
        self.cwd, self.env = str(cwd), dict(env)
        self.env.setdefault('TQDM_MININTERVAL', '30')      # bớt log thanh tiến độ ghi lên Drive
        self.config_hash = hashlib.sha256(self.config_file.read_bytes()).hexdigest()
        self.session_start = time.monotonic() if session_start is None else session_start
        self.session_hours = session_hours
        self.failed = []

    # ---- chạy một script
    def run(self, script, *args, log_name, show_all=False):
        log = self.run_dir / 'restarts' / 'logs' / log_name
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [self.python, '-u', str(self.group / 'scripts' / script), *map(str, args)]
        process = None
        try:
            with log.open('a', encoding='utf-8') as f:     # nối thêm: giữ log của lần chạy bị ngắt
                f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
                f.flush()
                process = subprocess.Popen(cmd, cwd=self.cwd, env=self.env, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
                for line in process.stdout:
                    f.write(line)
                    f.flush()
                    # Thanh tqdm có thể dính trước EPOCH_RESULT trên cùng một dòng: in từ chỗ khớp.
                    m = SHOW.search(line)
                    if show_all:
                        print(line, end='', flush=True)
                    elif m:
                        print(line[m.start():], end='', flush=True)
                code = process.wait()
        except BaseException:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        if code:
            tail = log.read_text(encoding='utf-8', errors='replace')[-3000:]
            raise RuntimeError(f'{script} lỗi (exit {code}). Log: {log}\n{tail}')

    # ---- trạng thái
    def done(self, j):
        path = result_path(self.run_dir, j)
        r = read_json(path)
        if r is None:
            return False
        checks = {'status': r.get('status') == 'completed', 'config_hash': r.get('config_hash') == self.config_hash,
                  'gate_seed': r.get('gate_seed') == j['gate'], 'epochs': r.get('epochs') == EPOCHS[j['stage']],
                  'variant': r.get('variant') == j['variant']}
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise RuntimeError(f'{path} khác cấu hình hiện tại ở {bad}; không ghi đè. Kiểm tra trước khi chạy tiếp.')
        return True

    def pending(self, jobs):
        return [j for j in jobs if not self.done(j)]

    def minutes(self, stage, task):
        """Trung vị thời gian đo được của các lượt cùng (tầng, task); chưa có thì dùng MINUTES."""
        tail = f'{stage}/seed_*/gate_*/{task}/fold_*/result.json'
        paths = [*(self.run_dir / 'restarts').glob(tail), *(self.run_dir / 'variants').glob('*/' + tail)]
        records = [read_json(p, quarantine=False) for p in paths]
        walls = [r['wall_seconds'] / 60 for r in records if r and r.get('wall_seconds')]
        return statistics.median(walls) + 0.5 if walls else MINUTES[(stage, task)]

    def hours_left(self):
        if self.session_hours is None:
            return None
        return self.session_hours - (time.monotonic() - self.session_start) / 3600

    def report(self, groups, cu_per_hour=None):
        """groups: {tên: [job]} -> danh sách dòng đã xong / còn thiếu / giờ ước tính."""
        rows, cache = [], {}
        for name, jobs in groups.items():
            todo, hours = self.pending(jobs), 0.0
            for j in todo:
                key = (j['stage'], j['task'])
                if key not in cache:
                    cache[key] = self.minutes(*key)
                hours += cache[key] / 60
            rows.append({'nhóm': name, 'đã xong': len(jobs) - len(todo), 'còn thiếu': len(todo),
                         'giờ ước tính': round(hours, 1),
                         **({'CU ước tính': round(hours * cu_per_hour, 1)} if cu_per_hour else {})})
        return rows

    # ---- chạy hàng đợi
    def run_jobs(self, jobs, name=''):
        """Chạy các lượt còn thiếu. Trả về True nếu cả nhóm đã xong."""
        todo = self.pending(jobs)
        print(f'{name}: {len(jobs) - len(todo)}/{len(jobs)} lượt đã có, còn {len(todo)}.', flush=True)
        estimate, failed = {}, []
        for i, j in enumerate(todo, 1):
            key = (j['stage'], j['task'])
            if key not in estimate:
                estimate[key] = self.minutes(*key)
            left = self.hours_left()
            if left is not None and estimate[key] / 60 > left:
                print(f'HẾT_HẠN_GIỜ: còn {max(left, 0) * 60:.0f} phút, lượt kế ({label(j)}) cần ~{estimate[key]:.0f} phút. '
                      f'Còn {len(todo) - i + 1} lượt; chạy lại notebook để tiếp tục.', flush=True)
                break
            print(f'[{i}/{len(todo)}] {label(j)} (~{estimate[key]:.0f} phút)', flush=True)
            args = ['--config', self.config_file, '--task', j['task'], '--fold', j['fold'], '--seed', j['seed'],
                    '--stage', j['stage'], '--gate_seeds', j['gate']]
            if j['variant']:
                args += ['--variant_json', json.dumps(j['variant'], ensure_ascii=False)]
            tag = j['variant']['name'] if j['variant'] else f"gate{j['gate']:02d}"
            try:
                self.run('restart_worker.py', *args,
                         log_name=f"{tag}_{j['stage']}_{j['task']}_fold{j['fold'] + 1}.log")
                if not self.done(j):
                    raise RuntimeError('Process thoát nhưng không có result.json hợp lệ.')
            except Exception as error:  # noqa: BLE001 - ghi lại rồi chạy lượt kế tiếp
                failed.append(label(j))
                self.failed.append(label(j))
                print(f'LƯỢT_LỖI {label(j)}: {error}', flush=True)
                if len(failed) >= 3 and len(failed) == i:
                    raise RuntimeError('3 lượt đầu đều lỗi; dừng để kiểm tra, không chạy tiếp cho tốn CU.') from error
        remaining = self.pending(jobs)
        print(f'{name}: ' + ('ĐỦ.' if not remaining else f'còn thiếu {len(remaining)} lượt.')
              + (f' Lỗi: {failed}' if failed else ''), flush=True)
        return not remaining


def top_variants(compare, task, names, k):
    """k biến thể có val loss trung bình thấp nhất trong compare_screen.json; None nếu tầng sàng lọc chưa đủ."""
    rows = compare.get(task) or {}
    if any(n not in rows for n in names):
        return None
    return [n for _, n in sorted((rows[n]['val_loss']['mean'], n) for n in names)[:k]]


def variant(name, spec):
    """Dạng chuẩn giống restart.parse_variant (không cần torch trong kernel notebook); worker vẫn tự kiểm tra lại."""
    unknown = set(spec) - {'exp', 'trainer_args', 'env', 'dense', 'note'}
    assert not unknown, unknown
    return {'name': name, 'exp': dict(spec.get('exp') or {}), 'trainer_args': [str(a) for a in spec.get('trainer_args') or []],
            'env': {k: str(v) for k, v in (spec.get('env') or {}).items()}, 'dense': bool(spec.get('dense', False)),
            'note': spec.get('note', '')}
