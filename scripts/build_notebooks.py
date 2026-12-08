"""Dựng hai notebook Colab: bản vá của 2026-11-29 và bản 2026-12-02 chỉ chạy phần còn thiếu.

RUN_ID 4eb4291c0b30 được băm từ code ở commit ID_COMMIT, nên notebook vẫn checkout đúng commit đó rồi áp PATCH (các file
không tham gia RUN_ID). Phần PATCH được sinh từ chênh lệch giữa ID_COMMIT và thư mục làm việc: sửa script thì chạy lại:

    python scripts/build_notebooks.py
"""
import difflib
import json
import subprocess
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ID_COMMIT = 'b415962290a66517a998f8531f949fc2357e670f'
PINNED_RUN_ID = '4eb4291c0b30'
NEW_RUN_ID = PINNED_RUN_ID + '_r2'     # run mới: file của run cũ không còn, không trộn hai bộ kết quả
PATCHED_FILES = ['scripts/analyze_runs.py', 'scripts/compare_variants.py', 'scripts/select_restarts.py', 'src/job_queue.py']
OLD = REPO / 'notebooks' / '2026-11-29_group-gate_runner.ipynb'
NEW = REPO / 'notebooks' / '2026-12-02_chay-phan-con-thieu.ipynb'
REPO_URL = 'https://github.com/Trunglizabeth/gate-analysis.git'


def base_source(rel):
    r = subprocess.run(['git', '-C', str(REPO), 'show', f'{ID_COMMIT}:{rel}'], capture_output=True)
    return r.stdout.decode('utf-8').replace('\r\n', '\n') if r.returncode == 0 else None


def build_patch():
    out = []
    for rel in PATCHED_FILES:
        old = base_source(rel)
        new = (REPO / rel).read_bytes().decode('utf-8').replace('\r\n', '\n')
        out.append(f'diff --git a/{rel} b/{rel}\n')
        if old is None:
            out.append('new file mode 100644\n')
        out += difflib.unified_diff([] if old is None else old.splitlines(True), new.splitlines(True),
                                    '/dev/null' if old is None else f'a/{rel}', f'b/{rel}')
    patch = ''.join(out)
    assert "'''" not in patch and '\\ No newline' not in patch
    return patch


# ----------------------------------------------------------------------------- các cell dùng chung
SETTINGS_OLD = f'''# Cấu hình phiên chạy. Sửa ở đây rồi chạy cell này đầu tiên.
import os, time
SESSION_START = time.monotonic()
os.environ['DYNMOE_GROUP_REPO_URL'] = '{REPO_URL}'
os.environ['DYNMOE_GROUP_COMMIT'] = '{ID_COMMIT}'   # không đổi: RUN_ID băm từ code ở commit này
os.environ['DYNMOE_CONFIG'] = 'glue4_mnli25k_gaussian_x1'
os.environ['DYNMOE_ROOT'] = '/content/drive/MyDrive/dynmoe_project'
PINNED_RUN_ID = '{PINNED_RUN_ID}'   # nối tiếp đúng thư mục kết quả cũ; '' = thí nghiệm mới
REQUIRE_EXISTING_RUN = %s   # True: dừng nếu không thấy kết quả cũ, không lặng lẽ chạy lại từ đầu

CU_LEFT = None          # số CU còn lại, ví dụ 25.0; None = không đặt hạn giờ
CU_PER_HOUR = 2.33      # L4; xem mục Resources của Colab
# Chừa 10 phút cho tổng hợp và đồng bộ Drive. Lượt ước tính không kịp xong sẽ không được bắt đầu.
SESSION_HOURS = None if CU_LEFT is None else CU_LEFT / CU_PER_HOUR - 10 / 60
'''

STORAGE = r"""
# ----- Nơi lưu: Drive trên Colab thường; bucket Cloud Storage trên cloud runtime (không mount được Drive) -----
import glob, subprocess, threading
from pathlib import Path
BUCKET = ''     # nên điền, ví dụ 'gs://ten-bucket/dynmoe_project'. '' = chỉ lưu trên ổ VM (xóa VM là mất)
CLOUD_RUNTIME = os.environ.get('VERTEX_PRODUCT') == 'COLAB_ENTERPRISE'
_root = Path(os.environ['DYNMOE_ROOT'])             # giữ đường dẫn cũ vì nó nằm trong run_config.json

def gcs_sync(check=True):
    if not (CLOUD_RUNTIME and BUCKET):
        return
    r = subprocess.run(['gcloud', 'storage', 'rsync', '-r', r'--exclude=.*\.tmp$', str(_root), BUCKET],
                       capture_output=True, text=True)
    if r.returncode:
        print('SYNC_LỖI:', r.stderr[-800:], flush=True)
        if check:
            raise RuntimeError('Không đồng bộ được lên bucket: kiểm tra tên bucket và quyền ghi.')

def restore_renamed(mnt='/content/drive', pattern='/content/drive_o_tam_*'):
    # Trả lại dữ liệu mà bản notebook trước đã đổi tên; không ghi đè file đang có.
    mnt = Path(mnt)
    for d in sorted(glob.glob(str(pattern))):
        if not mnt.exists():
            Path(d).rename(mnt)
        else:
            subprocess.run(['cp', '-an', d + '/.', str(mnt)], check=False)

if CLOUD_RUNTIME:
    restore_renamed()
    _root.mkdir(parents=True, exist_ok=True)
    if BUCKET:
        _ls = subprocess.run(['gcloud', 'storage', 'ls', BUCKET + '/'], capture_output=True, text=True)
        if _ls.returncode == 0 and _ls.stdout.strip():
            # Runtime mới: lấy kết quả từ bucket, chỉ lấy file chưa có.
            subprocess.run(['gcloud', 'storage', 'rsync', '-r', '--no-clobber', BUCKET, str(_root)], check=True)
        gcs_sync()                                  # báo lỗi ngay nếu không ghi được
        def _sync_loop():
            while True:
                time.sleep(300)
                gcs_sync(check=False)
        if not any(t.name == 'gcs_sync' for t in threading.enumerate()):
            threading.Thread(target=_sync_loop, name='gcs_sync', daemon=True).start()
    else:
        print('!!! CẢNH BÁO: BUCKET rỗng, kết quả chỉ nằm trên ổ VM; xóa VM là mất. Tải /content/ket_qua_dynmoe.tgz (Cell H) về máy.')
    _run = _root / 'runs' / f'bs32_k5_{PINNED_RUN_ID}'
    print('run_config.json:', (_run / 'run_config.json').exists(), '| số result.json:', len(list(_run.rglob('result.json'))))
"""

MOUNT_OLD = """if IN_COLAB and USE_DRIVE_ON_COLAB and 'DYNMOE_ROOT' not in os.environ:
    from google.colab import drive
    drive.mount('/content/drive')
    os.environ['DYNMOE_ROOT'] = '/content/drive/MyDrive/dynmoe_project'
"""
MOUNT_NEW = """if IN_COLAB and USE_DRIVE_ON_COLAB:
    # Luôn mount, kể cả khi DYNMOE_ROOT đã đặt sẵn. Bản cũ bỏ qua bước này khi có DYNMOE_ROOT, lúc đó /content/drive/...
    # chỉ là thư mục trên ổ tạm và mất cùng runtime.
    from google.colab import drive
    _mnt, _rescue = Path('/content/drive'), None
    if os.environ.get('VERTEX_PRODUCT') == 'COLAB_ENTERPRISE':
        raise RuntimeError('Đây là Colab Enterprise (Google Cloud), không mount được Google Drive. '
                           'Mở notebook ở https://colab.research.google.com. Chưa có dữ liệu nào bị di chuyển.')
    if not os.path.ismount(_mnt):
        if _mnt.exists() and any(_mnt.iterdir()):
            _rescue = Path(f'/content/drive_o_tam_{int(time.time())}')
            _mnt.rename(_rescue)
            print('CẢNH BÁO: có dữ liệu ghi nhầm lên ổ tạm, chuyển sang', _rescue)
        try:
            drive.mount(str(_mnt))
        except BaseException:
            # Mount lỗi: trả dữ liệu về chỗ cũ.
            if _rescue is not None and not _mnt.exists():
                _rescue.rename(_mnt)
            raise
    assert os.path.ismount(_mnt), 'Chưa mount được Google Drive; không chạy tiếp để khỏi mất kết quả.'
    if _rescue is not None:
        # Cứu dữ liệu ghi nhầm: chỉ chép file chưa có trên Drive, không ghi đè.
        for _src in sorted(_rescue.rglob('*')):
            _dst = _mnt / _src.relative_to(_rescue)
            if _src.is_file() and not _dst.exists():
                _dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(_src, _dst)
        print('Đã chép dữ liệu từ ổ tạm lên Drive.')
    os.environ.setdefault('DYNMOE_ROOT', '/content/drive/MyDrive/dynmoe_project')
    assert Path(os.environ['DYNMOE_ROOT']).resolve().is_relative_to(_mnt / 'MyDrive'), 'DYNMOE_ROOT phải nằm trong MyDrive.'
"""

PATCH_MD = """## Cell 01b — Áp bản vá (không đổi RUN_ID)

Vá `select_restarts.py`, `compare_variants.py`, `analyze_runs.py` và thêm `src/job_queue.py` (hàng đợi chạy tiếp sau khi ngắt).
Các file này không tham gia `RUN_ID`. `router_logging.py` chỉ được vá ở bản chép trong `EMoE/Language` (Cell 10), sau khi đã
tính hash, nên `RUN_ID` vẫn là `%s`. Nội dung sinh bằng `scripts/build_notebooks.py` trong repo; không sửa tay.""" % PINNED_RUN_ID

PATCH_CODE = """PATCH = r'''%s'''

def apply_patch():
    # Chuẩn hóa xuống dòng để git apply khớp trên mọi máy.
    for rel in re.findall(r'^diff --git a/(\\S+) ', PATCH, flags=re.M):
        p = GROUP / rel
        if p.exists():
            p.write_bytes(p.read_bytes().replace(b'\\r\\n', b'\\n'))
    def git_apply(*args):
        return subprocess.run(['git', '-C', str(GROUP), 'apply', *args, '-'], input=PATCH.encode('utf-8'), capture_output=True)
    if git_apply('--check', '--reverse').returncode == 0:
        return 'đã áp từ trước'
    r = git_apply('--whitespace=nowarn')
    if r.returncode:
        raise RuntimeError('Không áp được bản vá; dùng thư mục repo sạch ở commit ' + os.environ['DYNMOE_GROUP_COMMIT']
                           + '\\n' + r.stderr.decode('utf-8', 'replace'))
    return 'vừa áp'

print('PATCH_OK', apply_patch())
PATCH_SHA = hashlib.sha256(PATCH.encode('utf-8')).hexdigest()
if str(GROUP / 'src') not in sys.path:
    sys.path.insert(0, str(GROUP / 'src'))
import importlib, job_queue
jq = importlib.reload(job_queue)
"""

PIP_OLD = "run_logged([PY, '-m', 'pip', 'install', *packages], 'language_install.log', live=True)"
PIP_NEW = """# Runtime mới cài lại đúng phiên bản của lần chạy đầu (nếu đã có danh sách trên Drive).
_resolved = ROOT / 'runs' / f'bs32_k5_{PINNED_RUN_ID}' / 'requirements-resolved.txt'
_constraints = []
if PINNED_RUN_ID and _resolved.exists():
    _lines = [l for l in _resolved.read_text().splitlines()
              if '==' in l and '@' not in l and not l.startswith(('-', '#', 'torch==', 'tutel'))]
    _file = LOCAL / 'constraints.txt'
    _file.write_text('\\n'.join(_lines) + '\\n')
    _constraints = ['-c', str(_file)]
try:
    run_logged([PY, '-m', 'pip', 'install', *packages, *_constraints], 'language_install.log', live=True)
except RuntimeError:
    if not _constraints:
        raise
    print('CẢNH BÁO: không cài được theo danh sách phiên bản cũ; cài không ràng buộc.')
    run_logged([PY, '-m', 'pip', 'install', *packages], 'language_install.log', live=True)"""

VENV_OLD = "    subprocess.run([sys.executable, '-m', 'uv', 'venv', '--python', '3.10', '--seed', str(ENV)], check=True)"
VENV_NEW = """    # 3.10.22 là bản của run 4eb4291c0b30; không có thì lấy 3.10 bất kỳ (chỉ cảnh báo ở Cell 11).
    for _version in ('3.10.22', '3.10'):
        if subprocess.run([sys.executable, '-m', 'uv', 'venv', '--python', _version, '--seed', str(ENV)]).returncode == 0:
            break
    assert PY.exists(), 'uv không tạo được venv Python 3.10.'"""

SOURCES = """# Gate, loss phụ và log router: đọc từ đúng commit sinh RUN_ID, kể cả khi repo đã có commit/bản vá mới hơn.
def id_source(rel):
    return subprocess.check_output(['git', '-C', str(GROUP), 'show', f"{os.environ['DYNMOE_GROUP_COMMIT']}:{rel}"],
                                   text=True, encoding='utf-8')
GROUP_SOURCES = {name: id_source(f'src/{name}') for name in ('gate.py', 'losses.py', 'router_logging.py')}
for _name, _body in GROUP_SOURCES.items():
    compile(_body, _name, 'exec')
print('GROUP_SOURCES_OK', GROUP_HEAD[:12], {k: len(v) for k, v in GROUP_SOURCES.items()})
"""

ROUTER_OLD = "(LANG / 'router_logging.py').write_text(GROUP_SOURCES['router_logging.py'], encoding='utf-8')"
ROUTER_NEW = """# Vá lỗi lệch thiết bị cuda/cpu khi đo độ tách expert. Chỉ vá bản chép: hash dưới đây vẫn tính trên bản gốc.
_old = "    tensors = {n: getattr(experts, n).detach() for n in EXPERT_TENSORS}\\n"
_fix = "    init = {n: t.to(tensors[n].device) for n, t in init.items()}\\n"
_router = GROUP_SOURCES['router_logging.py']
if _fix not in _router:
    assert _router.count(_old) == 1, 'router_logging.py khác bản đã kiểm tra.'
    _router = _router.replace(_old, _old + _fix)
(LANG / 'router_logging.py').write_text(_router, encoding='utf-8')"""

CONFIG_OLD_START = "RUNS = ROOT / 'runs' / f'bs32_k5_{RUN_ID}'\n"
CONFIG_OLD_END = "TRAIN_ENV = JOB_ENV.copy()\n"
CONFIG_NEW = """COMPUTED_RUN_ID = RUN_ID
RUN_ID = PINNED_RUN_ID or COMPUTED_RUN_ID
RUNS = ROOT / 'runs' / f'bs32_k5_{RUN_ID}'
RUN_CONFIG = {
    **identity,
    'paths': {**SETTINGS['paths'], 'model_snapshot': ASSETS['model_snapshot'],
              'trainer': str(TRAINER), 'worker': str(WORKER)},
}
CONFIG_FILE = RUNS / 'run_config.json'
_saved = jq.read_json(CONFIG_FILE, quarantine=False)
assert _saved is not None or not CONFIG_FILE.exists(), f'{CONFIG_FILE} hỏng; khôi phục từ lịch sử phiên bản của Drive.'
if _saved is not None:
    # Chạy tiếp: dùng nguyên run_config.json đã lưu (hash của nó nằm trong mọi result.json), chỉ kiểm tra tương thích.
    _errors, _warnings = jq.check_run_config(_saved, RUN_CONFIG)
    for _w in _warnings:
        print('CẢNH BÁO (vẫn chạy tiếp):', _w)
    if _errors:
        raise RuntimeError(f'Runtime này không tương thích với run {RUN_ID}; không trộn kết quả.\\n- ' + '\\n- '.join(_errors)
                           + '\\nNếu lệch environment.gpu: đổi runtime sang đúng GPU cũ (L4).')
    RUN_CONFIG = _saved
    print('CHẠY TIẾP run', RUN_ID)
else:
    if REQUIRE_EXISTING_RUN:
        raise RuntimeError(f'Không thấy {CONFIG_FILE}. Kết quả cũ không có trên Drive này (kiểm tra đúng tài khoản Google, '
                           'hoặc run cũ đã ghi lên ổ tạm vì chưa mount Drive). Muốn chạy mới từ đầu: REQUIRE_EXISTING_RUN = False.')
    # Tên thư mục cố định: phiên sau luôn tìm thấy, dù hash môi trường đổi; tính tương thích kiểm tra ở nhánh trên.
    if 'L4' not in gpu:
        print('CẢNH BÁO: GPU không phải L4, kết quả không cùng máy với báo cáo:', gpu)
    jq.write_json(CONFIG_FILE, RUN_CONFIG)
    print('RUN MỚI', RUN_ID, '| hash môi trường:', COMPUTED_RUN_ID)
for name in ['machine.json', 'environment.json', 'requirements-resolved.txt']:
    if not (RUNS / name).exists():              # giữ bản của lần chạy đầu
        shutil.copy2(SETUP / name, RUNS / name)
# Nhật ký phiên: commit, bản vá, môi trường của từng runtime đã góp kết quả.
with (RUNS / 'sessions.jsonl').open('a', encoding='utf-8') as _f:
    _f.write(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'commit': GROUP_HEAD, 'patch_sha256': PATCH_SHA,
                         'environment': ENV_INFO, 'computed_run_id': COMPUTED_RUN_ID, 'gpu': gpu}, ensure_ascii=False) + '\\n')
"""

QUEUE_CODE = """RUN_DIR = CONFIG_FILE.parent
OUT0 = RUN_DIR / 'restarts' / 'screen0'
# TRAIN_ENV, log nối thêm, tự dừng process con khi bấm dừng; xem src/job_queue.py.
Q = jq.Queue(PY, GROUP, CONFIG_FILE, LANG, TRAIN_ENV, SESSION_START, SESSION_HOURS)

def group_run(script, *args, log_name, show_all=True):
    Q.run(script, *args, log_name=log_name, show_all=show_all)
print('GROUP_RUN_READY', RUN_DIR)
"""

LOAD_OLD = """    path = run_dir(task, fold, seed, mode) / 'result.json'
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding='utf-8'))
"""
LOAD_NEW = """    path = run_dir(task, fold, seed, mode) / 'result.json'
    result = jq.read_json(path)        # file hỏng do ngắt giữa chừng được đổi tên, fold đó chạy lại
    if result is None:
        return None
"""
LINE_OLD = """                if line.startswith(('FOLD ', 'EPOCH_RESULT ', 'ROUTER_SUMMARY ', 'FOLD_FINISHED ', 'EARLY_STOPPING', 'ROUTER_INIT_OK ')):
                    print(line, end='', flush=True)
"""
LINE_NEW = """                _m = re.search(r'(FOLD \\d|EPOCH_RESULT |ROUTER_SUMMARY |FOLD_FINISHED |EARLY_STOPPING|ROUTER_INIT_OK )', line)
                if _m:                     # thanh tqdm có thể dính trước EPOCH_RESULT trên cùng một dòng
                    print(line[_m.start():], end='', flush=True)
"""

VARIANTS_CODE = """_variant_specs = {
    'freeze_router':  {'trainer_args': ['--cv_freeze_router'], 'note': 'Việc 3: router cố định tại khởi tạo'},
    'dense':          {'dense': True, 'note': 'Việc 3: BERT-large dense'},
    'alpha_0':        {'exp': {'aux_loss_weight': 0.0}, 'note': 'Việc 4–5: không có loss phụ'},
    'alpha_2e-4':     {'exp': {'aux_loss_weight': 2e-4}, 'note': 'Việc 4: α nhỏ'},
    'alpha_1e-1':     {'exp': {'aux_loss_weight': 0.1}, 'note': 'Việc 4: α lớn'},
    'router_lr_1e-4': {'trainer_args': ['--cv_router_lr', '1e-4'], 'note': 'Việc 4: lr router 1e-4'},
    'router_lr_1e-3': {'trainer_args': ['--cv_router_lr', '1e-3'], 'note': 'Việc 4: lr router 1e-3'},
    'aux_div_only':   {'env': {'DYNMOE_AUX_COMPONENTS': 'div'}, 'note': 'Việc 5: chỉ L_div'},
    'aux_simp_only':  {'env': {'DYNMOE_AUX_COMPONENTS': 'simp'}, 'note': 'Việc 5: chỉ L_simp'},
}
# α* = α·ρ, ρ trung vị của gate 0 ở tầng 1 trên cả 4 task. Ghi một lần lên Drive: α* không được đổi giữa các phiên.
SPEC_FILE = RUN_DIR / 'variants' / 'variants_spec.json'
_spec = jq.read_json(SPEC_FILE)
if _spec is None:
    _rho = {}
    for _t in EXP['tasks']:
        _r = jq.read_json(jq.result_path(RUN_DIR, jq.job(_t, 0, 'screen', seed=RESTART_MODEL_SEED)))
        _rho[_t] = ((_r or {}).get('router') or {}).get('rho_median')
    assert all(_rho.values()), f'Thiếu ρ của gate 0 ở tầng 1: {_rho}. Cần đủ lượt gate 0 tầng 1 trước.'
    _med = sorted(_rho.values())[len(_rho) // 2]
    _alpha = float(f"{float(EXP['aux_loss_weight']) * _med:.2e}")
    _spec = {'rho': _rho, 'variants': {**_variant_specs, 'alpha_rho': {
        'exp': {'aux_loss_weight': _alpha}, 'note': f'Việc 4: α* = α·ρ, ρ trung vị {_med:.3g}'}}}
    jq.write_json(SPEC_FILE, _spec)
VARIANTS = {n: jq.variant(n, s) for n, s in _spec['variants'].items()}
print('alpha_rho =', VARIANTS['alpha_rho']['exp']['aux_loss_weight'])

VARIANT_TASKS = list(EXP['tasks'])
VARIANT_FOLDS = {t: list(range(EXP['n_splits'])) for t in VARIANT_TASKS}
VARIANT_FOLDS['mnli'] = [0]          # MNLI ~43 phút/lượt; mặc định chỉ fold 1
FULL_VARIANTS_VIEC3 = ['freeze_router', 'dense']
SCREEN_VARIANTS_VIEC4 = ['alpha_0', 'alpha_2e-4', 'alpha_rho', 'alpha_1e-1', 'router_lr_1e-4', 'router_lr_1e-3']
TOP_HP_TO_FULL = 2                   # số biến thể có val loss thấp nhất ở tầng sàng lọc được chạy đủ fold
FULL_VARIANTS_VIEC5 = ['aux_div_only', 'aux_simp_only', 'alpha_0']

def vjobs(names, tasks, stage):
    # Mọi fold của một biến thể xong rồi mới sang biến thể kế: ngắt giữa chừng vẫn có biến thể đủ cặp fold.
    return [jq.job(t, f, stage, 0, VARIANTS[n], RESTART_MODEL_SEED) for t in tasks for n in names
            for f in ([0] if stage == 'screen' else VARIANT_FOLDS[t])]

def reference_jobs(tasks, stage):
    # Mốc so sánh = cấu hình gốc, gate 0 (chính là lượt của Bước 2).
    return [jq.job(t, f, stage, 0, None, RESTART_MODEL_SEED) for t in tasks
            for f in ([0] if stage == 'screen' else VARIANT_FOLDS[t])]

HP_FILE = RUN_DIR / 'variants' / 'hp_full.json'
def hp_full(tasks, must=False):
    # Chọn theo val loss tầng sàng lọc, ghi lại để các phiên sau dùng đúng lựa chọn này.
    chosen = jq.read_json(HP_FILE) or {}
    if any(t not in chosen for t in tasks):
        ready = [t for t in tasks if t not in chosen and not Q.pending(vjobs(SCREEN_VARIANTS_VIEC4, [t], 'screen'))]
        if ready:
            group_run('compare_variants.py', 'screen', '--run_dir', RUN_DIR, '--seed', RESTART_MODEL_SEED,
                      log_name='compare_variants_screen.log')
            compare = json.loads((RUN_DIR / 'variants' / 'compare_screen.json').read_text(encoding='utf-8'))
            for t in ready:
                top = jq.top_variants(compare, t, SCREEN_VARIANTS_VIEC4, TOP_HP_TO_FULL)
                if top:
                    chosen[t] = top
            jq.write_json(HP_FILE, chosen)
    missing = [t for t in tasks if t not in chosen]
    if missing:
        print('Chưa chọn được hyperparameter (tầng sàng lọc chưa đủ):', missing)
        assert not must, missing
    return {t: chosen[t] for t in tasks if t in chosen}
print('VARIANTS_READY', list(VARIANTS))
"""

SMOKE_VARIANTS = """# Chạy thử 8 bước cho các đường code chưa từng chạy trên GPU (~1 phút mỗi biến thể; đã thử rồi thì bỏ qua).
for _name in ['freeze_router', 'dense', 'alpha_0', 'router_lr_1e-3', 'aux_div_only', 'aux_simp_only']:
    _res = RUN_DIR / 'variants' / _name / 'screen_smoke' / f'seed_{RESTART_MODEL_SEED}' / 'gate_00' / 'mrpc' / 'fold_01' / 'result.json'
    if jq.read_json(_res) is None:
        Q.run('restart_worker.py', '--config', CONFIG_FILE, '--task', 'mrpc', '--fold', 0, '--seed', RESTART_MODEL_SEED,
              '--stage', 'screen', '--gate_seeds', '0', '--smoke_steps', 8,
              '--variant_json', json.dumps(VARIANTS[_name], ensure_ascii=False), log_name=f'smoke_{_name}.log')
        assert jq.read_json(_res) is not None, _name
    print('SMOKE_OK', _name)
"""

TIER2_CODE = """# Số gate tốt nhất mỗi task thực sự train ở tầng 2 (gate 0 luôn chạy kèm). Tổng hợp dùng đúng bảng này.
TIER2_K = {'cola': 2, 'mrpc': 2, 'rte': 2, 'mnli': 1}
TIER2_FOLDS = {t: range(EXP['n_splits']) for t in TIER2_K}      # thiếu CU thì đặt TIER2_FOLDS['mnli'] = range(2)

def tier2_jobs(task):
    top = PLAN['tasks'][task]['top'][:TIER2_K[task]]
    # Xong cả hai gate của một fold rồi mới sang fold kế, để fold nào xong cũng so được.
    return [jq.job(task, f, 'full', g, None, RESTART_MODEL_SEED)
            for f in TIER2_FOLDS[task] for g in top + ([0] if 0 not in top else [])]
"""

SELECT_FULL = """# Tổng hợp: best-of-K so với gate 0 (holdout chỉ để báo cáo). Không lấy baseline Cell 13 thay gate 0: lịch lr khác.
group_run('select_restarts.py', 'full', '--run_dir', RUN_DIR, '--seed', RESTART_MODEL_SEED, '--no_reuse_baseline',
          '--k', ','.join(f'{t}={k}' for t, k in TIER2_K.items()), log_name='select_full.log')
print(json.dumps(json.loads((RUN_DIR / 'restarts' / 'full_summary.json').read_text()), indent=2, ensure_ascii=False))
"""

VIZ = r"""# Trực quan hóa tầng 2 (chỉ đọc file, chạy được trên CPU).
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from scipy.stats import spearmanr
from IPython.display import display

R = RUN_DIR / 'restarts'
summ = json.loads((R / 'full_summary.json').read_text())
tasks = [t for t in ['cola', 'mrpc', 'rte', 'mnli'] if t in summ]
assert tasks, 'Chưa có task nào đủ gate ở tầng 2.'
METRIC_NAME = {'cola': 'MCC', 'mrpc': '(Acc+F1)/2', 'rte': 'Acc', 'mnli': 'Acc'}
df = pd.read_csv(R / 'full_per_fold.csv')
df['score'] = df['primary_holdout'] * 100
for col in ('in_top_k', 'chosen'):
    df[col] = df[col].astype(str).str.lower().eq('true')
# Chỉ các gate thuộc so sánh (top K và gate 0); bỏ gate thừa còn lại từ lần chạy trước.
df = df[df.task.isin(tasks) & (df.in_top_k | (df.gate_seed == 0))]

rows = []
for t in tasks:
    for fold, g in df[df.task == t].groupby('fold'):
        best, g0 = g[g.chosen].iloc[0], g[g.gate_seed == 0].iloc[0]
        rows.append({'task': t, 'fold': fold, 'gate chọn': int(best.gate_seed), 'best-of-K': best.score, 'gate 0': g0.score,
                     'TB top K': g[g.in_top_k].score.mean(), 'Δ (best − gate0)': best.score - g0.score})
tab = pd.DataFrame(rows)
display(tab.round(2))
D = 'Δ (best − gate0)'
agg = tab.groupby('task').agg(**{'Δ TB': (D, 'mean'), 'Δ std': (D, 'std'), 'thắng': (D, lambda x: int((x > 0).sum())),
                                'thua': (D, lambda x: int((x < 0).sum())), 'số fold': ('fold', 'count')}).reindex(tasks)
display(agg.round(2))

fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 4), squeeze=False)
for ax, t in zip(axes[0], tasks):
    d = df[df.task == t]
    for i, gs in enumerate(summ[t]['top_k']):
        s = d[d.gate_seed == gs].sort_values('fold')
        ax.plot(s.fold, s.score, 'o-', color=f'C{i}', alpha=.6, label=f'gate {gs}')
    s0 = d[d.gate_seed == 0].sort_values('fold')
    ax.plot(s0.fold, s0.score, 's--', color='black', label='gate 0')
    sc = d[d.chosen].sort_values('fold')
    ax.scatter(sc.fold, sc.score, marker='*', s=200, color='gold', edgecolor='black', zorder=5, label='được chọn')
    ax.set_title(f"{t.upper()} – best-of-{len(summ[t]['top_k'])}")
    ax.set_xlabel('fold'); ax.set_xticks(range(1, 6)); ax.set_ylabel(f'holdout {METRIC_NAME[t]} ×100')
    ax.grid(alpha=.3); ax.legend(fontsize=8)          # gate khác nhau ở mỗi task nên mỗi ô một chú giải
fig.tight_layout(); fig.savefig(R / 'fig_full_per_fold.png', dpi=150); plt.show()

fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 4), squeeze=False)
rng = np.random.default_rng(0)
for ax, t in zip(axes[0], tasks):
    tt, cols = tab[tab.task == t], ['gate 0', 'TB top K', 'best-of-K']
    for j, c in enumerate(cols):
        ax.errorbar(j, tt[c].mean(), yerr=tt[c].std() if len(tt) > 1 else None, fmt='D', ms=8, capsize=5, color=f'C{j}')
        ax.scatter(j + rng.uniform(-.12, .12, len(tt)), tt[c], color='grey', s=14)
    ax.set_xticks(range(3), cols); ax.set_ylabel(f'holdout {METRIC_NAME[t]} ×100'); ax.grid(axis='y', alpha=.3)
    ax.set_title(f"{t.upper()}  (Δ = {agg.loc[t, 'Δ TB']:+.2f}, n = {len(tt)} fold)")
fig.suptitle('Trung bình ± std giữa các fold (n−1); chấm xám = từng fold')
fig.tight_layout(); fig.savefig(R / 'fig_full_summary.png', dpi=150); plt.show()

fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 4), squeeze=False)
for ax, t in zip(axes[0], tasks):
    d = df[df.task == t]
    colors = {gs: f'C{i}' for i, gs in enumerate(summ[t]['top_k'])}
    for gs, g in d.groupby('gate_seed'):
        ax.scatter(g.selected_val_task_loss, g.score, label=f'gate {gs}', color=colors.get(gs, 'black'))
    rho = spearmanr(d.selected_val_task_loss, d.score).statistic if len(d) > 2 else float('nan')
    ax.set_title(f'{t.upper()}  ρ = {rho:.2f} (gộp {d.fold.nunique()} fold, mô tả)')
    ax.set_xlabel('val task loss của fold'); ax.set_ylabel(f'holdout {METRIC_NAME[t]} ×100'); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(R / 'fig_full_val_vs_holdout.png', dpi=150); plt.show()
print('Đã lưu hình vào', R)
"""

SUMMARY = """_hp = sorted(set(SCREEN_VARIANTS_VIEC4))        # chỉ biến thể đã chạy đủ fold mới được xét (xem compare_variants.py)
group_run('compare_variants.py', 'full', '--run_dir', RUN_DIR, '--seed', RESTART_MODEL_SEED,
          '--select', ','.join(_hp), log_name='compare_variants_full.log')
group_run('analyze_runs.py', RUN_DIR, '--out', RUN_DIR / 'analysis', log_name='analyze_runs.log')
from IPython.display import Markdown, display, Image
display(Markdown((RUN_DIR / 'analysis' / 'summary.md').read_text(encoding='utf-8')))
for _img in sorted((RUN_DIR / 'analysis').glob('fig_*.png')):
    display(Image(filename=str(_img)))
"""

FLUSH = """# Đẩy hết dữ liệu còn trong bộ đệm lên Drive. Chạy cell này TRƯỚC khi ngắt runtime.
AUTO_DISCONNECT = False      # True: tự ngắt runtime sau khi đồng bộ, khỏi tốn CU
if CLOUD_RUNTIME:
    gcs_sync()
    # Bản nén để tải về máy qua khung Files; chạy lại cell này bất cứ lúc nào để cập nhật.
    subprocess.run(['tar', 'czf', '/content/ket_qua_dynmoe.tgz', '-C', str(ROOT), 'runs/' + RUNS.name, 'prepared_data'], check=True)
    print('Bản nén: /content/ket_qua_dynmoe.tgz')
    print('Đã đồng bộ lên ' + BUCKET if BUCKET else 'Không có bucket: kết quả chỉ nằm trên ổ VM')
elif IN_COLAB:
    from google.colab import drive
    drive.flush_and_unmount()
    print('DRIVE_FLUSHED. Muốn chạy thêm cell khác: chạy lại từ Cell 01 để mount lại Drive.')
    if AUTO_DISCONNECT:
        from google.colab import runtime
        runtime.unassign()
"""


# ----------------------------------------------------------------------------- chạy nền + sao lưu (notebook mới)
STATUS_FUNCS = r"""import os, signal, subprocess, time
from pathlib import Path
BG = Path('/content/dynmoe_bg')                     # log, pid, script của tiến trình nền
def bg_pid():
    # pid của tiến trình nền đang sống, hoặc None (pid cũ bị dùng lại thì không nhận nhầm).
    try:
        pid = int((BG / 'pid').read_text())
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
        state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
        return pid if b'run_background.py' in cmd and state != 'Z' else None
    except (OSError, ValueError, IndexError):
        return None
def bg_tail(n=25):
    log = BG / 'run.log'
    return '\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-n:]) if log.exists() else '(chưa có log)'
"""
STATUS_CELL = STATUS_FUNCS + r"""
print(bg_tail())
if bg_pid():
    raise RuntimeError(f'ĐANG CHẠY NỀN (pid {bg_pid()}). Không cần chạy lại gì. Xem tiến độ: chạy cell "Theo dõi" ở cuối.')
print('Không có tiến trình nền: chạy tiếp các cell dưới.')
"""

BACKUP_SRC = r"""import os, shutil, subprocess, time
from pathlib import Path
ROOT, RUN = Path(os.environ['DM_ROOT']), os.environ['DM_RUN']
BUCKET, HF_REPO = os.environ.get('DM_BUCKET', ''), os.environ.get('DM_HF_REPO', '')
TGZ = Path('/content/ket_qua_dynmoe.tgz')

def _api():
    os.environ.pop('HF_HUB_OFFLINE', None)
    from huggingface_hub import HfApi
    return HfApi(token=os.environ['HF_TOKEN'])

def _tgz():
    tmp = TGZ.with_suffix('.tmp')
    names = [n for n in ('runs/' + RUN, 'prepared_data') if (ROOT / n).exists()]
    if names:
        r = subprocess.run(['tar', 'czf', str(tmp), '--exclude=*.tmp', '-C', str(ROOT), *names], capture_output=True, text=True)
        if r.returncode > 1:                        # 1: file đổi trong lúc nén, vẫn dùng được
            raise RuntimeError(r.stderr[-400:])
        tmp.replace(TGZ)

def check_private():
    api = _api()
    api.create_repo(HF_REPO, repo_type='dataset', private=True, exist_ok=True)
    assert api.repo_info(HF_REPO, repo_type='dataset').private, f'{HF_REPO} đang công khai; không đẩy kết quả lên.'

def push(check=False):
    # Đẩy kết quả ra ngoài VM. Lỗi mạng không làm dừng train; lần sau thử lại.
    ok = True
    if BUCKET:
        r = subprocess.run(['gcloud', 'storage', 'rsync', '-r', r'--exclude=.*\.tmp$', str(ROOT), BUCKET], capture_output=True, text=True)
        if r.returncode:
            ok = False
            print('SAO_LƯU_LỖI bucket:', r.stderr[-500:], flush=True)
    if HF_REPO:
        try:
            check_private()
            _api().upload_folder(repo_id=HF_REPO, repo_type='dataset', folder_path=str(ROOT), commit_message='sao luu',
                                 allow_patterns=[f'runs/{RUN}/**', 'prepared_data/**'], ignore_patterns=['*.tmp', '**/cache-*.arrow'])
        except Exception as error:
            ok = False
            print('SAO_LƯU_LỖI Hugging Face:', repr(error)[:400], flush=True)
    if not (BUCKET or HF_REPO):
        _tgz()
    if check and not ok:
        raise RuntimeError('Không sao lưu được ra ngoài VM; sửa trước khi train.')
    return ok

def pull():
    # VM mới: lấy bản sao lưu về, chỉ thêm file chưa có.
    if BUCKET:
        r = subprocess.run(['gcloud', 'storage', 'ls', BUCKET + '/'], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            subprocess.run(['gcloud', 'storage', 'rsync', '-r', '--no-clobber', BUCKET, str(ROOT)], check=True)
    if HF_REPO:
        check_private()
        tmp = Path('/content/hf_restore')
        _api().snapshot_download(HF_REPO, repo_type='dataset', local_dir=str(tmp))
        merge(tmp)
        shutil.rmtree(tmp, ignore_errors=True)
    if TGZ.exists() and not (ROOT / 'runs' / RUN / 'run_config.json').exists():
        tmp = Path('/content/tgz_restore')
        tmp.mkdir(exist_ok=True)
        subprocess.run(['tar', 'xzf', str(TGZ), '-C', str(tmp)], check=True)
        merge(tmp)
        shutil.rmtree(tmp, ignore_errors=True)

def merge(tmp):
    for src in sorted(Path(tmp).rglob('*')):
        rel = src.relative_to(tmp)
        dst = ROOT / rel
        if src.is_file() and rel.parts[0] in ('runs', 'prepared_data') and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
"""

STORAGE_NEW = r"""
# ----- Nơi sao lưu ngoài VM (điền một trong hai; có thể để trống cả hai) -----
import importlib, sys
from pathlib import Path
BUCKET = ''      # Cloud Storage, ví dụ 'gs://ten-bucket/dynmoe_project'
HF_REPO = ''     # Hugging Face dataset RIÊNG TƯ, ví dụ 'ten-cua-ban/dynmoe-ketqua' (tự tạo nếu chưa có)
CLOUD_RUNTIME = os.environ.get('VERTEX_PRODUCT') == 'COLAB_ENTERPRISE'
_root = Path(os.environ['DYNMOE_ROOT'])             # giữ đường dẫn cũ vì nó nằm trong run_config.json

BACKUP_SRC = @@BACKUP@@
BG.mkdir(parents=True, exist_ok=True)
(BG / 'backup.py').write_text(BACKUP_SRC, encoding='utf-8')
os.environ.update({'DM_ROOT': str(_root), 'DM_RUN': f'bs32_k5_{PINNED_RUN_ID}', 'DM_BUCKET': BUCKET, 'DM_HF_REPO': HF_REPO})
if HF_REPO and not os.environ.get('HF_TOKEN'):
    _tok = BG / 'hf_token'                          # lưu trên VM (chmod 600) để Run all lại không phải nhập
    if not _tok.exists():
        from getpass import getpass
        _value = getpass('Dán Hugging Face token (quyền Write; không hiện ra): ').strip()
        _tok.touch(mode=0o600)
        _tok.write_text(_value)
    os.environ['HF_TOKEN'] = _tok.read_text().strip()
if HF_REPO:
    try:
        import huggingface_hub
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'], check=True)
if str(BG) not in sys.path:
    sys.path.insert(0, str(BG))
import backup
backup = importlib.reload(backup)

if CLOUD_RUNTIME:
    _root.mkdir(parents=True, exist_ok=True)
    backup.pull()
    backup.push(check=True)                         # báo lỗi ngay nếu không ghi được
    if not (BUCKET or HF_REPO):
        print('!!! CẢNH BÁO: chưa có nơi sao lưu ngoài VM. Tải /content/ket_qua_dynmoe.tgz về máy đều đặn; xóa VM là mất.')
    _run = _root / 'runs' / f'bs32_k5_{PINNED_RUN_ID}'
    print('run_config.json:', (_run / 'run_config.json').exists(), '| số result.json:', len(list(_run.rglob('result.json'))))
"""

BG_SCRIPT = r"""import json, os, sys, threading, time, traceback
from pathlib import Path
C = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
TRAIN_ENV = {k: v for k, v in os.environ.items() if k not in ('HF_TOKEN',) and not k.startswith('DM_')}
for _k in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE'):
    os.environ.pop(_k, None)                        # tiến trình này cần mạng để sao lưu; process train vẫn offline
sys.path[:0] = [str(Path(__file__).parent), C['GROUP'] + '/src']
import backup
import job_queue as jq
PY, GROUP, CONFIG_FILE, LANG, EXP = C['PY'], Path(C['GROUP']), Path(C['CONFIG_FILE']), C['LANG'], C['EXP']
SESSION_START, SESSION_HOURS = time.monotonic(), C['SESSION_HOURS']
NS = globals()

def safe_push():
    try:
        backup.push()
    except Exception as error:
        print('SAO_LƯU_LỖI', repr(error)[:400], flush=True)

def loop():
    while True:
        time.sleep(300)
        safe_push()
threading.Thread(target=loop, daemon=True).start()

STAGES = json.loads(Path(sys.argv[1]).with_name('stages.json').read_text(encoding='utf-8'))
failed = []
for name, code in STAGES:
    print(f'##### {time.strftime("%H:%M:%S")} {name}', flush=True)
    try:
        exec(compile(code, name, 'exec'), NS)
    except Exception:
        failed.append(name)
        traceback.print_exc()
        sys.stdout.flush()
        if name.startswith('0'):                    # phần chuẩn bị hỏng thì không chạy tiếp được
            break
safe_push()
print('##### NỀN_XONG', 'lỗi ở: ' + str(failed) if failed else 'không lỗi', '| lượt lỗi:', getattr(NS.get('Q'), 'failed', None), flush=True)
"""

LAUNCH = r"""# Ghi script rồi chạy nền: tắt trình duyệt, mất mạng, gập máy hay khởi động lại kernel đều không dừng train.
BG_SCRIPT = @@SCRIPT@@
STAGES = [
@@STAGES@@
]
assert not bg_pid(), 'Đang có tiến trình nền.'
(BG / 'run_background.py').write_text(BG_SCRIPT, encoding='utf-8')
(BG / 'stages.json').write_text(json.dumps(STAGES, ensure_ascii=False), encoding='utf-8')
(BG / 'context.json').write_text(json.dumps({
    'PY': str(PY), 'GROUP': str(GROUP), 'CONFIG_FILE': str(CONFIG_FILE), 'LANG': str(LANG), 'EXP': EXP,
    'SESSION_HOURS': SESSION_HOURS}, ensure_ascii=False), encoding='utf-8')
_env = {**TRAIN_ENV, **{k: os.environ[k] for k in ('DM_ROOT', 'DM_RUN', 'DM_BUCKET', 'DM_HF_REPO', 'HF_TOKEN') if k in os.environ}}
with (BG / 'run.log').open('a', encoding='utf-8') as _log:
    _p = subprocess.Popen([sys.executable, '-u', str(BG / 'run_background.py'), str(BG / 'context.json')], env=_env,
                          stdin=subprocess.DEVNULL, stdout=_log, stderr=subprocess.STDOUT, start_new_session=True)
(BG / 'pid').write_text(str(_p.pid))
print('ĐÃ CHẠY NỀN, pid', _p.pid, '| log:', BG / 'run.log')
"""

FOLLOW = STATUS_FUNCS + r"""
# Theo dõi log tới khi xong. Bấm dừng cell này KHÔNG dừng train. Cell bận cũng giúp runtime không bị coi là nhàn rỗi.
_pos = 0
_log = BG / 'run.log'
while True:
    _alive = bg_pid() is not None
    if _log.exists():
        with _log.open(encoding='utf-8', errors='replace') as _f:
            _f.seek(_pos)
            _new = _f.read()
            _pos = _f.tell()
        for _line in _new.splitlines():
            if len(_line) < 400 or _line.startswith('EPOCH_RESULT'):
                print(_line[:220], flush=True)
    if not _alive:
        break
    time.sleep(20)
assert 'NỀN_XONG' in bg_tail(3), 'Tiến trình nền dừng giữa chừng: Run all lại để chạy tiếp.'
"""

STOP = STATUS_FUNCS + r"""
# Chỉ khi muốn dừng hẳn: đặt STOP = True rồi chạy cell này. Lượt đang dở sẽ chạy lại từ đầu ở lần sau.
STOP = False
if STOP and bg_pid():
    os.killpg(bg_pid(), signal.SIGTERM)             # cả process train con
    print('Đã dừng.')
"""

def lit(text):
    assert "\x27\x27\x27" not in text, 'chuỗi có ba nháy đơn'
    return "r\x27\x27\x27" + text + "\x27\x27\x27"


def src(cell):
    return ''.join(cell['source'])


def cell(kind, text, cid):
    c = {'cell_type': kind, 'id': cid, 'metadata': {}, 'source': text.rstrip('\n').splitlines(True)}
    if kind == 'code':
        c.update({'execution_count': None, 'outputs': []})
    return c


def swap(text, old, new):
    assert text.count(old) == 1, (text.count(old), old[:120])
    return text.replace(old, new)


def patched_setup(base, require_existing, run_id=PINNED_RUN_ID, storage=None):
    """Cell 01–11 (chỉ số 1..24 của notebook gốc) đã vá, dùng chung cho cả hai notebook."""
    t = [src(c) for c in base[:25]]
    t[2] = swap(t[2], MOUNT_OLD, MOUNT_NEW)
    t[2] = swap(t[2], 'USE_DRIVE_ON_COLAB = True', 'USE_DRIVE_ON_COLAB = not CLOUD_RUNTIME   # cloud runtime dùng nơi sao lưu ở cell cấu hình')
    t[2] = swap(t[2], "print('ROOT:', ROOT)", "# Ghi thử để chắc chắn ROOT ghi được.\n(ROOT / '.write_test').write_text('ok'); (ROOT / '.write_test').unlink()\n"
                "print('ROOT:', ROOT, '| trên Drive:', os.path.ismount('/content/drive'))")
    t[6] = swap(t[6], VENV_OLD, VENV_NEW)
    t[6] = t[6].rstrip() + '''

def run_once(command, name, key='', **kwargs):
    # Đã cài xong trên VM này (cùng venv, cùng nội dung) thì bỏ qua khi Run all lại.
    marker = ENV / '.once' / f"{name}_{hashlib.sha256(key.encode()).hexdigest()[:12]}"
    if marker.exists():
        print('ĐÃ CÀI, bỏ qua:', name)
        return
    run_logged(command, name, **kwargs)
    marker.parent.mkdir(exist_ok=True)
    marker.write_text('ok')
'''
    t[8] = swap(t[8], PIP_OLD, PIP_NEW).replace('run_logged(', 'run_once(')
    t[14] = swap(t[14], "run_logged([PY, '-m', 'pip', 'install', '-v'", "run_once([PY, '-m', 'pip', 'install', '-v'")
    t[14] = swap(t[14], "'tutel_build.log', cwd=LANG, live=True)", "'tutel_build.log', cwd=LANG, live=True,\n         key=json.dumps([GROUP_SOURCES['gate.py'], GROUP_SOURCES['losses.py'], JOB_ENV['TORCH_CUDA_ARCH_LIST'], EXP['source_commit']]))")
    t[12] = SOURCES
    t[22] = swap(t[22], ROUTER_OLD, ROUTER_NEW)
    a, b = t[24].index(CONFIG_OLD_START), t[24].index(CONFIG_OLD_END)
    tail_env = "(RUNS / 'group_repo.json').write_text(json.dumps({'path': str(GROUP), 'commit': GROUP_HEAD,\n    'dirty': GROUP_DIRTY, 'config_name': CONFIG_NAME}, indent=2))\n"
    assert tail_env in t[24][a:b]
    t[24] = t[24][:a] + CONFIG_NEW + t[24][b:]
    t[24] = swap(t[24], LOAD_OLD, LOAD_NEW)
    t[24] = swap(t[24], LINE_OLD, LINE_NEW)
    t[23] = swap(t[23], '## Cell 11 — Tạo worker, lưu cấu hình và hàm chạy có log\n',
                 '## Cell 11 — Tạo worker, nối tiếp run cũ và hàm chạy có log\n\n'
                 f'**Nối tiếp:** dùng nguyên `run_config.json` của run `{PINNED_RUN_ID}` trên Drive sau khi kiểm tra tương thích '
                 '(GPU, phiên bản thư viện, code, dữ liệu phải trùng; bản vá lỗi của Python 3.10 chỉ cảnh báo). Mỗi phiên ghi một dòng vào `sessions.jsonl`.\n')
    out = [cell('code', (SETTINGS_OLD % require_existing).replace(f"PINNED_RUN_ID = '{PINNED_RUN_ID}'", f"PINNED_RUN_ID = '{run_id}'") + (storage or STORAGE), 'session-settings')]
    for i in range(1, 25):
        c = cell(base[i]['cell_type'], t[i], base[i].get('id') or f'setup-{i:02d}')
        out.append(c)
        if i == 2:
            out += [cell('markdown', PATCH_MD, 'patch-md'), cell('code', PATCH_CODE % build_patch(), 'patch-code')]
    return out


def build_old(nb):
    base = nb['cells']
    head = cell('markdown', src(base[0]) + """

> **Bản vá 2026-12-02.** Vẫn là run `%s`. Đã sửa: (1) luôn mount Drive; (2) chạy tiếp đúng run cũ trên runtime mới;
> (3) tổng hợp tầng 2 theo đúng số gate đã train; (4) chọn hyperparameter trên cùng tập fold; (5) lỗi lệch thiết bị khi đo độ tách
> expert; (6) bấm dừng thì process train cũng dừng, log không bị ghi đè, `result.json` hỏng được chạy lại; (7) hạn giờ theo CU.
> Lượt đã có `result.json` không chạy lại. Lượt đang dở lúc ngắt chạy lại từ epoch 1.
> Để chạy phần còn thiếu, dùng `2026-12-02_chay-phan-con-thieu.ipynb`.""" % PINNED_RUN_ID, 'intro')
    out = [head] + patched_setup(base, 'False')
    for i in range(25, len(base)):
        kind, text = base[i]['cell_type'], src(base[i])
        if i == 29:
            text = text.replace('## Cell 13 — Chạy đầy đủ 3 seed × 15 fold', '## Cell 13 — Baseline: mỗi seed × 4 task × 5 fold')
            text = text.replace('MRPC → CoLA → RTE, mỗi task 5 fold.', 'MRPC → CoLA → RTE → MNLI, mỗi task 5 fold.')
            text = text.replace('Tổng cộng 45 lượt full, mỗi seed nằm trong `seed_<s>/`.', 'Với `seeds = [0]` là 20 lượt, nằm trong `seed_0/`.')
        if i == 38:
            text = QUEUE_CODE
        elif i == 40:
            text = text.replace("for task in EXP['tasks']:\n", "for task in EXP['tasks']:\n    if jq.read_json(RUN_DIR / 'audit' / f'audit_{task}.json') is not None:\n        print('đã có kiểm kê', task)\n        continue\n")
            assert 'đã có kiểm kê' in text
        elif i == 42:
            text = text[:text.index('# Smoke:')] + """# Smoke: 2 gate seed trong cùng một process, 8 bước, task đầu tiên (đã chạy rồi thì worker tự bỏ qua).
group_run('restart_worker.py', '--config', CONFIG_FILE, '--task', EXP['tasks'][0], '--fold', 0,
          '--seed', RESTART_MODEL_SEED, '--stage', 'screen', '--gate_seeds', '1,2', '--smoke_steps', 8, *_iso,
          log_name='restart_smoke.log', show_all=False)
"""
        elif i == 43:
            text = "# Tầng 0 (không train).\nif jq.read_json(OUT0 / 'screen0.json') is None:\n" + '\n'.join(
                '    ' + l for l in text.splitlines()[1:]) + "\nelse:\n    print('đã có tầng 0')\n"
        elif i == 44:
            text = """# Tầng 1: fold 1, 1 epoch cho mỗi gate seed. Chỉ dùng một runtime cho mỗi task tại một thời điểm.
for task in EXP['tasks']:
    Q.run_jobs([jq.job(task, 0, 'screen', g, None, RESTART_MODEL_SEED) for g in range(RESTART_R[task])], f'tầng 1 {task}')
"""
        elif i == 45:
            text = """# Chọn top K mỗi task theo val loss tầng 1. Đã có full_plan.json thì giữ nguyên, không xếp hạng lại.
PLAN_FILE = RUN_DIR / 'restarts' / 'full_plan.json'
if jq.read_json(PLAN_FILE) is None:
    group_run('select_restarts.py', 'screen', '--run_dir', RUN_DIR, '--seed', RESTART_MODEL_SEED, '--no_reuse_baseline',
              '--k', max(RESTART_K.values()), '--screen0', OUT0, log_name='select_screen.log')
PLAN = json.loads(PLAN_FILE.read_text())
for task, info in PLAN['tasks'].items():
    print(task, 'top', info['top'])
"""
        elif i == 46:
            text = TIER2_CODE + """
for task in ['cola', 'mrpc', 'rte', 'mnli']:
    Q.run_jobs(tier2_jobs(task), f'tầng 2 {task}')
"""
        elif i == 47:
            text = SELECT_FULL
        elif i == 49:
            text = VARIANTS_CODE
        elif i == 51:
            text = SMOKE_VARIANTS + """
for task in VARIANT_TASKS:
    Q.run_jobs(reference_jobs([task], 'full'), f'mốc {task}')
    Q.run_jobs(vjobs(FULL_VARIANTS_VIEC3, [task], 'full'), f'Việc 3 {task}')
"""
        elif i == 53:
            text = """for task in VARIANT_TASKS:
    Q.run_jobs(reference_jobs([task], 'screen') + vjobs(SCREEN_VARIANTS_VIEC4, [task], 'screen'), f'Việc 4 sàng lọc {task}')
HP_FULL = hp_full(VARIANT_TASKS)
print('Đưa vào tầng full:', HP_FULL)
for task in HP_FULL:
    Q.run_jobs(vjobs(HP_FULL[task], [task], 'full'), f'Việc 4 full {task}')
"""
        elif i == 55:
            text = """for task in VARIANT_TASKS:
    Q.run_jobs(vjobs(FULL_VARIANTS_VIEC5, [task], 'full'), f'Việc 5 {task}')
"""
        elif i == 57:
            text = SUMMARY
        if i == 48:
            text = text.replace('≈ 25 phút cho mỗi task nhỏ, ≈ 2,3 giờ cho MNLI', '≈ 20–27 phút cho mỗi task nhỏ, ≈ 3,6 giờ cho MNLI')
            text = text.replace('≈ 10 phút MNLI', '≈ 15 phút MNLI')
        out.append(cell(kind, text, base[i].get('id') or f'old-{i:02d}'))
        if i == 47:
            out.append(cell('code', VIZ, 'viz-tier2'))
        if i == 57:
            out.append(cell('code', FLUSH, 'flush'))
    return out


def build_new(nb):
    base = nb['cells']
    q_setup = QUEUE_CODE + """
RESTART_MODEL_SEED = 0
SMALL = ['cola', 'mrpc', 'rte']
# Top gate theo báo cáo 1/12 (tầng 1 không chạy lại).
PLAN_FILE = RUN_DIR / 'restarts' / 'full_plan.json'
if jq.read_json(PLAN_FILE) is None:
    _top = {'cola': [28, 20, 8], 'mrpc': [12, 15, 17], 'rte': [6, 5, 30], 'mnli': [11, 18, 15]}
    jq.write_json(PLAN_FILE, {'source': 'báo cáo 1/12', 'tasks': {t: {'top': g, 'train': g + [0]} for t, g in _top.items()}})
PLAN = jq.read_json(PLAN_FILE)
""" + TIER2_CODE
    stages = [
        ('0. chuẩn bị', q_setup),
        ('0. mốc gate 0, 1 epoch, 4 task', "assert Q.run_jobs([jq.job(t, 0, 'screen', 0, None, RESTART_MODEL_SEED) for t in EXP['tasks']], 'mốc 1 epoch'), 'thiếu mốc 1 epoch'\n"),
        ('0. biến thể', VARIANTS_CODE),
        ('chạy thử biến thể', SMOKE_VARIANTS),
        ('A0. mốc gate 0, task nhỏ', "for task in SMALL:\n    Q.run_jobs(reference_jobs([task], 'full'), f'mốc {task}')\n"),
        ('A. Việc 3', "for task in SMALL:\n    Q.run_jobs(vjobs(FULL_VARIANTS_VIEC3, [task], 'full'), f'Việc 3 {task}')\n"),
        ('B. Việc 4', """for task in SMALL:
    Q.run_jobs(vjobs(SCREEN_VARIANTS_VIEC4, [task], 'screen'), f'Việc 4 sàng lọc {task}')
for task, names in hp_full(SMALL).items():
    print(task, '->', names)
    Q.run_jobs(vjobs(names, [task], 'full'), f'Việc 4 full {task}')
"""),
        ('C. Việc 5', "for task in SMALL:\n    Q.run_jobs(vjobs(FULL_VARIANTS_VIEC5, [task], 'full'), f'Việc 5 {task}')\n"),
        ('D. tầng 2 MNLI', "Q.run_jobs(tier2_jobs('mnli'), 'tầng 2 mnli')\n"),
        ('E. MNLI Việc 3-5', """Q.run_jobs(reference_jobs(['mnli'], 'full'), 'mốc mnli')
Q.run_jobs(vjobs(FULL_VARIANTS_VIEC3, ['mnli'], 'full'), 'Việc 3 mnli')
Q.run_jobs(vjobs(SCREEN_VARIANTS_VIEC4, ['mnli'], 'screen'), 'Việc 4 sàng lọc mnli')
for task, names in hp_full(['mnli']).items():
    Q.run_jobs(vjobs(names, [task], 'full'), f'Việc 4 full {task}')
Q.run_jobs(vjobs(FULL_VARIANTS_VIEC5, ['mnli'], 'full'), 'Việc 5 mnli')
"""),
        ('G. tổng hợp', """group_run('select_restarts.py', 'full', '--run_dir', RUN_DIR, '--seed', RESTART_MODEL_SEED, '--no_reuse_baseline',
          '--k', ','.join(f'{t}={k}' for t, k in TIER2_K.items()), log_name='select_full.log')
group_run('compare_variants.py', 'full', '--run_dir', RUN_DIR, '--seed', RESTART_MODEL_SEED,
          '--select', ','.join(sorted(SCREEN_VARIANTS_VIEC4)), log_name='compare_variants_full.log')
group_run('analyze_runs.py', RUN_DIR, '--out', RUN_DIR / 'analysis', log_name='analyze_runs.log')
"""),
    ]
    stage_src = ''.join(f'    [{n!r}, {lit(t)}],\n' for n, t in stages)
    launch = LAUNCH.replace('@@SCRIPT@@', lit(BG_SCRIPT)).replace('@@STAGES@@', stage_src.rstrip('\n'))
    c = [cell('markdown', f"""# DynMoE — chạy phần còn thiếu (run `{NEW_RUN_ID}`), chạy nền

**Cách dùng:** GPU L4 → điền `BUCKET` hoặc `HF_REPO` ở cell cấu hình → *Run all*. Cell cuối hiện tiến độ.

**Train chạy thành tiến trình nền trên VM.** Đóng máy, mất mạng hay kernel khởi động lại không dừng train, miễn là VM còn chạy.

| Chuyện gì xảy ra | Làm gì khi quay lại | Mất gì |
|---|---|---|
| Đóng trình duyệt / gập máy, VM còn chạy | Chạy cell "Trạng thái" rồi "Theo dõi" | Không |
| Kernel khởi động lại, VM còn chạy | Như trên | Không |
| VM bị dừng rồi bật lại (còn ổ đĩa) | *Run all*; bước cài đã xong được bỏ qua | Lượt đang dở |
| VM bị xóa, có `BUCKET`/`HF_REPO` | VM L4 mới, *Run all* | Lượt đang dở và ≤ 5 phút cuối; phải cài lại |
| VM bị xóa, không có nơi sao lưu | Tải bản `.tgz` đã lưu về máy lên `/content`, *Run all* | Phần sau bản tải gần nhất |

Lượt đang dở: ≤ 6 phút với task nhỏ, ≤ 43 phút với MNLI. Không chạy notebook này trên hai VM cùng lúc.

Nội dung: mốc gate 0 (~1,6 giờ) → Việc 3, 4, 5 của CoLA/MRPC/RTE → tầng 2 và Việc 3–5 của MNLI → tổng hợp. 32 gate tầng 1 và các gate
top của CoLA/MRPC/RTE không chạy lại (số lấy từ báo cáo 1/12); không trộn điểm cũ vào so cặp Việc 3–5. Baseline 10 epoch: không có ở đây.""", 'intro'),
         cell('markdown', '## Trạng thái — chạy cell này đầu tiên khi quay lại', 'status-md'),
         cell('code', STATUS_CELL, 'status')]
    c += patched_setup(base, 'False', NEW_RUN_ID, STORAGE_NEW.replace('@@BACKUP@@', lit(BACKUP_SRC)))
    c += [
        cell('markdown', '## Cell 12 — Chạy nền', 'launch-md'),
        cell('code', launch, 'launch'),
        cell('markdown', '## Theo dõi — bấm dừng cell này không dừng train', 'follow-md'),
        cell('code', FOLLOW, 'follow'),
        cell('markdown', '## Kết quả (chạy sau khi nền xong; cần đã chạy Cell 01–12 trong kernel này)', 'g-md'),
        cell('code', "exec(dict(STAGES)['0. chuẩn bị'])\nif jq.read_json(RUN_DIR / 'variants' / 'variants_spec.json') is not None:\n    exec(dict(STAGES)['0. biến thể'])\n"
                     "from IPython.display import display\n" + SELECT_FULL, 'g1'),
        cell('code', "if not json.loads((RUN_DIR / 'restarts' / 'full_summary.json').read_text()):\n    print('Tầng 2 chưa có task nào đủ gate: bỏ qua hình.')\nelse:\n" + textwrap.indent(VIZ, '    '), 'g2'),
        cell('code', SUMMARY, 'g3'),
        cell('code', "# Sao lưu lần cuối.\nbackup.push(check=True)\nif not (BUCKET or HF_REPO):\n    print('Tải /content/ket_qua_dynmoe.tgz về máy trước khi xóa VM.')\n"
                     "if IN_COLAB and not CLOUD_RUNTIME:\n    from google.colab import drive\n    drive.flush_and_unmount()\n", 'h'),
        cell('markdown', '## Dừng train (chỉ khi cần)', 'stop-md'),
        cell('code', STOP, 'stop'),
    ]
    return c


def write(path, nb, cells):
    out = {'cells': cells, 'metadata': {'kernelspec': nb['metadata']['kernelspec'], 'language_info': {'name': 'python'},
                                        'accelerator': 'GPU', 'colab': {'gpuType': 'L4', 'provenance': []}},
           'nbformat': 4, 'nbformat_minor': 5}
    ids = [c['id'] for c in cells]
    assert len(set(ids)) == len(ids), ids
    path.write_bytes((json.dumps(out, ensure_ascii=False, indent=1) + '\n').encode('utf-8'))


def main():
    # Luôn dựng từ bản gốc ở ID_COMMIT nên chạy lại nhiều lần vẫn ra cùng kết quả.
    nb = json.loads(base_source('notebooks/2026-11-29_group-gate_runner.ipynb'))
    write(OLD, nb, build_old(nb))
    write(NEW, nb, build_new(nb))
    print('Đã ghi', OLD.name, NEW.name)


if __name__ == '__main__':
    main()
