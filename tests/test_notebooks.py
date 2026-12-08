"""Bản vá nhúng trong notebook và hàng đợi chạy tiếp. Chạy trên CPU:  python tests/test_notebooks.py"""
import builtins
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from _common import REPO_ROOT, run_tests
import job_queue as jq
import restart as rs

sys.path.insert(0, str(REPO_ROOT / 'scripts'))
import build_notebooks as bn  # noqa: E402


def _cells(path):
    return {c['id']: ''.join(c['source']) for c in json.loads(path.read_text(encoding='utf-8'))['cells']}


def test_patch_applies_on_pinned_commit_and_is_idempotent():
    for path in (bn.OLD, bn.NEW):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            group = Path(tmp) / 'g'
            subprocess.run(['git', 'clone', '-q', str(REPO_ROOT), str(group)], check=True)
            subprocess.run(['git', '-C', str(group), 'checkout', '-q', '--detach', bn.ID_COMMIT], check=True)
            code = ('import os, re, sys, subprocess, hashlib\nfrom pathlib import Path\n'
                    f'GROUP = Path({str(group)!r})\nos.environ["DYNMOE_GROUP_COMMIT"] = {bn.ID_COMMIT!r}\n')
            saved, ns = sys.path[:], {}
            exec(code + _cells(path)['patch-code'], ns)
            assert ns['apply_patch']() == 'đã áp từ trước'
            sys.path[:] = saved
            for rel in bn.PATCHED_FILES:
                want = (REPO_ROOT / rel).read_bytes().replace(b'\r\n', b'\n')
                assert (group / rel).read_bytes().replace(b'\r\n', b'\n') == want, rel


def test_id_files_untouched_by_patch():
    # File tham gia RUN_ID không được nằm trong bản vá.
    assert not any(f.startswith('scripts/runner/') for f in bn.PATCHED_FILES)
    assert not {'src/gate.py', 'src/losses.py', 'src/router_logging.py'} & set(bn.PATCHED_FILES)


def test_drive_always_mounted_and_run_pinned():
    for path in (bn.OLD, bn.NEW):
        text = '\n'.join(_cells(path).values())
        assert "'DYNMOE_ROOT' not in os.environ" not in text and 'os.path.ismount(_mnt)' in text
        run_id = bn.PINNED_RUN_ID if path == bn.OLD else bn.NEW_RUN_ID
        assert f"PINNED_RUN_ID = '{run_id}'" in text and 'flush_and_unmount' in text
    assert bn.NEW_RUN_ID != bn.PINNED_RUN_ID


def test_notebooks_are_up_to_date():
    nb = json.loads(bn.base_source('notebooks/2026-11-29_group-gate_runner.ipynb'))
    for path, build in ((bn.OLD, bn.build_old), (bn.NEW, bn.build_new)):
        assert json.loads(path.read_text(encoding='utf-8'))['cells'] == build(nb), path.name


def test_variant_matches_worker_and_paths():
    for spec in ({'dense': True, 'note': 'x'}, {'exp': {'aux_loss_weight': 2e-4}},
                 {'trainer_args': ['--cv_router_lr', '1e-3']}, {'env': {'DYNMOE_AUX_COMPONENTS': 'div'}}):
        v = jq.variant('abc', spec)
        assert v == rs.parse_variant(json.dumps(v)) == json.loads(json.dumps(v))
        for var in (None, v):
            j = jq.job('mnli', 2, 'full', 11, var)
            assert jq.result_path('r', j).parent == rs.stage_dir('r', 'full', 0, 11, 'mnli', 2, v['name'] if var else None)


def test_check_run_config():
    base = {'experiment': {'a': 1}, 'execution': {}, 'trainer_sha256': 't', 'worker_sha256': 'w', 'paths': {},
            'environment': {'python': '3.10.22', 'gpu': 'NVIDIA L4'}, 'data': {'rte': {'origin': 1, 'n': 2}}}
    assert jq.check_run_config(base, json.loads(json.dumps(base))) == ([], [])
    e, w = jq.check_run_config(base, {**base, 'environment': {'python': '3.10.23', 'gpu': 'NVIDIA L4'}})
    assert not e and len(w) == 1
    for change in ({'environment': {'python': '3.10.22', 'gpu': 'T4'}}, {'trainer_sha256': 'x'}, {'experiment': {'a': 2}},
                   {'data': {'rte': {'origin': 1, 'n': 3}}}):
        assert jq.check_run_config(base, {**base, **change})[0], change


def _queue(tmp, **kw):
    cfg = Path(tmp) / 'run' / 'run_config.json'
    cfg.parent.mkdir()
    cfg.write_text('{}')
    group = Path(tmp) / 'group'
    (group / 'scripts').mkdir(parents=True)
    return jq.Queue(sys.executable, group, cfg, tmp, os.environ, **kw), group


def _put(q, j, **change):
    jq.write_json(jq.result_path(q.run_dir, j), {'status': 'completed', 'config_hash': q.config_hash, 'gate_seed': j['gate'],
                                                 'epochs': jq.EPOCHS[j['stage']], 'variant': j['variant'],
                                                 'wall_seconds': 60.0, **change})


def test_done_corrupt_and_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        q, _ = _queue(tmp)
        j = jq.job('rte', 0, 'full')
        assert not q.done(j)
        _put(q, j)
        assert q.done(j) and q.pending([j]) == []
        path = jq.result_path(q.run_dir, j)
        for bad in (b'', b'{"status": "comp', bytes([255, 254, 0])):
            path.write_bytes(bad)
            assert not q.done(j) and not path.exists() and list(path.parent.glob('result.json.corrupt_*'))
        _put(q, j, config_hash='khac')
        try:
            q.done(j)
        except RuntimeError as e:
            assert 'config_hash' in str(e)
        else:
            raise AssertionError('phải báo lỗi')


def test_budget_stops_before_start():
    with tempfile.TemporaryDirectory() as tmp:
        q, _ = _queue(tmp, session_hours=0.5)
        assert q.run_jobs([jq.job('mnli', 0, 'full', 11)], 'mnli') is False      # 43 phút > 30 phút: không khởi động
        assert q.failed == []


def test_failed_job_does_not_block_next():
    with tempfile.TemporaryDirectory() as tmp:
        q, group = _queue(tmp)
        (group / 'scripts' / 'restart_worker.py').write_text(
            'import sys\na = sys.argv\nsys.exit(1 if a[a.index("--fold") + 1] == "0" else 0)\n')
        assert q.run_jobs([jq.job('rte', 0, 'full'), jq.job('rte', 1, 'full')]) is False
        assert len(q.failed) == 2                                                 # fold 2 thoát 0 nhưng không có kết quả


def test_interrupt_kills_child():
    with tempfile.TemporaryDirectory() as tmp:
        q, group = _queue(tmp)
        (group / 'scripts' / 'slow.py').write_text('import time\nprint("RESTART_X", flush=True)\ntime.sleep(60)\n')
        real = builtins.print

        def boom(*a, **k):
            if a and 'RESTART_X' in str(a[0]):
                raise KeyboardInterrupt
            real(*a, **k)
        builtins.print = boom
        start = time.time()
        try:
            q.run('slow.py', log_name='slow.log')
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError('phải bị ngắt')
        finally:
            builtins.print = real
        assert time.time() - start < 30


if __name__ == '__main__':
    run_tests(dict(globals()))
