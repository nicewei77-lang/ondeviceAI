"""CUB B0rec60의 T4 완료 모델과 중간 체크포인트를 보존하고 Mac에서 남은 학습을 실행한다."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import os
import json
from pathlib import Path
import shutil
import sys
import tempfile

import torch

from . import b0_recovered_kd as kd
from . import recovered_checks as checks
from .bootstrap import load_runtime
from .rq1_t4 import STUDENT_SPEC

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/rq1_local'
INPUT = BASE / 'inputs'
DATA = ROOT / 'data/CUB_200_2011/CUB_200_2011'
SOURCE_SHA = 'c676bd441a745bd7311b9565b34bc36eb9060eacef5ba0759066b3d1a39ece68'
CODE_ID = '872e1a3560df5dce08a03efdf0932763299545a61921f95418a3b2a6ef9545af'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@contextmanager
def workspace():
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / 'run.lock').open('a') as lock, tempfile.TemporaryDirectory(dir=BASE) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        load_runtime('kd', repo_root=ROOT, drive_project_root=BASE, extract_parent=tmp)
        yield


def check_files(io):
    files = io.json_read(INPUT / 'manifest.json')
    for name, meta in files.items():
        path = INPUT / name
        if name == 'teacher.pth' and not path.exists():
            require(meta['sha'] == checks.PUBLISHED_SHA_BY_BUDGET[60], 'Teacher 해시 불일치')
            continue
        require(path.resolve().parent == INPUT and path.stat().st_size == meta['size']
                and sha(path) == meta['sha'], f'입력 검증 실패 {name}')
    require(sha(INPUT / '43_last.pt') == SOURCE_SHA, 'T4 재개 파일 불일치')
    initial = io.json_read(ROOT / 'docs/results/cub_b0_recovered/inputs.json')['seed_44.pt']
    require(sha(INPUT / 'initial44.pt') == initial['sha256'], '초기화 해시 불일치')
    return files


def load_local_teacher(ref, models, io):
    """로컬 사본이 없으면 지정된 B0rec60만 메모리에 내려받아 검증한다."""
    path = INPUT / 'teacher.pth'
    if path.is_file():
        return kd.load_teacher(path, ref['sha256'], models, io)
    import requests
    teacher_id = os.environ.get('ONDEVICE_B0REC60_FILE_ID', '').strip()
    require(teacher_id, '로컬 teacher.pth 또는 ONDEVICE_B0REC60_FILE_ID를 지정하세요.')
    params = dict(id=teacher_id, export='download', confirm='t')
    with requests.get('https://drive.usercontent.google.com/download', params=params,
                      timeout=120, stream=True) as response:
        response.raise_for_status()
        raw = response.raw.read(351517648)
    require(len(raw) == 351517647, 'B0rec60 다운로드가 불완전하다.')
    return kd.load_teacher_bytes(raw, ref['sha256'], models, io)


def datasets(io, data, cfg, root, pin):
    manifest = io.json_read(root / pin['reference_manifest'])
    require(io.identity(manifest) == pin['split_id'] == checks.SPLIT_ID, '분할 불일치')
    for name, digest in manifest['source']['metadata_sha256'].items():
        require(sha(DATA / name) == digest, f'CUB 메타데이터 불일치 {name}')
    sets = {}
    for split, count in [('train', 4794), ('val', 1200), ('test', 5794)]:
        records = manifest[split]
        require(len(records) == count and all((DATA / r['path']).is_file() for r in records),
                f'이미지 누락 {split}')
        sets[split] = data.ImageDataset(DATA, records, data.make_transforms(cfg, split == 'train'),
                                        manifest['preprocessing']['bottom_crop_pixels'])
    return sets, manifest


def local_runtime(io):
    env = io.environment_record()
    return dict(device_type='mps', amp_enabled=False, python_major_minor=list(sys.version_info[:2]),
                versions={k: env['versions'][k] for k in ('torch', 'torchvision', 'numpy', 'Pillow')},
                torch_cuda=env['torch_cuda'], gpu=None)


def check_best(io, path, contract, history):
    best = io.checkpoint_read(path)
    chosen = kd.validation_best(history)
    require(best['contract'] == contract and best['model_spec'] == STUDENT_SPEC
            and io.model_state_identity(best['model_state']) == best['model_digest']
            and best['epoch'] + 1 == chosen['epoch']
            and best['val_metrics'] == dict(accuracy_pct=chosen['val_accuracy_pct'], loss=chosen['val_loss']),
            f'검증 최적 모델 불일치 {path}')
    return best


def validate_t4(io, cfg, pin, seed):
    original = io.json_read(INPUT / f'{seed}_contract.json')
    teacher = original['source']['teacher']
    initial = original['source']['student_initial']
    history = io.json_read(INPUT / f'{seed}_history.json')
    n = 60 if seed == 42 else 8
    require(original['config'] == cfg and original['code_id'] == CODE_ID
            and original['split_id'] == checks.SPLIT_ID and original['seed'] == seed
            and original['rq1_t4_runtime']['gpu'] in ('Tesla T4', 'NVIDIA T4')
            and teacher['name'] == 'B0rec60' and teacher['sha256'] == checks.PUBLISHED_SHA_BY_BUDGET[60]
            and initial['model_digest'] == pin['initializations'][str(seed)]['model_digest']
            and [row['epoch'] for row in history] == list(range(1, n + 1))
            and io.json_read(INPUT / f'{seed}_status.json')['completed_epochs'] == n,
            f'T4 입력 불일치 {seed}')
    best = check_best(io, INPUT / f'{seed}_best.pt', original, history)
    return original, history, best


def migrate(io, original, history, best, contract, folder):
    """원본을 읽기 전용으로 두고 MPS 실행용 체크포인트에 이관 내역을 남긴다."""
    last = io.checkpoint_read(INPUT / '43_last.pt')
    execution = last['execution']
    require(last['epoch'] == 7 and last['history'] == history and last['contract'] == original
            and last['model_spec'] == STUDENT_SPEC and last['optimizer_state']['state']
            and last['model_digest'] == io.model_state_identity(last['model_state'])
            and last['best_accuracy'] == best['val_metrics']['accuracy_pct']
            and last['best_loss'] == best['val_metrics']['loss']
            and execution['runtime'] == original['rq1_t4_runtime']
            and execution['config'] == original['config'] and execution['seed'] == 43
            and execution['epochs'] == 60, 'T4 학습 이력 불일치')
    local = dict(last, contract=contract, scaler_state={},
                 execution=dict(execution, runtime=local_runtime(io), config=contract['config']))
    io.checkpoint_write(folder / 'best.pt', dict(best, contract=contract))
    io.checkpoint_write(folder / 'last.pt', local)
    io.json_write(folder / 'history.json', history)


def run(check_only):
    from phaseb.native import ROOT as frozen, config, module
    io, data, models, train = (module('cub200', m) for m in ('io', 'data', 'models', 'train'))
    files = check_files(io)
    pin = io.json_read(frozen / 'configs/readonly_inputs.json')['datasets']['cub200']
    cfg = config('cub200')
    sets, manifest = datasets(io, data, cfg, frozen, pin)
    original42, _, _ = validate_t4(io, cfg, pin, 42)
    original, history, best = validate_t4(io, cfg, pin, 43)
    ref = original['source']['teacher']
    require(original42['source']['teacher'] == ref, 'Teacher 참조 불일치')
    initial = io.checkpoint_read(INPUT / 'initial44.pt')
    initref = pin['initializations']['44']
    require(initial['model_spec'] == STUDENT_SPEC and io.identity(initial['contract']) == initref['contract_id']
            and io.model_state_identity(initial['model_state']) == initial['model_digest'] == initref['model_digest'],
            'seed 44 초기화 불일치')
    teacher, export = load_local_teacher(ref, models, io)
    require(io.model_state_identity(teacher.state_dict()) == ref['model_digest']
            and export['contract_id'] == ref['contract_id'], 'Teacher 복원 실패')
    del export
    # M1의 통합 메모리를 절약하고 CUDA 전용 혼합 정밀도를 비활성화한다.
    cfg = dict(cfg, amp=False, num_workers=0)
    runtime = local_runtime(io)
    out = BASE / 'KD_B0rec60_T4_MPS'
    plan = dict(split_id=checks.SPLIT_ID, code_id=CODE_ID, teacher=ref, runtime=runtime,
                train_devices={'42': 'T4 1-60', '43': 'T4 1-8, MPS 9-60', '44': 'MPS 1-60'},
                evaluation_device='mps', input_sha256={k: v['sha'] for k, v in files.items()})
    print('VERIFIED CUB 4794/1200/5794, Teacher B0rec60, seed 42/43/44', runtime, flush=True)
    if check_only:
        with tempfile.TemporaryDirectory(dir=BASE) as tmp:
            migrate(io, original, history, best, dict(original, config=cfg), Path(tmp))
            require(io.checkpoint_read(Path(tmp) / 'last.pt')['epoch'] == 7, '이관 검증 실패')
        return
    require(torch.backends.mps.is_available(), '로컬 GPU 접근이 필요하다.')
    require(shutil.disk_usage(BASE).free > 300_000_000, '체크포인트 저장 공간을 확인한다.')
    out.mkdir(exist_ok=True)
    if (out / 'plan.json').exists():
        require(io.json_read(out / 'plan.json') == plan, '저장된 로컬 실행 조건이 다르다.')
    else:
        io.json_write(out / 'plan.json', plan)
    results = [dict(seed=42, state='complete', contract=original42, best_path=INPUT / '42_best.pt')]
    for seed in (43, 44):
        folder = out / f'seed_{seed}'
        folder.mkdir(exist_ok=True)
        student_ref = (original['source']['student_initial'] if seed == 43 else
                       dict(initref, seed=44, kind='initial', sha256=files['initial44.pt']['sha']))
        contract = kd.contract_for(cfg, pin, seed, ref, student_ref, CODE_ID)
        contract.update(job=f'cub200/KD_B0rec60_T4_MPS/seed_{seed}', local_runtime=runtime,
                        train_devices=plan['train_devices'][str(seed)],
                        parent_last_sha256=SOURCE_SHA if seed == 43 else None)
        if not (folder / 'last.pt').exists():
            require(not (folder / 'history.json').exists(), '기존 로컬 체크포인트가 사라졌다.')
            if seed == 43:
                migrate(io, original, history, best, contract, folder)
        student = models.build_from_spec(STUDENT_SPEC)
        if seed == 44:
            student.load_state_dict(initial['model_state'], strict=True)
        print('START', seed, 'MPS', flush=True)
        rows = train.fit(student, sets['train'], sets['val'], folder, 60, seed, cfg,
                         contract, STUDENT_SPEC, teacher=teacher, device='mps')
        require(len(rows) == 60 and io.json_read(folder / 'status.json')['state'] == 'complete',
                '학습 미완료')
        check_best(io, folder / 'best.pt', contract, rows)
        results.append(dict(seed=seed, state='complete', contract=contract, best_path=folder / 'best.pt'))
        del student
    require(io.model_state_identity(teacher.state_dict()) == ref['model_digest'], 'Teacher 변경')
    del teacher
    torch.mps.empty_cache()
    if not (out / 'results').exists():
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            rows = kd.evaluate_students(results, module=module, test_set=sets['test'],
                                         test_records=manifest['test'], hard=checks.fixed_hard()['class_ids'],
                                         output_dir=tmp, device='mps', local_mixed=True)
            io.json_write(Path(tmp) / 'complete.json', dict(plan=plan, metrics=rows))
            Path(tmp).rename(out / 'results')
    print('COMPLETE', out / 'results', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if not args.check_only and (BASE / 'KD_B0rec60_T4_MPS/results/complete.json').is_file():
        print('COMPLETE', BASE / 'KD_B0rec60_T4_MPS/results')
        sys.exit(0)
    torch.set_num_threads(2)
    with workspace():
        run(args.check_only)
