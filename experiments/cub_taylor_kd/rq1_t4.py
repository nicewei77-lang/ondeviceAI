"""동결된 CUB 학습 코드를 사용하고 RQ1 T4 실행의 실제 GPU와 완료 상태를 검증한다."""

import json
import math
from pathlib import Path
import subprocess
import sys

from . import b0_recovered_kd as kd
from .recovered_checks import SPLIT_ID, identity


STUDENT_SPEC = dict(schema_version=1, kind='student', architecture='mobilenet_v3_large',
                    num_classes=200, width_mult=1.0, dropout=0.2, test_fixture=False)


def _t4_pin(cfg, pin, observed):
    baseline = pin['baseline_execution_runtime']
    if (baseline['gpu'] != 'NVIDIA L4' or observed.get('gpu') not in ('Tesla T4', 'NVIDIA T4')
            or observed != {**baseline, 'gpu': observed['gpu']}):
        raise ValueError('RQ1 T4는 CUDA T4에서 GPU만 다르고 나머지 환경은 기존 L4와 같아야 한다.')
    if identity(cfg) != pin['native_config_id'] or pin['split_id'] != SPLIT_ID:
        raise ValueError('동결 CUB 학습 설정 또는 분할이 다르다.')
    return {**pin, 'rq1_t4_runtime': observed}


def setup():
    """동결 L4 기록과 현재 CUDA 환경을 각각 확인하고 T4 실행 정보를 별도로 보관한다."""
    from phaseb.native import ROOT, config, module
    cfg = config('cub200')
    from b1kd.runtime import current_training_runtime, validate_baseline_runtime
    pin = json.loads((ROOT / 'configs/readonly_inputs.json').read_bytes())['datasets']['cub200']
    baseline = validate_baseline_runtime(pin['baseline_execution_runtime'])
    observed = current_training_runtime()
    pin = _t4_pin(cfg, pin, observed)
    return cfg, pin, module, {'gpu': (baseline['gpu'], observed['gpu'])}


def ensure_dataset(dataset, inputs, local_root, existing_root=None, test=False):
    """원본 압축 파일과 전체 이미지를 검사하고 동결 분할의 데이터셋을 구성한다."""
    local = Path(local_root).resolve()
    if (dataset != 'cub200' or not local.is_relative_to('/content')
            or local.is_relative_to('/content/drive')):
        raise ValueError('RQ1 T4는 /content 아래 로컬 캐시에 CUB만 준비한다.')
    _, pin, _, _ = setup()
    from phaseb.native import ROOT
    from phaseb.pipeline import context
    cmd = [sys.executable, '-B', '-u', str(ROOT / 'vendor/native_parent/tools/prepare_data.py'),
           '--dataset', dataset, '--inputs', str(inputs), '--cache-root', str(local / 'raw'),
           '--work-dir', str(local / 'preflight'), '--native-results', pin['native_results']]
    if existing_root:
        cmd += ['--data-root', str(existing_root)]
    subprocess.run(cmd, check=True, cwd=ROOT)
    receipt = json.loads((local / 'preflight/data/cub200/B1_DATA_RECEIPT.json').read_bytes())
    if (receipt['split_id'] != SPLIT_ID or not receipt['full_image_preflight_complete']
            or not receipt['exact_native_manifest_parity']):
        raise ValueError('CUB 이미지 또는 분할 검증에 실패했다.')
    _, manifest, sets = context(dataset, {}, {dataset: receipt['data_root']}, test=test)
    return sets, receipt, manifest


def native_saved(dataset, kind, seed):
    """동결 실행 코드로 seed별 원본 바이트, 계약과 모델 해시를 검증해 초기화한다."""
    if dataset != 'cub200' or kind != 'initial' or type(seed) is not int or seed not in kd.SEEDS:
        raise ValueError('CUB Student의 seed 42, 43, 44 초기화만 허용한다.')
    _, pin, _, _ = setup()
    from phaseb.native import ROOT
    from phaseb.pipeline import initial_student
    source = json.loads((ROOT / 'followup_iterative_v2/assets/source_pins.json').read_bytes())
    model, spec = initial_student(dataset, seed, {'source_pins': source})
    if spec != STUDENT_SPEC:
        raise ValueError('동결 Student 구조가 다르다.')
    sha = source['datasets'][dataset]['initializations'][str(seed)]['raw_sha256']
    ref = dict(pin['initializations'][str(seed)], sha256=sha, seed=seed, kind=kind)
    return model, {'model_spec': spec}, ref


def _verify_records(io, folder, contract, spec):
    """학습 기록, 검증 최적 모델, 재개 상태와 실행 환경의 일치 여부를 확인한다."""
    status = io.json_read(folder / 'status.json')
    if (status['state'] != 'complete' or status['completed_epochs'] != 60
            or status['planned_epochs'] != 60 or status['device'] != 'cuda'):
        raise ValueError('T4 Student 학습이 60 epoch 완료되지 않았다.')
    history = io.json_read(folder / 'history.json')
    best = io.checkpoint_read(folder / 'best.pt')
    last = io.checkpoint_read(folder / 'last.pt')
    if (io.json_read(folder / 'contract.json') != contract or last['epoch'] != 59
            or last['history'] != history or [h['epoch'] for h in history] != list(range(1, 61))
            or any(not math.isfinite(h[k]) for h in history
                   for k in ('train_loss', 'val_loss', 'val_accuracy_pct'))):
        raise ValueError('T4 학습 계약 또는 epoch 기록이 다르다.')
    for saved in (best, last):
        if (saved['contract'] != contract or saved['model_spec'] != spec
                or io.model_state_identity(saved['model_state']) != saved['model_digest']):
            raise ValueError('T4 체크포인트 계약, 모델 구조 또는 가중치가 다르다.')
    chosen = kd.validation_best(history)
    metrics = {'accuracy_pct': chosen['val_accuracy_pct'], 'loss': chosen['val_loss']}
    if (best['epoch'] != chosen['epoch'] - 1 or best['val_metrics'] != metrics
            or last['best_accuracy'] != metrics['accuracy_pct'] or last['best_loss'] != metrics['loss']):
        raise ValueError('검증 기준으로 선택한 Student가 다르다.')
    wanted = dict(epochs=60, seed=contract['seed'], config=contract['config'], model_spec=spec,
                  max_batches=None, backbone_lr=None, head_lr=None, head_warmup_epochs=0,
                  runtime=contract['rq1_t4_runtime'])
    if (last['execution'] != wanted or not last.get('rng_state') or not last.get('scaler_state')
            or not last.get('optimizer_state', {}).get('state')):
        raise ValueError('T4 실행 환경 또는 학습 재개 상태가 다르다.')
    return best


def verify_training_complete(folder, epochs, expected_contract, expected_spec=None):
    """실측한 T4 환경과 일치하는 학습 계약의 완료 결과만 반환한다."""
    cfg, pin, module, _ = setup()
    if (epochs != 60 or expected_contract.get('rq1_t4_runtime') != pin['rq1_t4_runtime']
            or expected_contract['config'] != cfg or expected_contract['split_id'] != SPLIT_ID
            or expected_contract['seed'] not in kd.SEEDS
            or (expected_spec is not None and expected_spec != STUDENT_SPEC)):
        raise ValueError('RQ1 T4 학습 조건이 다르다.')
    return _verify_records(module('cub200', 'io'), Path(folder), expected_contract, STUDENT_SPEC)
