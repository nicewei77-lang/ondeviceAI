"""B0-recovered Teacher로 기존 KD와 같은 Native Student 학습과 Test 평가를 수행한다.

kd_runner와 같은 Native `train.fit`, seed별 원래 Student 초기화, Native cfg와 contract 형식을
사용하고 Teacher만 B0-recovered best로 바꾼다. 작업 폴더를 마운트된 Drive에 두므로
Native fit이 epoch마다 쓰는 last.pt와 best.pt가 곧 Drive 체크포인트이며 재실행하면 이어서 학습한다.

이 모듈은 `load_runtime('kd')`로 KD 동결 ZIP을 연결한 커널에서 import한다.
"""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

from .recovered_checks import RECOVERY_SEGMENTS, teacher_name
from .results import STUDENT_FIELDS, upsert_metrics

SEEDS = (42, 43, 44)
FROZEN_STUDENT = (60, 16, 64, 4., .5, .0003, .0001)


def native_setup(strict_runtime=True):
    """Native cfg를 읽고 고정 Student recipe를 확인한다. strict이면 기존 KD처럼 runtime을 검증한다."""
    from phaseb.native import ROOT, config, module
    from lightio.identity import read
    cfg = config('cub200')
    from b1kd.runtime import current_training_runtime, validate_runtime_match
    pin = read(ROOT / 'configs/readonly_inputs.json')['datasets']['cub200']
    observed = current_training_runtime()
    mismatch = {k: (pin['baseline_execution_runtime'][k], observed[k])
                for k in observed if observed[k] != pin['baseline_execution_runtime'].get(k)}
    if strict_runtime is not True:
        raise ValueError('B0 회복 KD에는 고정 L4 환경이 필요하다.')
    validate_runtime_match(pin['baseline_execution_runtime'], observed)
    keys = ('student_epochs', 'batch_size', 'effective_batch_size', 'temperature', 'kd_alpha',
            'student_lr', 'student_weight_decay')
    if tuple(cfg[k] for k in keys) != FROZEN_STUDENT:
        raise ValueError('고정 Native Student recipe가 다르다.')
    return cfg, pin, module, mismatch


def load_teacher(path, expected_sha256, models, native_io):
    """B0-recovered best.pth를 SHA, 원래 폭, tensor digest로 확인하고 복원한다."""
    return load_teacher_bytes(Path(path).read_bytes(), expected_sha256, models, native_io)


def load_teacher_bytes(raw, expected_sha256, models, native_io):
    """디스크 캐시와 Drive에서 읽은 가중치에 같은 검증 절차를 적용한다."""
    import torch
    from lightio.github_source import restore_export
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('B0-recovered best.pth SHA-256이 다르다.')
    value = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    spec = value['pruning_spec']
    if spec.get('target_percent') != 0 or any(b['hidden'] != b['original_hidden'] for b in spec['blocks']):
        raise ValueError('채널 제거가 없는 B0-recovered export가 아니다.')
    model_spec = value['config']['source_B0']['model_spec']
    model = restore_export(value, lambda: models.build_from_spec(model_spec), native_io)
    return model.eval(), value


def contract_for(cfg, pin, seed, teacher_ref, initial_ref, code_id):
    """kd_runner의 Student contract와 같은 구조로 Teacher 참조만 B0-recovered로 둔다."""
    name = teacher_ref['name']
    if name not in {teacher_name(b) for b in RECOVERY_SEGMENTS}:
        raise ValueError('B0 회복 Teacher의 이름을 확인한다.')
    extra = {}
    if 'rq1_t4_runtime' in pin:
        if name == 'B0rec' or pin['rq1_t4_runtime']['gpu'] not in ('Tesla T4', 'NVIDIA T4'):
            raise ValueError('T4 보조 실험은 B0rec40과 B0rec60만 지원한다.')
        name += '_T4'
        extra['rq1_t4_runtime'] = pin['rq1_t4_runtime']
    return {'schema_version': 1, 'config': cfg, 'split_id': pin['split_id'],
            'job': f'cub200/student_KD_GitB0_{name}/seed_{seed}', 'seed': seed,
            'source': {'teacher': teacher_ref, 'student_initial': initial_ref}, 'code_id': code_id,
            **extra}


def validation_best(history):
    return min(history, key=lambda h: (-h['val_accuracy_pct'], h['val_loss'], h['epoch']))


def train_seed(*, seed, teacher, teacher_ref, cfg, pin, module, sets, code_id, drive_root,
               strict_runtime=True, stop_after_epoch=None, device='cuda'):
    """한 seed를 60 epoch 학습하고 완료 여부와 선택 epoch를 돌려준다."""
    if strict_runtime is not True or seed not in SEEDS:
        raise ValueError('고정 runtime과 지정 seed만 사용한다.')
    if 'rq1_t4_runtime' in pin:
        from .rq1_t4 import native_saved, verify_training_complete
    else:
        from lightio.followup_common import native_saved
        from phaseb.pipeline import verify_training_complete
    native_io, train = module('cub200', 'io'), module('cub200', 'train')
    model, initial, initial_ref = native_saved('cub200', 'initial', seed)
    spec = initial['model_spec']
    del initial
    contract = contract_for(cfg, pin, seed, teacher_ref, initial_ref, code_id)
    work = Path(drive_root) / f'seed_{seed}'
    digest = native_io.model_state_identity(teacher.state_dict())
    if digest != teacher_ref['model_digest']:
        raise ValueError('선택한 Teacher와 메모리에 있는 모델이 다르다.')
    rows = train.fit(model, sets['train'], sets['val'], work, 60, seed, cfg, contract, spec,
                     teacher=teacher, stop_after_epoch=stop_after_epoch, device=device)
    if native_io.model_state_identity(teacher.state_dict()) != digest:
        raise ValueError('KD Teacher가 바뀌었다.')
    if len(rows) != 60:
        return {'seed': seed, 'state': 'paused', 'completed_epochs': len(rows)}
    best = verify_training_complete(work, 60, contract, spec)
    return {'seed': seed, 'state': 'complete', 'selected_epoch_1based': best['epoch'] + 1,
            'best_path': str(work / 'best.pt'), 'contract': contract}


def evaluate_students(results, *, module, test_set, test_records, hard, output_dir, device='cuda',
                      local_mixed=False):
    """Validation으로 고른 best.pt만 Test에서 평가하고 기존 Student CSV 형식으로 저장한다."""
    if tuple(r['seed'] for r in results) != SEEDS:
        raise ValueError('세 seed를 순서대로 평가해야 한다.')
    teacher_ref = results[0]['contract']['source']['teacher']
    t4 = results[0]['contract'].get('rq1_t4_runtime')
    name = teacher_ref['name']
    if (name not in {teacher_name(b) for b in RECOVERY_SEGMENTS}
            or any(r['state'] != 'complete' or r['contract']['seed'] != r['seed']
                   or r['contract']['source']['teacher'] != teacher_ref for r in results)):
        raise ValueError('한 Teacher의 완료된 Student 결과만 평가할 수 있다.')
    contracts = [r['contract'] for r in results]
    if local_mixed:
        if (name != 'B0rec60' or device != 'mps' or not t4 or t4.get('gpu') not in ('Tesla T4', 'NVIDIA T4')
                or 'local_runtime' in contracts[0]
                or any('rq1_t4_runtime' in c or c.get('local_runtime', {}).get('device_type') != 'mps'
                       for c in contracts[1:])
                or contracts[1]['local_runtime'] != contracts[2]['local_runtime']
                or [c.get('train_devices') for c in contracts[1:]] != ['T4 1-8, MPS 9-60', 'MPS 1-60']):
            raise ValueError('B0rec60 로컬 보조 실험의 실행 환경이 다르다.')
        name += '_T4_MPS'
    elif any(c.get('rq1_t4_runtime') != t4 or 'local_runtime' in c for c in contracts):
        raise ValueError('서로 다른 실행 환경의 결과를 합칠 수 없다.')
    elif t4 is not None:
        name += '_T4'
    import torch
    from torch.nn import functional as F
    native_io, train, models, metrics = (module('cub200', n) for n in ('io', 'train', 'models', 'metrics'))
    output_dir = Path(output_dir)
    (output_dir / 'predictions').mkdir(parents=True, exist_ok=True)
    rows = []
    for result in results:
        value = native_io.checkpoint_read(result['best_path'])
        if value['contract'] != result['contract'] or native_io.model_state_identity(value['model_state']) != value['model_digest']:
            raise ValueError('Student best.pt 계약이나 digest가 다르다.')
        model = models.build_from_spec(value['model_spec'])
        model.load_state_dict(value['model_state'], strict=True)
        logits, labels, ids = train.predict(model.to(device).eval(), test_set, 16, 0, device)
        if ids != [r['image_id'] for r in test_records] or labels.tolist() != [r['label'] for r in test_records]:
            raise ValueError('Test image_id 순서나 label이 공유 split와 다르다.')
        stats = metrics.classification_metrics(logits, labels, 200, hard)
        supported = [a for a in stats['per_class_accuracy_pct'] if a is not None]
        mask = torch.tensor([int(y) in hard for y in labels])
        losses = F.cross_entropy(logits.double(), labels, reduction='none').tolist()
        seed = result['seed']
        with (output_dir / 'predictions' / f'student_{name}_{seed}.csv').open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['image_id', 'label', 'prediction', 'correct', 'is_hard', 'CE'])
            for iid, y, pred, loss in zip(ids, labels.tolist(), logits.argmax(1).tolist(), losses):
                writer.writerow([iid, y, pred, int(y == pred), int(y in hard), loss])
        rows.append({'condition': f'KD_{name}', 'seed': seed, 'selected_epoch_1based': value['epoch'] + 1,
                     'num_samples': stats['num_samples'], 'accuracy_pct': stats['accuracy_pct'],
                     'macro_accuracy_pct': sum(supported) / len(supported), 'loss': stats['loss'],
                     'hard_samples': stats['hard_samples'], 'hard_accuracy_pct': stats['hard_accuracy_pct'],
                     'hard_macro_accuracy_pct': stats['hard_macro_accuracy_pct'],
                     'hard_ce': float(F.cross_entropy(logits[mask].double(), labels[mask])),
                     'evaluation_batch_size': 16})
        del model
    upsert_metrics(output_dir / 'student_metrics.csv', rows, STUDENT_FIELDS)
    return rows
