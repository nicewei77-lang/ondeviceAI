"""B0 회복 실험의 공통 입력, 검증 결과와 단계별 완료 기록을 확인한다."""

import hashlib
import json
import math
from pathlib import Path

B0_SHA = '3ceffe27b7d41a711937961e117a28d95b2d5611be4dc473969155b78620f207'
B0_ID = '1xwR2mviCdrSYJ-n2eZuFbd14reVcXuiq'
B0_DIGEST = '7648ceddc2141ad260a12d538529eb288209676015a983e93bbd1d71827ae4a1'
SPLIT_ID = '1292a6044619289af8f27b729d6fa20e7afbe8f6a382c359638c14d6caba28c9'
VAL_PAIRS = '072168ef095642e15393755b2b8cbac80b7f4a412e065c892edc03c7faf9836d'
VAL_IDS = 'dec10395bdbca3256ad86baa795e52f2e681bd320329b0fdbd1f22967feb4ac6'
HARD_REF = '6b9a63493261773639308ebf9b61dacd3aaecd4eec2bca76e47e7d0170cdab40'
PUBLISHED_SHA = '12c37140a90c91660519a884308fb6e5b8d7624b60de16192f04881f539f9841'
PUBLISHED_SHA_BY_BUDGET = {
    40: 'b24f2ada6ed4bd4f281e671330b6a56eaeedc76528942b1907d6b4b898c1ef37',
    60: '53975e4485cdf05cc5c1ab9af650080eac57f21296d896cea509630bc03f9e80',
    80: PUBLISHED_SHA,
}
# 누적 회복 epoch를 완료 기록의 구간 키, 시작 전 학습량, 저장 폴더에 대응한다.
RECOVERY_SEGMENTS = {
    40: ('30', 0, 'epochs_01_40'),
    60: ('50', 40, 'epochs_41_60'),
    80: ('70', 60, 'epochs_61_80'),
}
TEACHER_CODE = '81aefa8e76aa6e245c427745c532d0545ebd072d14669da21e0a057cdcde5a7d'
TEACHER_PROTOCOL = '18fb47ba80693c4dfc2588cb5da6e12fb7216496349c30af06cea977b5408903'
KNOWN_CE = 0.7330471684479227


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def fixed_hard():
    path = Path(__file__).resolve().parents[2] / 'docs/results/cub_taylor_ce_kl_from_b0/hard_classes.json'
    reference = json.loads(path.read_bytes())
    if identity(reference) != HARD_REF:
        raise ValueError('저장소의 고정 Hard40 기준이 변경됐다.')
    return reference


def verify_hard(hard):
    reference = fixed_hard()
    for field in ('class_ids', 'selection_order'):
        if hard[field] != reference[field]:
            raise ValueError(f'Hard40 {field} 불일치')


def validation_decision(*, correct, loss, pairs, hard, source, split_id, batch,
                        fp32_eval, allow_known_1001, audit_path):
    """기본 1000건과 재현된 단일 예외를 구분하고 거부한 관측도 남긴다."""
    ref = fixed_hard()
    checks = {
        'source': (source['file_id'] == B0_ID and source['sha256'] == B0_SHA
                   and source['bytes'] == 351205675 and source['model_digest'] == B0_DIGEST),
        'split': split_id == SPLIT_ID and len(pairs) == 1200 and identity(pairs) == VAL_PAIRS,
        'eval': batch == 8 and fp32_eval is True,
        'ce': math.isclose(loss, .7331, abs_tol=.0005, rel_tol=0),
        'hard_ids': hard['class_ids'] == ref['class_ids'],
        'hard_order': hard['selection_order'] == ref['selection_order'],
    }
    known = correct == 1001 and math.isclose(loss, KNOWN_CE, abs_tol=1e-7, rel_tol=0)
    accepted = all(checks.values()) and (correct == 1000 or (allow_known_1001 is True and known))
    audit = dict(correct=correct, samples=len(pairs), ce=loss if math.isfinite(loss) else str(loss),
                 expected_correct=1000, expected_ce=.7331, ce_atol=.0005,
                 known_1001_ce=KNOWN_CE, known_1001_atol=1e-7,
                 allow_known_1001=allow_known_1001, accepted=accepted,
                 exception_used=accepted and correct == 1001, checks=checks,
                 sha256=source['sha256'], split_id=split_id, ordered_id_label_digest=identity(pairs),
                 batch=batch, fp32_eval=fp32_eval, hard_ids=hard['class_ids'],
                 selection_order=hard['selection_order'])
    audit_path = Path(audit_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding='utf-8')
    print('B0 Validation', correct, '/', len(pairs), 'CE', loss, checks,
          'accepted', accepted, 'exception_used', audit['exception_used'], audit_path)
    if not accepted:
        raise ValueError('B0 검증 실패. 기록을 확인한다. 1001건 예외는 지정 CE와 모든 검사 통과 후 명시적으로만 허용한다.')
    return audit


def teacher_name(budget):
    """누적 회복 예산을 확인하고 기존 증류 작업과 호환되는 Teacher 이름을 반환한다."""
    if type(budget) is not int or budget not in RECOVERY_SEGMENTS:
        raise ValueError('Teacher 누적 회복 예산은 정수 40, 60, 80 중 하나여야 한다.')
    return 'B0rec' if budget == 80 else f'B0rec{budget}'


def teacher_selection(report, *, published=True, budget=80):
    """세 구간 전체의 연결을 검증하고 요청한 회복 예산에 해당하는 best.pth를 선택한다."""
    name = teacher_name(budget)
    if (report['state'] != 'complete' or report['new_Teacher_epochs'] != 80
            or report['channel_removal_percent'] != 0 or report['B0']['sha256'] != B0_SHA
            or report['B0']['model_digest'] != B0_DIGEST or report['B0']['file_id'] != B0_ID
            or report['B0']['evaluation_batch_size'] != 8
            or report['B0']['validation_ID_identity'] != VAL_IDS
            or report['B0']['hard_identity'] != report['hard_set_id']
            or report['B0']['training_batch_size'] != 16 or report['B0']['effective_training_batch'] != 64
            or identity(report['hard_set']) != report['hard_set_id']
            or report['hard_set']['baseline_sha256'] != B0_SHA
            or set(report['targets']) != {'30', '50', '70'}):
        raise ValueError('Teacher 완료 기록, B0 또는 Hard 집합이 다르다.')
    verify_hard(report['hard_set'])
    previous = None
    for end, (key, offset, folder) in RECOVERY_SEGMENTS.items():
        length = end - offset
        segment = report['targets'][key]
        recipe = segment['recipe']
        receipt = segment['checkpoint_receipt']
        selected = segment['selected_validation']
        active = receipt['remote_commit']['active']
        if (segment['state'] != 'complete' or segment['folder'] != folder
                or segment['channel_removal_percent'] != 0 or segment['new_Teacher_epochs'] != length
                or recipe['budget'] != length or recipe['stream_offset'] != offset
                or recipe['target_percent'] != int(key) or recipe['channel_removal_percent'] != 0
                or recipe['fixture'] or recipe['code_id'] != TEACHER_CODE
                or recipe['protocol_id'] != TEACHER_PROTOCOL or recipe['importance_method'] != 'none'
                or recipe['seed'] != 20261013 or recipe['kd_weight'] != .5 or recipe['temperature'] != 4
                or identity(recipe) != segment['experiment_id'] or identity(segment['source']) != recipe['source_id']
                or receipt['state'] != 'complete' or receipt['contract_id'] != segment['experiment_id']
                or receipt['operational_contract_id'] != segment['operational_id']
                or active['contract_id'] != segment['experiment_id'] or active['fixture']
                or receipt['latest_completed_epoch'] != length or receipt['remote_durable_epoch'] != length
                or active['next_epoch'] != length or active['best']['epoch'] != selected['epoch']
                or active['best']['accuracy_pct'] != selected['val_accuracy_pct']
                or active['best']['loss'] != selected['val_loss']
                or active['best']['sha256'] != receipt['selected_teacher']['sha256']
                or selected['input_stream_epoch'] != offset + selected['epoch'] or not selected['eligible']
                or segment['last_validation']['input_stream_epoch'] != end - 1
                or not length * 3 // 4 <= selected['epoch'] < length
                or selected['parameters'] != 87771464 or not selected['finite_validation_logits']):
            raise ValueError(f'Teacher 구간 {key}의 완료 여부 또는 선정 정보가 다르다.')
        if previous is None:
            if segment['source']['reference']['sha256'] != B0_SHA:
                raise ValueError('첫 구간의 B0가 다르다.')
        elif segment['source']['reference'] != previous:
            raise ValueError('이전 구간의 마지막 모델과 연결되지 않는다.')
        previous = segment['last_model']
    selected_key, _, _ = RECOVERY_SEGMENTS[budget]
    segment = report['targets'][selected_key]
    ref, = [r for r in segment['GitHub_export_refs'] if r['file'] == 'best.pth']
    if (ref['fixture'] or ref['bytes'] <= 0 or len(ref['sha256']) != 64
            or (published and ref['sha256'] != PUBLISHED_SHA_BY_BUDGET[budget])):
        raise ValueError(f'{name} Teacher 가중치 참조가 다르다.')
    return ref, segment


def load_recovered(root, models, native_io, *, published=True, budget=80):
    """검증한 한 개의 바이트 사본으로 같은 Teacher를 KD와 로짓 추출에 사용한다."""
    from .b0_recovered_kd import load_teacher
    root = Path(root)
    report = json.loads((root / 'COMPLETE.json').read_bytes())
    ref, segment = teacher_selection(report, published=published, budget=budget)
    path = root / segment['folder'] / 'best.pth'
    if path.stat().st_size != ref['bytes']:
        raise ValueError('best.pth 크기 불일치')
    model, value = load_teacher(path, ref['sha256'], models, native_io)
    source = report['B0']
    best = segment['checkpoint_receipt']['remote_commit']['active']['best']
    if (value['contract_id'] != segment['experiment_id'] or value['model_digest'] != best['model_digest']
            or value['pruning_spec']['schema'] != 'original_index_layout.v1'
            or value['pruning_spec']['method'] != 'none_channel_removal_disabled'
            or value['validation_accuracy'] != best['accuracy_pct'] / 100
            or value['validation_loss'] != best['loss']
            or value['epoch'] != segment['recipe']['stream_offset'] + best['epoch'] + 1
            or value['num_classes'] != 200
            or value['config']['source_B0'] != source
            or value['config']['pruning_recovery_recipe'] != segment['recipe']
            or value['class_names'] != dict(enumerate(source['class_names']))
            or value['class_names_ordered'] != source['class_names'] or len(source['class_names']) != 200
            or len(value['pruning_spec']['blocks']) != 36
            or sum(p.numel() for p in model.parameters()) != 87771464):
        raise ValueError('선정된 Teacher의 구간, 클래스, 구조 또는 digest 불일치')
    return model, {'name': teacher_name(budget), 'file': f'{root.name}/{path.parent.name}/best.pth',
                   'sha256': ref['sha256'], 'model_digest': value['model_digest'],
                   'contract_id': value['contract_id']}


def check_output(path, *, resume, kind):
    """실험마다 새로운 폴더를 쓰고 재개할 때만 기존 진행 기록을 사용한다."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError('내 드라이브에 팀원별 공유를 완료한 출력 폴더를 먼저 만든다.')
    if not resume:
        if any(path.iterdir()):
            raise FileExistsError('새 실행은 비어 있는 별도 폴더가 필요하다.')
        return
    if kind == 'teacher':
        if (path / 'COMPLETE.json').exists() or not (path / 'epochs_01_40/OWNER.json').is_file():
            raise ValueError('중단된 Teacher 실행 폴더만 재개할 수 있다.')
    elif kind == 'kd':
        if (path / 'results/student_metrics.csv').exists():
            raise ValueError('이미 Test 결과가 있는 KD 폴더는 보존한다.')
        if not any(path.glob('seed_*/last.pt')):
            raise ValueError('재개할 Student last.pt가 없다.')
        for seed in (42, 43, 44):
            folder = path / f'seed_{seed}'
            if folder.exists() and not (folder / 'last.pt').is_file():
                raise ValueError(f'seed {seed} 폴더에 재개 파일이 없다.')
    else:
        raise ValueError('지원하지 않는 재개 경로다.')
