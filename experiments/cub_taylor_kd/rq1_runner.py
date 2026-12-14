"""B0 회복 구간별로 Student를 학습하고 검증 최적 모델의 평가 결과를 분리해 보관한다."""

import hashlib
import json
from pathlib import Path
import tempfile

from . import b0_recovered_kd as kd
from . import recovered_checks as checks


def output_dirs(root, budgets, *, t4=False):
    """기존 80 단독 실행의 폴더 구조를 유지하고 RQ1은 구간별로 분리한다."""
    root = Path(root)
    names = [checks.teacher_name(b) for b in budgets]
    if not names or len(set(names)) != len(names) or (80 in budgets and len(names) != 1):
        raise ValueError('40, 60을 중복 없이 선택하거나 80을 단독으로 선택한다.')
    if t4 and 80 in budgets:
        raise ValueError('80 구간 재현은 기존 L4 환경을 사용한다.')
    suffix = '_T4' if t4 else ''
    return {b: root if b == 80 else root / f'KD_{name}{suffix}' for b, name in zip(budgets, names)}


def _receipt(folder, teacher, contracts):
    """완료한 실험의 입력과 Test 산출물을 재개 시 다시 확인한다."""
    suffix = '_T4' if 'rq1_t4_runtime' in contracts[0] else ''
    files = ['student_metrics.csv'] + [
        f"predictions/student_{teacher['name']}{suffix}_{seed}.csv" for seed in kd.SEEDS]
    return {'teacher': teacher, 'contracts_sha256': checks.identity(contracts),
            'files': {file: hashlib.sha256((folder / file).read_bytes()).hexdigest()
                      for file in files}}


def _resume_state(folder, teacher, contracts):
    if not folder.exists() or not any(folder.iterdir()):
        return 'new'
    result = folder / 'results'
    started = False
    for seed, expected in zip(kd.SEEDS, contracts):
        work = folder / f'seed_{seed}'
        if not result.exists() and (not work.exists() or not any(work.iterdir())):
            continue
        if json.loads((work / 'contract.json').read_bytes()) != expected:
            raise ValueError(f'{work}의 Teacher, Student 초기화 또는 학습 조건이 다르다.')
        started = True
        if not (work / 'last.pt').is_file() and not result.exists():
            # 첫 epoch 저장 전에 중단된 경우에만 같은 초기 가중치부터 다시 시작한다.
            status = json.loads((work / 'status.json').read_bytes())
            if (status['completed_epochs'] != 0 or status['state'] not in ('running', 'interrupted', 'failed')
                    or (work / 'best.pt').exists() or (work / 'history.json').exists()):
                raise ValueError(f'{work}의 학습 재개용 last.pt가 없다.')
    if result.exists():
        receipt = json.loads((result / 'complete.json').read_bytes())
        if receipt != _receipt(result, teacher, contracts):
            raise ValueError(f'{folder}의 완료 기록과 평가 파일이 다르다.')
        return 'complete'
    if not started:
        raise ValueError(f'{folder}의 중단된 학습을 확인할 수 없다.')
    return 'resume'


def run(*, teachers, initials, root, cfg, pin, module, sets, code_id, source_id,
        load_test, resume=False, stop_after_epoch=None):
    """모든 구간을 먼저 점검하고 중단된 seed가 있으면 다음 구간으로 넘어가지 않는다."""
    root = Path(root)
    folders = output_dirs(root, tuple(teachers), t4='rq1_t4_runtime' in pin)
    if not resume:
        checks.check_output(root, resume=False, kind='kd')
    if stop_after_epoch is not None and (
            type(stop_after_epoch) is not int or not 1 <= stop_after_epoch < 60 or resume):
        raise ValueError('계획 중단은 새 실행의 1~59 epoch에서만 가능하다. 재개 시 None을 사용한다.')
    plan = {'budgets': list(folders), 'source_id': source_id, 'code_id': code_id,
            'split_id': pin['split_id'], 'seeds': list(kd.SEEDS)}
    if 'rq1_t4_runtime' in pin:
        plan['rq1_t4_runtime'] = pin['rq1_t4_runtime']
    record = root / 'rq1_run.json'
    if resume and 80 not in folders:
        if not record.is_file() or json.loads(record.read_bytes()) != plan:
            raise ValueError('이전 실행과 코드, 분할 또는 구간 목록이 다르다.')
    states = {}
    for budget, folder in folders.items():
        _, ref = teachers[budget]
        if ref['name'] != checks.teacher_name(budget):
            raise ValueError('Teacher와 선택한 회복 구간이 다르다.')
        contracts = [kd.contract_for(cfg, pin, s, ref, initials[s], code_id) for s in kd.SEEDS]
        states[budget] = _resume_state(folder, ref, contracts)
    if resume and 80 in folders and states[80] == 'new':
        raise ValueError('재개할 기록이 없다. 실행 폴더를 확인한다.')
    if not resume and 80 not in folders:
        with record.open('x', encoding='utf-8') as stream:
            json.dump(plan, stream, indent=2)

    test_data = None
    for budget, folder in folders.items():
        teacher, ref = teachers[budget]
        print(ref['name'], states[budget], folder, flush=True)
        if states[budget] == 'complete':
            continue
        folder.mkdir(exist_ok=True)
        results = []
        for seed in kd.SEEDS:
            row = kd.train_seed(seed=seed, teacher=teacher, teacher_ref=ref, cfg=cfg, pin=pin,
                                module=module, sets=sets, code_id=code_id, drive_root=folder,
                                stop_after_epoch=stop_after_epoch)
            print(ref['name'], seed, row['state'], row.get('selected_epoch_1based'), flush=True)
            if row['state'] != 'complete':
                return False
            results.append(row)
        if load_test is None:
            continue
        if test_data is None:
            test_data = load_test()
        test_set, records = test_data
        # Test 평가 도중 중단되어도 완료된 결과와 섞이지 않도록 별도 경로에 쓴다.
        with tempfile.TemporaryDirectory(dir=folder, prefix='.evaluating-') as tmp:
            stage = Path(tmp)
            rows = kd.evaluate_students(results, module=module, test_set=test_set, test_records=records,
                                        hard=checks.fixed_hard()['class_ids'], output_dir=stage)
            receipt = _receipt(stage, ref, [r['contract'] for r in results])
            (stage / 'complete.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
            stage.rename(folder / 'results')
        for row in rows:
            print(row['condition'], row['seed'], 'Test OA', row['accuracy_pct'],
                  'Hard OA', row['hard_accuracy_pct'])
    return load_test is not None
