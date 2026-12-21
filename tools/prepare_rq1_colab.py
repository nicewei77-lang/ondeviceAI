"""RQ1 증류에 필요한 파일을 묶고 ZIP의 SHA-256을 Colab 노트북 사본에 기록한다."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = 'notebooks/kd_B0_recovered_colab.ipynb'
PIN = 'SOURCE_ZIP_SHA256 = None'
T4_MODULE = 'experiments/cub_taylor_kd/rq1_t4.py'
FILES = (
    'experiments/drive_access.py',
    'experiments/cub_taylor_kd/__init__.py',
    'experiments/cub_taylor_kd/bootstrap.py',
    'experiments/cub_taylor_kd/b0_recovered_kd.py',
    'experiments/cub_taylor_kd/recovered_checks.py',
    'experiments/cub_taylor_kd/results.py',
    'experiments/cub_taylor_kd/runtime_manifest.json',
    'experiments/cub_taylor_kd/rq1_runner.py',
    'experiments/cub_taylor_kd/runtime/KD_OFFICIAL_FOLLOWUP_v1.zip',
    'docs/results/cub_taylor_ce_kl_from_b0/hard_classes.json',
    'docs/results/cub_taylor_ce_kl_from_b0/student_metrics.csv',
    'docs/results/cub_b0_recovered/inputs.json',
    'docs/results/cub_b0_recovered/teacher/receipts.json',
    'docs/results/cub_b0_recovered/student/metrics.csv',
    'docs/results/cub_rq1_matched_recovery/compare_rq1.py',
)


def t4_copy(notebook):
    """별도 T4 실행 사본의 GPU 선택과 출력 공유 안내를 일치시킨다."""
    doc = json.loads(notebook)
    doc['metadata']['colab']['gpuType'] = 'T4'
    if notebook.count('T4_EXPERIMENT = False') != 1:
        raise ValueError('T4_EXPERIMENT 설정을 확인한다.')
    for cell in doc['cells']:
        if cell['cell_type'] == 'code':
            cell['source'] = [line.replace('T4_EXPERIMENT = False', 'T4_EXPERIMENT = True')
                              for line in cell['source']]
            continue
        for i, line in enumerate(cell['source']):
            if line.startswith('4. ') and 'ONDEVICE_TEAM_EMAILS' in line:
                line = ('4. 내 드라이브 최상위에 새 결과 폴더 `RQ1_KD_01`을 만들고 링크가 있는 '
                        '모든 사용자에게 뷰어 권한을 준다. 가중치와 체크포인트도 이 권한을 상속한다. '
                        '마운트와 인증에 같은 계정을 쓴다.\n')
            cell['source'][i] = (line.replace('CUB RQ1 |', 'CUB RQ1 | T4 보조 실험 |')
                .replace('새 Colab L4', '새 Colab T4')
                .replace('기존 15회 결과와 비교한다.', '기존 L4 결과 15회와 비교한다. GPU 차이의 영향이 포함될 수 있다.')
                .replace('kd_RQ1_colab.ipynb', 'kd_RQ1_T4_colab.ipynb')
                .replace('rq1_source.zip', 'rq1_t4_source.zip')
                .replace('80 단독 재현에는 `(80,)`과 별도 출력 폴더를 사용한다.', '80 단독 재현은 L4 사본을 사용한다.')
                .replace('`comparison/`', '`comparison_T4/`'))
    return json.dumps(doc, ensure_ascii=False, indent=1) + '\n'


def prepare(root=ROOT, *, t4=False):
    """허용된 파일만 같은 순서와 시각으로 묶고 두 출력 파일의 경로를 반환한다."""
    root = Path(root).resolve()
    notebook = (root / NOTEBOOK).read_text(encoding='utf-8')
    lines = [line for cell in json.loads(notebook)['cells'] if cell['cell_type'] == 'code'
             for line in ''.join(cell['source']).splitlines()]
    if lines.count(PIN) != 1 or notebook.count(PIN) != 1:
        raise ValueError('노트북 코드 셀에 SOURCE_ZIP_SHA256 설정이 정확히 하나 있어야 한다.')

    names = list(FILES)
    if t4:
        names.append(T4_MODULE)
        notebook = t4_copy(notebook)
    if (root / 'experiments/__init__.py').is_file():
        names.append('experiments/__init__.py')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for name in sorted(names):
            path = root / name
            if path.resolve() != path:
                raise ValueError(f'묶을 파일의 경로에 심볼릭 링크가 있다. {name}')
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            archive.writestr(info, path.read_bytes())

    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    output = root / 'outputs/rq1_colab'
    output.mkdir(parents=True, exist_ok=True)
    source = output / ('rq1_t4_source.zip' if t4 else 'rq1_source.zip')
    colab = output / ('kd_RQ1_T4_colab.ipynb' if t4 else 'kd_RQ1_colab.ipynb')
    source.write_bytes(data)
    colab.write_text(notebook.replace(PIN, f'SOURCE_ZIP_SHA256 = {digest!r}'), encoding='utf-8')
    return source, colab


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--t4', action='store_true', help='링크 뷰어 공유 폴더용 T4 보조 실험 사본을 만든다.')
    for path in prepare(t4=parser.parse_args().t4):
        print(path)
