# CUB RQ3 실행 안내

[완료 결과](../../docs/results/cub_q3_tiny_vs_b70/README.md) | [1세션 Colab](../../notebooks/cub_q3_tiny_vs_b70_colab.ipynb) | [입력과 체크포인트 목록](../../docs/results/cub_q3_tiny_vs_b70/execution/drive_files.csv)

## 결과만 확인하기

저장소 루트에서 `python experiments/cub_q3_tiny_vs_b70/verify.py`를 실행한다. Python 3.13 표준 라이브러리로 동결 ZIP, 노트북과 실행기, 학습 로그, 모델 선택, Test ID와 라벨, Hard40 및 집계표를 확인한다. GPU와 Drive 인증은 필요 없다.

- `python experiments/cub_q3_tiny_vs_b70/plot.py`는 Matplotlib으로 [그림 세 장](../../docs/results/cub_q3_tiny_vs_b70/figures)을 만든다.
- Drive CSV 원문에 접근할 수 있으면 [출처 목록](../../docs/results/cub_q3_tiny_vs_b70/test/sources.csv)의 `file`과 [Drive 파일 목록](../../docs/results/cub_q3_tiny_vs_b70/execution/drive_files.csv)의 `key`를 연결한다. 원문 24개를 해당 상대 경로에 두고 `python experiments/cub_q3_tiny_vs_b70/verify.py --raw <원문_루트>`로 원본 해시, 정답 판정, Hard 표시와 배포본을 대조한다. `--build`를 함께 지정하면 원문으로부터 파생 Test CSV를 다시 작성한다. 기존 파일 검증 시에는 생략한다.
- 자료가 다르면 불일치한 파일명, 모델 또는 항목에서 검증을 중단한다. 원문 바이트 SHA를 검사하므로 CSV의 줄바꿈도 그대로 보존한다.

## 완료한 실행의 구성

실제 1세션 실행본은 Colab에서 기능별 Python 셀 여덟 개를 순서대로 조립해 `runner.py`와 동일한 바이트를 생성한다. 검증 스크립트가 SHA와 코드 일치를 확인한다. 두 세션용 A와 B는 각각 반복 1, 2를 실행하는 템플릿이다. 완료한 1세션의 실행 옵션과 별도로 보관한 [대조 기록](../../docs/results/cub_q3_tiny_vs_b70/execution/notebooks.json)을 참조한다.

[실행기](runner.py)가 호출하는 단계는 다음 순서다.

1. `setup`에서 L4 실행 환경, 동결 Teacher 코드, 데이터와 사전학습 가중치를 확인한다. `check_native`와 `check_kd`가 Tiny 동결 코드와 공통 Student 초기화 세 개를 검증한다.
2. `tiny`에서 Tiny를, `dense`에서 새 Base를 학습한다. `prune`은 Base의 Validation best부터 B30, B50, B70 순서로 진행한다. 다음 구간은 앞 구간의 LAST를 사용한다.
3. `kd`는 Tiny best와 B70 best에 대해 각각 동일한 seed 세 개로 Student를 학습한다. 여섯 Student의 선택이 끝난 뒤 Test를 연다. `evaluation/RQ_COMPLETE.json`의 파일 해시를 검증하고 다음 반복으로 진행한다.

기존 쌍의 B70 Teacher 평가와 Student 학습은 당시 [선택 Teacher](../../outputs/checkpoints/B70_Taylor_CE_KL_from_B0/artifacts.json)의 `selected_teacher.pt`를 사용했다. [기존 평가 완료 기록](../../docs/results/cub_taylor_ce_kl_from_b0/evidence/teacher_test__COMPLETE.json)의 체크섬을 기준으로 삼고, 배포용 `best.pth`는 별도 파일로 표시했다. 새 쌍은 각 반복의 `b70/best.pth`와 `tiny/best.pt`를 직접 복원한다.

## Colab 입력과 실행 범위

**배포한 노트북은 실제 실행 당시의 `MODE = "run"`을 유지한다.** 새 폴더에서 전체 실행하면 학습이 시작된다. 결과만 읽을 때는 위의 검증 명령을 사용한다. Drive에 완료 결과가 있으면 개인 노트북 사본에서 `MODE = "report"`로 실행해 기존 결과를 읽을 수 있다. `preflight`는 입력을 검사하고 프로토콜을 저장한다.

새로 재현할 때는 NVIDIA L4, Python 3.13 세션에서 실행한다. Google Drive를 마운트하고 같은 팀 공유 경로를 사용한다. 각 학습 단계는 별도의 Python 프로세스에서 동결 코드를 사용한다. 패키지와 동결 코드는 [실험 설정](../../docs/results/cub_q3_tiny_vs_b70/execution/config.json)에 기록했다.

| 공용 프로젝트 루트 기준 입력 | 용도 |
|---|---|
| `TeacherSizeKD_NoPruning/inputs/cub200/CUB_200_2011.tgz` | 원본 데이터와 분할 검증 |
| `TeacherSizeKD_NoPruning/inputs/teacher_weights/dinov3_convnext_{tiny,base}.pth` | 두 Teacher의 사전학습 가중치 |
| `TeacherSizeKD_TeamCUB_851a48b_v1/packages/CUB_FROZEN_RUN_v1.zip` | Native Tiny 코드 |
| `TeacherSizeKD_TeamCUB_851a48b_v1/results/data/cub200/splits.json` | 이미지 순서와 라벨 검증 |
| `TeacherSizeKD_TeamCUB_851a48b_v1/results/main/cub200/hard_classes.json` | 기존 Native 코드가 검사하는 보조 목록 |
| `TeacherSizeKD_TeamCUB_851a48b_v1/results/main/cub200/student_initializations/seed_{42,43,44}.pt` | Student의 공통 초기화 |

Colab 마운트 기준 프로젝트 폴더 이름은 `온디바이스AI`다. 동결 모듈이 이 공용 경로를 참조한다. 새 출력은 팀원별 열람과 다운로드 권한을 확인한 실제 빈 폴더로 지정한다. 당시 실행기는 작업 소유권과 파일 무결성을 검사하며 [팀원별 권한 확인](../../GIT_UPLOAD_GUIDE.md)은 별도로 수행한다. 기존 완료 폴더를 변경하지 않는다. 같은 반복을 여러 세션에서 동시에 시작하지 않는다. 중단한 실험은 이전 런타임 종료를 확인한 후에만 해당 출력 폴더에서 재개한다.
