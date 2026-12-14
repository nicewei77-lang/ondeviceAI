# RQ1 실험 기록 | 회복 학습량을 맞춘 CUB Student 비교

**같은 회복 학습 예산에서 채널을 유지했을 때와 단계적으로 제거했을 때, 각각의 Teacher에게 배운 Student의 정확도는 얼마나 다른가?**

**[최종 분석과 포스터용 문구](RQ1_poster.md)** / [21회별 정답 수](seed_results.csv) / [같은 seed끼리 계산한 정확도 차이](paired_differences.csv)

2026년 12월 14일에 7조건 21회의 결과를 검산했다. 기존 결과와 코드는 `dev`의 `552f6a2`를 기준으로 검토했다. 기존 Student 15회는 L4에서 실행했다. 추가한 [B0rec40 3회](rec40/student_metrics.csv)는 T4, [B0rec60 3회](rec60/student_metrics.csv)는 T4와 Apple M1을 사용했다. 80 epoch 비교는 모든 조건을 L4에서 수행했다.

## 원본 자료 공유 범위

팀 공유 폴더의 기존 T4 결과는 링크 뷰어 권한이며 일부 Teacher 입력은 링크 편집 권한이다. 팀원별 열람과 다운로드가 확인되지 않아 공개 문서에는 개별 Drive 주소를 싣지 않았다. 파일 경로와 해시는 아래의 완료 기록과 입력 목록에서 확인할 수 있다. B0rec60의 최종 가중치는 로컬에 보관한다.

## 무료 Colab T4 보조 실험

2026년 12월 12일에 무료 Colab에서 Tesla T4와 Python 3.13.18을 확인했다. 결과 폴더는 링크가 있는 모든 사용자에게 뷰어 권한을 부여한다. 가중치와 재개 파일도 이 권한을 상속한다. 코드와 노트북은 폴더 밖에 둔다.

1. `python3 tools/prepare_rq1_colab.py --t4`로 `outputs/rq1_colab/rq1_t4_source.zip`과 `kd_RQ1_T4_colab.ipynb`를 생성한다. 두 파일을 내 드라이브 최상위에 둔다. 재개할 때는 처음 사용한 사본을 유지한다.
2. A절부터 3절까지 실행한다. 재시작 안내가 나오면 세션을 다시 시작한다. Drive 마운트와 인증에 같은 계정을 사용한다. T4 사본은 결과 폴더의 링크 뷰어 권한을 검사한다. 새 실행마다 빈 폴더를 사용한다.
3. 학습 준비 완료 후 4절의 `START_TRAINING`을 켜고 4절과 5절을 실행한다. 중단 후에는 이전 세션이 종료됐는지 확인하고 같은 경로와 구간으로 준비한 뒤 `RESUME`도 켠다.
4. 결과는 `KD_B0rec40_T4`, `KD_B0rec60_T4`에 구분하고 비교표는 `comparison_T4/`에 쓴다. 로컬에서 다시 비교할 때는 5절 명령에 `--t4`를 추가하고 두 조건 폴더에 `_T4` 접미사를 붙인다.

기존 L4 실험과 같은 패키지 버전, 데이터 분할, 초기 가중치와 학습 설정을 사용한다. T4와 L4의 수치 연산 차이가 40, 60 구간의 비교에 영향을 줄 수 있다. 이 차이를 회복 학습이나 프루닝만의 효과로 단정하지 않는다. 기존 80 구간의 비교는 양쪽 모두 L4에서 수행했다.

## B0rec60의 로컬 재개 기록

2026년 12월 13일 Colab의 무료 GPU 사용 제한으로 B0rec60 원본을 보존하고 Apple M1에서 별도 실행을 시작했다. 이 실행의 조건명은 `KD_B0rec60_T4_MPS`다. T4 전용 결과를 요구하는 `compare_rq1.py --t4` 입력과 구별한다.

| Student seed | T4에서 완료 | M1에서 완료 |
|---|---|---|
| 42 | 1~60 epoch | 학습 생략. 검증 최적 모델인 47번째 epoch를 사용한다. |
| 43 | 1~8 epoch | 9~60 epoch. 8번째 epoch의 모델, AdamW 상태와 기존 검증 이력을 복원한다. |
| 44 | 초기 가중치 보관 | 1~60 epoch. 기존 seed 44 초기화를 사용한다. |

동일한 CUB 분할, Teacher 가중치, 16장 배치와 64장 유효 배치, 학습률 일정 및 손실을 유지했다. 로컬은 MPS FP32, Python 3.13.2, PyTorch 2.13.0, torchvision 0.28.0, NumPy 2.2.5, Pillow 11.1.0, 데이터 로더 작업자 수 0을 사용했다. CUDA의 혼합 정밀도 스케일러와 GPU 난수 상태는 MPS에 적용되지 않는다. 연산 환경이 달라져 기기별 수치 차이가 포함될 수 있다. 세 모델의 검증 최적 체크포인트로 MPS에서 Test 평가를 완료했다.

- [실행기](../../../experiments/cub_taylor_kd/rq1_local.py)는 `outputs/rq1_local/inputs/`의 해시 목록과 원본 파일, 로컬 CUB를 검증한다. 기본 입력은 같은 폴더의 `teacher.pth`다. 로컬 사본이 없을 때는 다운로드가 허용된 B0rec60 파일 ID를 환경 변수 `ONDEVICE_B0REC60_FILE_ID`에 지정한다. 메모리에 받은 파일도 같은 SHA-256을 검증한다.
- `outputs/rq1_local/train.log`에 배치와 epoch 진행을 기록한다. `KD_B0rec60_T4_MPS/` 아래 `plan.json`과 seed별 `status.json`에 실제 기기를 기록한다. 동결 코드의 `environment.json`은 CUDA가 없으면 MPS도 CPU로 표시한다.
- 백그라운드 작업 이름은 `local.ondeviceai.rq1.b0rec60`이다. 실행 중에는 중복으로 시작하지 않는다. 중지한 뒤 같은 로컬 입력으로 다시 시작할 때는 저장소 루트에서 `caffeinate -i python3.13 -u -B -m experiments.cub_taylor_kd.rq1_local`을 사용한다. 완료한 epoch의 로컬 `last.pt`부터 복원한다.
- B0rec40 원본과 [완료 기록](rec40/complete.json)을 대조했다. B0rec60의 [최종 완료 기록](rec60/complete.json)과 결과표는 로컬 실행에서 가져왔다. 이 실행의 가중치와 예측 파일은 로컬에 있으며 기존 T4 폴더에는 자동 동기화되지 않는다.

## 기존 환경으로 Colab L4에서 실행하기

1. 로컬 저장소 루트에서 `python3 tools/prepare_rq1_colab.py`로 실행용 사본 두 개를 만든다. 이미 만든 사본이 있으면 같은 쌍을 사용한다. 코드를 바꾸면 두 파일을 함께 다시 만든다.
2. `outputs/rq1_colab/rq1_source.zip`을 압축 상태로 내 드라이브 최상위에 올린다. [Colab](https://colab.research.google.com/)에서 **파일 → 노트북 업로드**로 `outputs/rq1_colab/kd_RQ1_colab.ipynb`를 연다. GitHub에 올리기 전에도 실행할 수 있다. 노트북은 사본에 기록한 해시와 일치하는 ZIP만 읽는다.
3. 공유 입력이 아래 경로에서 열리는지 확인한다. 내 드라이브 최상위에 빈 폴더 `RQ1_KD_01`을 만들고 [팀 권한 검사](../../../GIT_UPLOAD_GUIDE.md#drive-권한-검사)에 따라 각 팀원에게 열람과 다운로드를 허용한다. Colab 열쇠 메뉴에서 `ONDEVICE_TEAM_EMAILS`에 본인 포함 팀원 계정을 쉼표로 구분해 넣고 이 노트북의 접근을 허용한다. 명단은 코드와 실행 기록에 넣지 않는다.
4. L4와 Python 3.13을 선택하고 A절부터 3절까지 실행한다. 설치 후 재시작 안내가 나오면 세션을 다시 시작하고 A절부터 진행한다. Drive 마운트와 Google 인증에 같은 계정을 사용한다. `학습 준비 완료 (40, 60) (42, 43, 44)`가 표시되는지 확인한다.
5. 4절에서 `START_TRAINING`을 켜고 `RESUME`은 끈 채 **4절부터 이후 셀을 모두 실행**한다. 40 구간부터 세 seed씩 학습하고 조건별 평가와 5절의 결과 비교까지 진행한다. 별도 Teacher 학습 노트북은 실행하지 않는다.

입력 경로는 다음과 같다. 기존 입력 폴더는 읽기 전용으로 유지하며, 출력 폴더 경로에는 바로가기를 사용하지 않는다.

```text
내 드라이브/
├── rq1_source.zip
├── RQ1_KD_01/
└── 온디바이스AI/
    ├── TeacherSizeKD_NoPruning/inputs/cub200/CUB_200_2011.tgz
    ├── TeacherSizeKD_TeamCUB_851a48b_v1/results/
    │   ├── data/cub200/splits.json
    │   └── main/cub200/
    │       ├── hard_classes.json
    │       └── student_initializations/   (seed_42.pt, seed_43.pt, seed_44.pt)
    └── B0_recovered_CE_KL_from_B0/
        ├── COMPLETE.json
        ├── epochs_01_40/best.pth
        └── epochs_41_60/best.pth
```

**중단 후 재개**. 이전 세션이 완전히 종료됐는지 확인한다. 같은 노트북과 ZIP, 구간 목록, 출력 폴더를 사용해 3절까지 다시 실행한다. 4절에서 `START_TRAINING`과 `RESUME`을 모두 켜고 `STOP_AFTER_EPOCH=None`으로 4절부터 실행한다. 완료한 구간은 실행 계약과 결과 파일 해시를 대조한 뒤 건너뛴다. 진행 중인 seed는 마지막으로 저장된 epoch 이후부터 학습한다. 유효한 재개 기록이 없거나 파일이 손상된 경우 원본 폴더를 보존하고 오류를 확인한다.

**결과 확인**. `RQ1_KD_01/KD_B0rec40/`과 `KD_B0rec60/`에 각각 seed별 체크포인트, 로그, `results/student_metrics.csv`, 예측과 완료 기록을 저장한다. 두 조건 모두 끝나면 `comparison/` 아래에 `runs.csv`, `accuracy.csv`, `differences.csv`, `comparison.svg`가 생긴다. 최종 비교에서 **7조건 21행**을 확인한다. 다른 팀원 계정에서 실제 파일 열기와 다운로드를 확인한 뒤 결과 링크를 기록한다.

## 1. 최종 실험 구성

기존 Teacher를 고정하고 **B0rec40과 B0rec60에 대해 Student만 세 번씩 학습**했다. 표의 수치는 Student의 전체 Test 정확도이며 seed 42, 43, 44의 평균이다.

| Teacher 누적 회복 예산 | 채널 유지 | 단계적 프루닝 | 새로 학습한 Student |
|---|---|---|---|
| 0 epoch | B0, 72.2184% | 해당 없음 | 없음 |
| 40 epoch | B0rec40, 72.4082% | B30, 72.4313% | B0rec40으로 3회 |
| 60 epoch | B0rec60, 72.6096% | B50, 72.7649% | B0rec60으로 3회 |
| 80 epoch | B0rec80, 72.5808% | B70, 72.8857% | 없음 |

기존 [B0, B30, B50, B70 결과](../cub_taylor_ce_kl_from_b0/student_metrics.csv) 12행과 [B0rec80 결과](../cub_b0_recovered/student/metrics.csv) 3행을 재사용한다. 기존 `KD_B0rec`은 비교표에서만 `KD_B0rec80`으로 표기한다. 신규 6행을 더하면 7조건 21행이다. Student 단독 학습 결과는 KD Gain을 별도 보고할 때만 사용한다.

## 2. 가져올 가중치와 데이터

| Teacher | 완료 기록의 구간 키 | 공유 Teacher 폴더 안의 파일 | 검증으로 선택된 누적 회복 epoch |
|---|---|---|---:|
| B0rec40 | `30` | epochs_01_40/best.pth | 35 |
| B0rec60 | `50` | epochs_41_60/best.pth | 59 |
| B0rec80 | `70` | `epochs_61_80/best.pth` 기준의 기존 결과 사용 | 77 |

40, 60, 80은 한 번의 연속 회복 학습에서 각 구간의 종료 시점이다. 구간 키는 프루닝 실험과 일정을 대응시키는 번호다. B0rec의 실제 채널 제거율은 모두 0%다. [선택 기록](../cub_b0_recovered/teacher/metrics.csv)에 맞춰 증류에는 구간별 검증 최적 모델을 사용한다. 구간 마지막 모델은 다음 Teacher 학습 구간을 시작할 때 사용했다.

- 전체 완료 기록과 [구간별 파일 목록](../cub_b0_recovered/teacher/receipts.json)을 함께 읽는다.
- [공통 입력 목록](../cub_b0_recovered/inputs.json)의 CUB 원본 압축 파일, 분할 목록, 기존 Hard 목록, Student 초기 가중치 3개를 그대로 둔다. [입력 경로 안내](../cub_b0_recovered/README.md)를 따른다. 평가에는 [Git B0 기준 Hard40](../cub_taylor_ce_kl_from_b0/hard_classes.json)을 고정한다.
- 각 조건의 seed 42는 같은 `student_initializations/seed_42.pt`에서 독립적으로 출발한다. 43, 44도 각각 동일한 초기 가중치를 쓴다. 학습을 마친 Student에서 다른 조건으로 이어 학습하면 이전 Teacher의 영향이 남는다.
- 기존 KD는 무작위 증강을 거친 같은 이미지를 Teacher와 Student에 전달한다. 평가 전처리로 저장한 로짓으로 대체하면 입력이 달라진다. 프루닝, Teacher 학습, 로짓 추출을 다시 할 필요가 없다.

계획 시점에 두 Teacher 가중치, 전체 완료 기록, 공통 입력 6개의 Drive 메타데이터에서 크기와 SHA-256을 저장소와 대조했다. 실제 Colab 계정의 다운로드, 파일 내용과 모델 복원은 실행 전에 확인한다.

## 3. 기존 L4 기준 설정

| 항목 | 기존 B0rec80과 맞출 설정 |
|---|---|
| Colab | NVIDIA L4, Python 3.13, CUDA 13.0, `STRICT_RUNTIME=True` |
| 패키지 | torch 2.11.0+cu130, torchvision 0.26.0+cu130, NumPy 2.1.3, Pillow 11.3.0 |
| CUB-200-2011 | 학습 4,794장, 검증 1,200장, Test 5,794장. 고정 Hard40의 Test 1,164장 |
| 입력 | 종횡비 유지, 224 정사각형 중앙 패딩, ImageNet 정규화. 학습 시 수평 반전과 밝기 증강 |
| Student | MobileNetV3-Large, seed 42, 43, 44마다 60 epoch, 배치 16, 유효 배치 64, 평가 배치 16 |
| 최적화 | AdamW, 학습률 0.0003, weight decay 0.0001, warmup 5 epoch 후 cosine, AMP |
| 증류 | 정답 CE 0.5와 Teacher에서 Student 방향의 T² 보정 KL 0.5, T=4 |
| Student 선택 | 60 epoch 전체에서 검증 정확도 최대, 동률이면 검증 CE 최소, 다시 동률이면 이른 epoch |

[기존 Student 설정](../cub_b0_recovered/student/config.json)과 [실행 환경](../cub_b0_recovered/student/receipts.json)을 기준으로 한다. 기존 [L4 로그](../cub_b0_recovered/student/history.csv)의 180개 epoch 시간 합은 4,416.94초다. 같은 속도라면 두 조건 360 epoch의 학습과 검증에 약 2시간 27분이 걸릴 것으로 예상한다. 환경 준비, Drive 저장, 최종 Test와 재시작 시간은 별도다.

## 4. 실행 코드

| 대상 | 역할 |
|---|---|
| [recovered_checks.py](../../../experiments/cub_taylor_kd/recovered_checks.py) | 전체 80 epoch 완료 기록과 세 구간 연결 검증을 유지한 뒤 요청한 구간을 선택한다. 경로, 배포 SHA-256, 모델 식별값, 선택 epoch를 구간별로 확인한다. 선택 epoch는 구간 시작 전 누적 epoch에 구간 내 0부터 센 번호와 1을 더한 값이다. 기존 기본값 80과 로짓 추출 호출은 유지한다. |
| [b0_recovered_kd.py](../../../experiments/cub_taylor_kd/b0_recovered_kd.py) | Teacher 참조, 학습 작업명, 조건명, 예측 파일명을 40과 60으로 구분한다. 조건명은 `KD_B0rec40`, `KD_B0rec60`을 사용한다. 기존 초기화, 학습, 검증, 평가 함수를 재사용한다. |
| [kd_B0_recovered_colab.ipynb](../../../notebooks/kd_B0_recovered_colab.ipynb) | `RECOVERY_BUDGETS=(40, 60)`으로 연속 실행한다. 한 조건만 선택할 때는 `(40,)` 또는 `(60,)`과 새 폴더를 사용한다. 기존 80 구간만 재현할 때는 `(80,)`으로 바꾸고 별도 폴더를 사용한다. |
| [rq1_runner.py](../../../experiments/cub_taylor_kd/rq1_runner.py) | 구간별 저장, 중단과 재개, 세 seed 완료 후 평가를 담당한다. `rq1_run.json`에 실행한 ZIP의 SHA-256 또는 Git 커밋, 동결 코드 ID, split ID, 구간과 seed를 기록한다. |
| [test_recovered_checks.py](../../../experiments/cub_taylor_kd/test_recovered_checks.py) | 40, 60, 80 선택과 기존 기본 동작을 검사한다. 다른 구간 가중치, 잘못된 해시, 서로 다른 조건의 재개 파일을 거부하는지도 확인한다. |
| [compare_rq1.py](compare_rq1.py) | 기존 두 결과표와 새 결과표 두 개를 읽어 조건과 열 이름을 통일하고, 같은 seed끼리 비교한 표와 그래프를 만든다. |

기존 동결 KD ZIP과 학습 루프는 유지한다. [CSV 저장 함수](../../../experiments/cub_taylor_kd/results.py)는 조건명과 seed가 같으면 기존 행을 교체하므로 조건별 저장 위치도 분리한다.

## 5. 로컬 검산

아래 명령은 두 추가 조건을 모두 L4 또는 모두 T4로 실행했을 때 사용한다. 이번 B0rec60에는 MPS 실행도 포함되어 `compare_rq1.py --t4`가 허용하는 조건과 다르다. 이번 [최종 비교](paired_differences.csv)에서는 원래 조건명을 유지한 채 21회분의 이미지별 예측에서 [정답 수](seed_results.csv)를 다시 집계하고 원본 결과표와 대조했다.

저장소 루트에서 기존 15행을 확인한다. 새 결과가 없으면 해당 차이는 미측정으로 표시한다.

```bash
python3 docs/results/cub_rq1_matched_recovery/compare_rq1.py --out outputs/rq1_preview
```

두 결과 폴더를 `outputs/RQ1_KD_01`에 내려받았다면 아래 명령으로 다시 비교할 수 있다. 각 인수에 조건별 `results/student_metrics.csv`를 직접 지정해도 된다. 로컬 비교기는 CSV의 조건과 seed, 표본 수, 값의 범위를 검증한다. 전체 가중치와 이미지별 예측은 Colab에서 평가할 때 검증한다.

```bash
python3 docs/results/cub_rq1_matched_recovery/compare_rq1.py \
  --rec40 outputs/RQ1_KD_01/KD_B0rec40 --rec60 outputs/RQ1_KD_01/KD_B0rec60 \
  --out outputs/rq1_comparison
```

실행 후 [팀 실험 기록 양식](../../실험기록양식.md)에 따라 실제 담당자, 실행 시각, 코드 버전, 환경, 설정, 로그, 선택 epoch, 예측, 결과표와 그래프를 이 폴더에 기록한다. 가중치와 재개 파일은 Drive에만 둔다.

## 6. 분석 기준

주 지표는 Student의 전체 Test 정확도, 보조 지표는 같은 Student의 Hard40 정확도다. 두 지표를 분리해 보고한다. 각 차이는 같은 seed에서 먼저 계산하고 세 값, 평균과 표본 표준편차를 %p로 보고한다.

| 질문 | 40 epoch | 60 epoch | 80 epoch |
|---|---|---|---|
| 채널을 유지하고 회복 학습을 추가하면 어떻게 달라지는가? | B0rec40 − B0 | B0rec60 − B0 | B0rec80 − B0 |
| 같은 예산에서 프루닝 절차를 포함하면 어떻게 달라지는가? | B30 − B0rec40 | B50 − B0rec60 | B70 − B0rec80 |

- 기존 80 epoch 결과로 집계를 검산한다. B0rec80 − B0는 전체 +0.3624%p, Hard40 +1.0023%p다. B70 − B0rec80은 전체 +0.3049%p, Hard40 −0.2577%p다. 원본 정밀도로 차이를 계산하고 마지막에 반올림한다.
- 기존 CSV의 `accuracy_pct`와 `test_accuracy_pct`, `hard_accuracy_pct`와 `test_hard_accuracy_pct`를 대응시킨다. 조건과 seed 중복, 누락, 분할 ID, 초기화 해시, Test 이미지 ID와 정답 순서, Hard40 포함 여부를 확인한다.
- 전체와 Hard40 각각에 대해 회복 예산별 두 경로의 평균과 seed별 차이를 그린다. 프루닝 경로에는 각 지점의 제거율을 표시한다. B0rec40, 60, 80의 변화도 별도로 확인한다.
- 이 비교는 같은 학습 일정에서 프루닝 절차를 포함했을 때의 차이를 보여 준다. 프루닝 비율과 학습량이 함께 변하므로 두 요인의 상호작용이나 독립적인 기여율은 추정하지 않는다. 세 seed는 같은 Teacher를 사용한 Student 반복이다. 기존 Test를 재사용하므로 결과를 보고 최적 예산을 선정하지 않는다.
