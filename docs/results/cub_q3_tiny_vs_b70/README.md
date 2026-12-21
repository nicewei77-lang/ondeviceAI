# RQ3. 원래부터 작은 Teacher와 가지치기로 작아진 Teacher의 지식 전달 능력은 다른가?

CUB-200-2011에서 DINOv3 ConvNeXt-Tiny와 Taylor 가지치기를 거친 ConvNeXt-Base B70을 비교했다. 두 Teacher가 각각 가르친 **MobileNetV3-Large의 Test 정확도**로 지식 전달 성능을 평가했다.

**Tiny에게 배운 Student의 전체 정확도는 세 쌍 모두 B70보다 1.29~1.69%p 높았다.** 공통 Hard40에서는 세 쌍 중 두 쌍에서 Tiny가 앞섰다. 새 쌍 1은 **−0.14%p**, 새 쌍 2는 **+2.55%p**로 방향이 달랐다.

기존 쌍을 제외한 새 두 쌍에서 Student의 평균 정확도는 전체 **Tiny 74.30%, B70 72.81%**로 차이는 **+1.49%p**였다. Hard40 평균은 **Tiny 53.65%, B70 52.45%**로 차이는 **+1.20%p**였다.

[실제 실행 노트북](../../../notebooks/cub_q3_tiny_vs_b70_colab.ipynb) | [실행 코드](../../../experiments/cub_q3_tiny_vs_b70/runner.py) | [Drive 완료 폴더](https://drive.google.com/drive/folders/1BAsjN6QVgb3qLi97sZcvn3KHBw4I5f8_) | [평가 1](https://drive.google.com/drive/folders/19J6-mO6vZNxf0QzhC_mzyXnmPc2Irnrl) | [평가 2](https://drive.google.com/drive/folders/19KmNa_O69JS4jWfvvCtNh3HOqenCjVvF)

[가설 3 보충 분석](RQ3_보충분석.md)에서 새 두 쌍의 Teacher와 Student 성적을 나란히 비교하고, 두 구조의 차이와 학습 시간을 정리했다.

## 1. Student Test 정확도

각 칸은 Student seed 42, 43, 44의 평균 ± 표본 표준편차다. 전체는 5,794장, Hard40은 같은 Test 중 1,164장이다. Δ는 동일 seed의 Tiny 결과에서 B70 결과를 뺀 값의 평균이다. 양수이면 Tiny에게 배운 Student의 정확도가 높다.

| Teacher 쌍 | Tiny 전체 (%) | B70 전체 (%) | Δ 전체 (%p) | Tiny Hard40 (%) | B70 Hard40 (%) | Δ Hard40 (%p) |
|---|---:|---:|---:|---:|---:|---:|
| 기존 쌍 (참고) | 74.46 ± 0.12 | 72.89 ± 0.18 | +1.58 | 54.10 ± 0.28 | 52.06 ± 0.68 | +2.03 |
| 새 쌍 1 | 74.34 ± 0.21 | 72.66 ± 0.13 | +1.69 | 53.18 ± 0.52 | 53.32 ± 1.43 | −0.14 |
| 새 쌍 2 | 74.26 ± 0.35 | 72.97 ± 0.04 | +1.29 | 54.12 ± 0.85 | 51.58 ± 0.43 | +2.55 |

![Student의 동일 seed 간 Test 차이. 전체는 두 쌍 모두 양수이고 Hard40은 쌍별 방향이 다르다.](figures/student_differences.png)

새 쌍 1의 Hard40에서 seed별 정답 수 차이는 −14장, 0장, +9장이다. 새 쌍 2에서는 +36장, +32장, +21장이다. 각 쌍의 평균을 같은 비중으로 합쳤다. 표준편차는 같은 Teacher에 대한 Student 초기화 세 개의 변동을 나타낸다.

### 비슷한 규모에서 B70은 얼마나 근접했는가?

Teacher 파라미터 수는 Tiny 27,973,928개, B70 29,111,798개로 B70이 1,137,870개(4.07%) 더 많다. 세 쌍에서 B70에게 배운 Student의 전체 정확도는 72.66~72.97%였고 Tiny는 74.26~74.46%였다. 전체 정확도에서 Tiny의 우위는 반복됐지만 Hard40에서는 일관되지 않았다. 새 Teacher 반복은 두 쌍뿐이고 동등성 검정은 수행하지 않았다. 두 Teacher의 구조와 학습 이력이 달라 이 차이를 가지치기 자체의 인과 효과로 단정할 수 없다.

### Seed별 Test 결과

| Teacher 쌍 | seed | Tiny 전체 (%) | B70 전체 (%) | Δ 전체 (%p) | Tiny Hard40 (%) | B70 Hard40 (%) | Δ Hard40 (%p) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 기존 쌍 (참고) | 42 | 74.35 | 72.82 | +1.54 | 54.21 | 52.84 | +1.37 |
| 기존 쌍 (참고) | 43 | 74.59 | 73.09 | +1.50 | 54.30 | 51.80 | +2.49 |
| 기존 쌍 (참고) | 44 | 74.44 | 72.75 | +1.69 | 53.78 | 51.55 | +2.23 |
| 새 쌍 1 | 42 | 74.18 | 72.51 | +1.67 | 53.44 | 54.64 | −1.20 |
| 새 쌍 1 | 43 | 74.27 | 72.71 | +1.55 | 53.52 | 53.52 | 0.00 |
| 새 쌍 1 | 44 | 74.58 | 72.75 | +1.83 | 52.58 | 51.80 | +0.77 |
| 새 쌍 2 | 42 | 74.56 | 73.01 | +1.55 | 55.07 | 51.98 | +3.09 |
| 새 쌍 2 | 43 | 73.87 | 72.92 | +0.95 | 53.87 | 51.12 | +2.75 |
| 새 쌍 2 | 44 | 74.35 | 72.97 | +1.38 | 53.44 | 51.63 | +1.80 |

![Student seed별 전체와 Hard40 Test 정확도. 각 선은 같은 초기화로 학습한 두 모델을 잇는다.](figures/student_seeds.png)

## 2. Teacher 자체의 Test 정확도

쌍마다 Tiny와 B70을 한 개씩 평가했다. 아래 표에는 Teacher 본인의 결과만 표시한다.

| Teacher 쌍 | Tiny 전체 (%) | B70 전체 (%) | Δ 전체 (%p) | Tiny Hard40 (%) | B70 Hard40 (%) | Δ Hard40 (%p) |
|---|---:|---:|---:|---:|---:|---:|
| 기존 쌍 (참고) | 80.55 | 79.29 | +1.26 | 60.05 | 60.14 | −0.09 |
| 새 쌍 1 | 80.76 | 77.87 | +2.88 | 61.00 | 57.82 | +3.18 |
| 새 쌍 2 | 79.96 | 79.06 | +0.90 | 61.51 | 58.68 | +2.84 |

![윗줄은 Teacher, 아랫줄은 Student Test 평균과 표본 표준편차다. 패널별 가로축 범위가 다르다.](figures/test_accuracy.png)

[정답 수와 정확도](test/accuracy.csv) | [평균과 표준편차](test/summary.csv) | [Teacher 및 seed별 차이](test/paired_differences.csv) | [새 두 쌍의 평균](test/student_differences.csv)

## 3. 집계 기준과 원본 대조

- CUB 공유 split은 Train 4,794장, Validation 1,200장, Test 5,794장이다. 분할 seed는 42다. 24개 원본 CSV에서 순서대로 이미지 ID, 정답 라벨, 예측 클래스, 정답 여부를 동결 split과 대조했다. 총 139,056개 예측은 같은 5,794장에 대한 24개 모델의 출력이다.
- [고정 Hard40](../cub_taylor_ce_kl_from_b0/hard_classes.json)은 원본 B0의 Validation에서 정한 목록이다. 200개 클래스 전체에서 top-1을 예측한 뒤 정답 라벨이 이 40개에 속하는 1,164장을 집계했다. 쌍별로 어려운 클래스를 다시 고르지 않았다.
- **기존 Tiny의 원래 Hard 표시는 기준이 다르다.** 기존 Teacher와 Student CSV 4개의 `is_hard`는 Native의 보조 목록을 사용해 1,191장을 표시한다. 파일마다 687장의 포함 여부가 다르다. 원래 예측과 라벨은 보존하고 공통 Hard40을 적용하면 기존 Tiny Teacher는 699/1,164, Student는 순서대로 631, 632, 626장 정답이다. 기존 B70 CSV 4개는 저장소의 [기존 예측표](../cub_taylor_ce_kl_from_b0/predictions)와 행별로 일치했다.
- 실행기의 과거 참고값은 고정된 정답 수를 사용한다. 이 문서의 기존 쌍 수치는 원본 CSV 8개에서 다시 계산했다. 새 쌍의 원본 CSV 16개는 각 쌍의 `RQ_COMPLETE.json`과 `metrics.json`의 해시 및 정답 수와 일치했다. 저장본의 마지막 표와도 일치했다.
- 정확도는 정답 수를 해당 이미지 수로 나눈 백분율이다. 표본 표준편차는 분모가 2인 seed 간 SD다. 차이와 평균은 반올림 전 값으로 계산하고 표에만 소수 둘째 자리로 표시했다. Validation은 모델 선택에 사용했으며 Test 집계와 분리했다.

원본 파일명과 SHA-256은 [Test 출처](test/sources.csv)의 `file`을 [Drive 파일 목록](execution/drive_files.csv)의 `key`에 연결해 확인한다. Git에는 이미지별 ID, 라벨, 공통 Hard40 여부와 예측 클래스만 묶어 보존한다.

| 쌍 | 예측표 | 원본 평가 기록 |
|---|---|---|
| 기존 참고 | [기존 쌍 예측](test/historical/predictions.csv) | [Tiny의 기존 Test 폴더](https://drive.google.com/drive/folders/1-vbEA3XjRhJvYpq6y07mik_fsfEe1c75), [B70 Teacher](https://drive.google.com/drive/folders/18ghqPhh7Ppy3jdE5UpEiGrfuzdyKmo_C), [B70 Student](https://drive.google.com/drive/folders/1Gm8Y2cTDwn6Rcme8z2DwtpXESQN5B3qy) |
| 새 쌍 1 | [예측](test/pair_1/predictions.csv) | [평가표](test/pair_1/metrics.json), [완료 기록](test/pair_1/RQ_COMPLETE.json) |
| 새 쌍 2 | [예측](test/pair_2/predictions.csv) | [평가표](test/pair_2/metrics.json), [완료 기록](test/pair_2/RQ_COMPLETE.json) |

## 4. 실험 조건과 학습 이력

| 항목 | Native Tiny | Taylor-pruned Base B70 |
|---|---|---|
| 최종 Teacher 파라미터 | 27,973,928 | 29,111,798 |
| 출발점 | DINOv3 ConvNeXt-Tiny | DINOv3 ConvNeXt-Base |
| Teacher 학습 | 헤드 5 epoch 후 전체 40 epoch | Base CE 20 epoch 후 40→20→20 epoch 가지치기와 CE+KL 회복 |
| 배치 | 16, 유효 64 | Base 8, 회복 16, 회복 유효 64 |
| AdamW 기준 LR (backbone / head) | 5e-5 / 5e-4 | Base와 회복 모두 1e-5 / 1e-4 |
| Weight decay | 0.05 | Base 0.01, 회복 0.05 |
| LR 일정 | 헤드 학습 후 warmup 5와 cosine | Base 고정, 회복은 각 단계 warmup 2와 cosine |

B70은 원래 36개 블록의 MLP hidden 폭에서 누적 70%를 제거하는 설정이다. 각 구간을 네 단계로 나눠 Taylor 중요도를 계산하고 단계 경계마다 AdamW와 scaler를 새로 만든다. 보정은 Train 클래스당 2장, seed 20261027이다. 각 쌍의 Base best를 고정하고 회복 손실 `CE + 0.5 × T² × KL(Base || 회복 모델)`을 적용했다. T=4이며 회복 seed는 20261013이다.

| 구분 | Tiny seed | Base seed | Tiny 선택 epoch / 45 | Base 선택 epoch / 20 | B30 / B50 / B70 선택 epoch (회복 누적) |
|---|---:|---:|---:|---:|---|
| 기존 쌍 (참고) | 20261013 | 0 | 45 | 10 | 33 / 58 / 80 |
| 새 쌍 1 | 20261014 | 1 | 43 | 7 | 38 / 57 / 78 |
| 새 쌍 2 | 20261015 | 2 | 30 | 8 | 33 / 59 / 78 |

- 새 두 쌍은 각자 학습한 Base에서 출발한다. 회복 시 B30과 B50의 마지막 모델로 다음 구간을 시작하고 B70의 Validation best로 Student를 학습한다. 회복 best 후보는 각 구간의 마지막 1/4에 한정한다. Tiny, Base, Student는 전체 학습 구간에서 선택한다. 공통 선정 순서는 Validation 전체 정확도가 높은 순, CE가 낮은 순, 이른 epoch 순이다.
- Student는 ImageNet 초기화 MobileNetV3-Large다. 같은 seed는 같은 초기 가중치를 사용한다. 60 epoch, batch 16, 유효 batch 64, AdamW LR 3e-4, weight decay 1e-4, warmup 5와 cosine, `0.5 × CE + 0.5 × T² × KL(Teacher || Student)`, T=4를 사용했다. 새 쌍에서 각 Teacher의 Student 3개가 모두 선정된 후 Teacher batch 8, Student batch 16으로 Test를 평가했다.
- RGB 입력에 학습 시 좌우 반전 확률 0.5와 밝기 0.9~1.1을 적용한다. 종횡비를 유지해 224로 중앙 패딩하고 ImageNet 평균과 표준편차로 정규화한다. 평가에는 무작위 증강이 없다.
- [학습 설정](execution/config.json), [1,515 epoch 학습 로그](execution/history.csv), [선택 시점과 종료 시점의 Validation](execution/validation.csv)을 제공한다. 한 쌍당 Teacher 145 epoch, Student 360 epoch다. `epoch`는 회복에서만 누적 번호이며 `local_epoch`는 구간 내 번호다. 두 번호 모두 1부터 센다. 회복 구간의 실제 업데이트와 AMP 생략은 원본 계수를 사용했다. 기록되지 않은 항목은 빈칸이다. 기존 Base와 기존 B70의 로그는 저장소 [기존 체크포인트 메타데이터](../../../outputs/checkpoints)에서 해당 조건만 추렸다.

## 5. 실제 실행본과 환경

[실행본 대조표](execution/notebooks.json)에 시작점 세 파일과 완료본의 SHA-256을 기록했다. 시작점인 1세션, 2세션 A와 B에는 실행 출력이 없다. **실제 완료 기록은 `RQ3_CUB_1세션_전체실행.ipynb`에서 확인했다.** 두 반복의 실행 식별값이 각각 Drive의 종료 기록과 일치했고, 두 쌍 모두 완료 출력이 있었다. 개인용 원본의 인증 정보, 실행 식별값, 출력 및 사용자 메타데이터는 배포본에서 제거했다.

- 새 실험은 [동결 Git 커밋 9f8ba9b](https://github.com/nicewei77-lang/ondeviceAI/tree/9f8ba9b427b4f3ee0454504e231f1f42c8c21011)을 사용했다. 두 쌍의 `PROTOCOL.json`과 네 노트북에서 추출한 실행기는 모두 SHA-256 `5729685f726d2229aad4b1af93c239c28a80442cbe13fbb0edc9803a28ebbbe5`다. 실제 실행본의 여덟 코드 셀을 조합하면 [runner.py](../../../experiments/cub_q3_tiny_vs_b70/runner.py)와 바이트 단위로 일치한다. 새 쌍의 실행 옵션과 학습 코드를 유지했다.
- 새 두 쌍의 프로토콜과 Base 계약에 NVIDIA L4, Python 3.13, CUDA 13.0, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, NumPy 2.1.3, Pillow 11.3.0이 기록됐다. Tiny와 Student의 [환경 파일 요약](execution/environments.csv)은 Python 3.13.18이다. 각 가지치기 구간의 별도 Python 패치 버전 기록은 없다.
- 기존 Tiny와 해당 Student는 NVIDIA L4, Python 3.13.15이며 CUDA와 네 라이브러리 버전은 위와 같다. 기존 Base는 [원학습 설정](../../../outputs/checkpoints/B0_fintunning/config.json)에 Tesla T4, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130이 기록돼 있다. 나머지 버전은 미확인이다. 기존 B70의 회복과 KD는 동결 코드가 위 L4 환경을 요구한다. 별도 장치 및 라이브러리 실측 출력은 확인하지 못했다.
- [Drive 링크와 체크섬](execution/drive_files.csv)에 입력, 모델, 재개 체크포인트, 로그 및 평가 기록을 연결했다. 대용량 파일은 Drive의 크기와 SHA-256 메타데이터를 사용했다. 모델을 내려받아 복원하거나 재학습 및 재추론하지 않았다.

새 쌍 1의 평가 완료 기록은 2026-12-13 03:08, 새 쌍 2는 08:20에 저장됐다(한국 시간, Drive 수정 시각). 두 쌍의 작업 소유권 기록과 1세션 사본의 실행 출력을 대조했다. 세션별로 분리된 A와 B 템플릿은 저장소에 중복 수록하지 않았다.

### 팀 공유 상태

2026-12-13에 233개 파일 중 232개에서 조회 계정의 다운로드 가능 표시와 기존 링크 보유자 편집 권한을 확인했다. 기존 Base 원본 한 파일은 파일 ID, 크기와 SHA-256만 대조할 수 있었으며 다운로드 권한과 일반 공유 범위는 미확인이다. 팀원 명단과 각 계정의 실제 다운로드 여부는 확인하지 못했다. **기존 링크 편집 권한은 [팀 가이드](../../../GIT_UPLOAD_GUIDE.md)의 제한 공유 조건보다 넓다.** 공유 범위를 변경하지 않았다. 공개 저장소에 링크를 게시하기 전에 소유자와 팀이 권한 범위를 확인해야 한다.

## 6. 학습 없이 검증하기

저장소 루트에서 아래 명령을 사용한다. 첫 명령은 Python 표준 라이브러리로 저장된 예측, 분할, 완료 기록, 선택 시점, 실행 코드와 집계표를 검증한다. 두 번째는 Matplotlib으로 세 그림을 재생성한다.

```bash
python experiments/cub_q3_tiny_vs_b70/verify.py
python experiments/cub_q3_tiny_vs_b70/plot.py
```

원본 CSV 24개가 있으면 `test/sources.csv`의 `file` 열을 상대 경로로 사용해 별도 디렉터리에 배치하고 `verify.py --raw <디렉터리>`로 원문 SHA와 집계값을 함께 대조할 수 있다. 배포한 `predictions.csv`는 분석용 표이므로 원문 CSV와 파일 해시가 다르다. [실행 안내](../../../experiments/cub_q3_tiny_vs_b70/README.md)에 입력 위치와 확인 범위를 정리했다.
