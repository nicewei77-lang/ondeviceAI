# RQ3 분석 방법과 검증 기록

[연구 결과](README.md) / `cub_rq3_tiny_b70` / 2026-12-13 / 저장소 기준 커밋 `552f6a2`

기존 두 Teacher와 여섯 KD Student의 저장 결과를 로컬에서 재분석했다. Student 단독 모델은 세 seed를 공통으로 썼다. 새 학습, 가중치 복원, Test에 따른 모델 재선택은 수행하지 않았다. 분석 환경은 Apple M1, 메모리 8GB, Python 3.13.2, NumPy 2.2.5, PyTorch 2.13.0 CPU다.

## 1. 데이터와 학습 조건

[CUB-200-2011 분할](../../splits/README.md)은 Train 4,794장, Validation 1,200장, Test 5,794장이다. 분할 seed는 42다. 원본 클래스 번호에서 1을 뺀 0~199를 사용한다. 두 실험 모두 종횡비를 유지한 224×224 회색 패딩과 ImageNet 정규화를 사용했다. 학습 때 좌우 반전과 밝기 증강을 적용했다. 별도 Crop 실험 결과는 제외했다.

| 항목 | 기존 Tiny | B70 |
| --- | --- | --- |
| Teacher | DINOv3 ConvNeXt-Tiny | DINOv3 ConvNeXt-Base에서 MLP 내부 채널을 단계적으로 제거 |
| 시작과 학습 | seed 20261013, 분류층 5 epoch, 전체 40 epoch | seed 0으로 Base 전체 20 epoch 학습 후 검증 10회차 B0 선택. 회복 seed 20261013, 40 + 20 + 20 epoch |
| Teacher 최적화 | AdamW, backbone/head 학습률 0.00005/0.0005, weight decay 0.05, 유효 배치 64 | B0에서 0.00001/0.0001, weight decay 0.01, 배치 8. 회복은 같은 두 학습률에 weight decay 0.05, 유효 배치 64 |
| Teacher 학습 신호 | 정답 CE | B0 학습은 정답 CE. 회복은 정답 CE와 원본 B0의 분포를 이용한 KL |
| KD에 쓴 Teacher | 검증 결과로 선택한 45회차 | 마지막 구간의 최종 1/4에서 선택한 누적 회복 80회차 |

Student는 ImageNet V2 사전학습 MobileNetV3-Large, 200개 출력, 4,458,232개 파라미터다. 두 실험의 학습 기록에서 분할 ID, 공통 설정과 seed 42, 43, 44별 초기 가중치의 모델 해시를 대조했다. Tiny는 세 실행에서 동일한 Teacher 모델 해시를 사용했다. B70의 각 실행도 동일한 Teacher 체크포인트를 참조한다. 초기화 해시가 같아도 서로 다른 실행의 모든 부동소수점 연산이 같았다고 가정하지 않는다.

Student 학습은 60 epoch, 배치 16, 유효 배치 64, AdamW, 학습률 0.0003, weight decay 0.0001, warmup 5 epoch 및 cosine 일정이다. 손실은 `0.5 × CE + 0.5 × T² × KL(Teacher || Student)`로 T=4다. 검증 정확도가 가장 높은 모델을 선택하고 동률이면 검증 CE가 낮은 순, 이른 epoch 순으로 정했다. 선택된 Student의 1부터 시작하는 epoch는 Tiny 53, 56, 42와 B70 40, 45, 56이다. [선택 기록](validation.csv)에서 각 모델의 검증 결과를 확인할 수 있다.

## 2. 출처와 원본 검증

- [Native 파일](native/)은 기존 `TeacherSizeKD_TeamCUB_851a48b_v1`의 패딩 실험에서 나온 예측과 비교표다. 파일명 앞에 Test, Val 또는 report를 붙이고 원본 바이트를 유지했다. [원래 비교표](native/report_comparison.csv)의 Hard 정확도는 원래 40종을 사용한다. [기존 B0, B70과 단독 Student 예측](../cub_taylor_ce_kl_from_b0/predictions/)의 40종과 다르다.
- [파일별 SHA-256](sources.csv)은 입력 CSV 18개, Tiny의 설정과 학습 이력 등 JSON 12개, 평가 로짓 8개를 기록한다. 기존에 보관한 파일 점검 목록과 대조했으며, 당시 목록에 없던 Native Test 로짓 4개는 이번 Drive 메타데이터와 다운로드한 파일의 해시를 비교했다. Tiny의 Teacher와 KD Student 세 모델의 Test 예측 CSV도 현재 Drive 해시와 같았다. Native 단독 예측 3개는 기존 단독 Student로 대조한 뒤 중복 보관하지 않았다.
- [분할 메타데이터](../../splits/metadata.json)의 해시, 공식 Test ID, 원본 정답 라벨, 이미지별 예측 정오 여부, 원래 Hard 표시를 검사했다. 각 파일에서 ID가 중복되거나 빠진 경우는 없었다. Native와 기존 단독 Student는 seed와 이미지 ID를 맞추면 17,382개 예측 클래스가 모두 같다.
- 8개 로짓 파일에서 각각 5,794개 ID와 정답 라벨을 정렬해 CSV와 대조했다. 200개 점수가 모두 유한하고 각 행의 최대값 위치가 CSV 예측과 같았다. 재계산한 개별 CE와 CSV의 절대 차이는 모두 0.000002 미만이었다. 로짓은 평가 전처리 결과이며 학습 과정의 증강된 이미지에 대한 출력과는 다르다.
- 비교에 쓴 학습 설정은 [동결된 구현](../../../experiments/cub_taylor_kd/runtime/KD_OFFICIAL_FOLLOWUP_v1.zip)의 `vendor_base/vendor/native_parent/vendor/cub`, [B70 설정과 학습 이력](../../../outputs/checkpoints/KD_Taylor_CE_KL_from_B0/teacher_B70/), [회복 이력](../../../outputs/checkpoints/B70_Taylor_CE_KL_from_B0/README.md)에서 대조했다. 기존 두 실험의 선택 모델을 그대로 유지했다. 분할 점검에서 확인된 Train과 Validation 사이 중복 사진 한 쌍도 기존 분할에 남아 있다.
- 기존 원본을 읽을 수 있었으나 확인한 Tiny 예측 파일은 링크를 가진 누구나 편집할 수 있는 상태였다. 팀원 개별 계정의 열람 및 다운로드 여부는 확인하지 못했다. [팀 권한 검사](../../../GIT_UPLOAD_GUIDE.md#drive-권한-검사)가 끝나지 않아 해당 편집 링크를 저장소에 추가하지 않았다. 권한 변경이나 외부 업로드는 하지 않았다. 대용량 로짓은 로컬 `outputs/rq3_verified/`에만 두었다.

## 3. 계산 규칙

1. **비교 단위**는 이미지 ID와 Student seed의 쌍이다. seed마다 두 Student의 정답 수 차이를 사진 수로 나누고 100을 곱한다. 세 차이의 산술 평균과 표본 표준편차를 쓴다. 모든 차이는 Tiny에서 B70을 뺀 값이다. KD Gain은 각 조건에서 같은 seed의 단독 Student 정확도를 뺀 값이다.
2. [학생별 정오답 집계](student_pairs.csv)에서 `pooled`는 세 seed의 횟수를 합친 행이다. `tiny_only`와 `b70_only`는 두 KD Student 중 한쪽만 맞힌 횟수다. `fixed`와 `lost`는 각각 단독 Student 대비 오답을 교정한 횟수와 정답을 잃은 횟수다. 교정률과 손실률은 횟수를 합한 뒤 각각 단독 Student 오답 수와 정답 수로 나눈다.
3. **Hard**는 정답 종이 [B0 선정 40종](../cub_taylor_ce_kl_from_b0/hard_classes.json)에 속하는 사진에서 200개 출력 전체로 분류한다. 비교용으로 Native Base가 고른 40종과 두 목록의 교집합도 두 모델에 똑같이 적용한다. [종별 데이터](species.csv)에서 두 Hard 열은 포함 여부다. 종별 비교는 세 seed 정답 수의 합으로 정했고, 동률을 따로 집계했다. 종별 평균은 각 종의 정확도에 같은 가중치를 준다. [오분류 표](confusions.csv)에는 한 번 이상 발생한 실제 종과 오답 종 조합만 있다.
4. [Teacher 결과별 분해](teacher_outcomes.csv)에서 `same_wrong`과 `different_wrong`은 `both_wrong`의 하위 집단이다. Teacher 오답 일치율은 해당 Teacher가 틀린 사진에서 자기 Student가 같은 클래스를 고른 비율이다. 분모가 0이면 빈칸으로 뒀다.
5. [확률 분석](probabilities.csv)은 이미지마다 점수를 온도 T로 나누고 softmax로 바꾼다. 각 이미지의 엔트로피는 `−Σ p ln p`, CE는 `−ln p(정답)`, 마진은 1위와 2위 확률의 차이다. 정답 제외 엔트로피는 정답을 빼고 199종을 다시 정규화한다. KL은 T=4에서 `Σ p_Teacher ln(p_Teacher / p_Student)`이며 T²이나 손실 가중치를 곱하지 않았다. 단위는 자연로그 기준 nat이다. 각 지표는 사진별로 계산해 평균했다. Student의 KL은 seed별 평균을 다시 평균했다. [종별 표](teacher_species.csv)의 `top_other`는 정답 이외에 T=1 평균 확률이 가장 높은 종이다.
6. [시간](timing.csv)은 [505개 epoch 기록](epochs.csv)의 초 단위 시간 합이다. B0는 원래 학습 로그의 `seconds`, 회복은 `epoch_seconds_excluding_commit_io`, Tiny와 두 Student 조건은 `epoch_seconds`를 썼다. Teacher 순전파는 KD 시간에 포함된다. 환경 설정, 체크포인트 저장, 최종 Test 등 전 과정의 총 소요 시간으로 환산하지 않았다.
7. [MACs](teacher_macs.csv)는 224×224 입력에서 합성곱과 선형층의 곱셈과 누산 한 쌍을 1회로 계산했다. 블록당 공간 크기 H×H, 채널 C, MLP 내부 폭 W일 때 `H² × C × (49 + 2W)`다. 입력층, 단계 전환 합성곱, 200종 분류층도 포함했다. [B70 잔여 폭](../../../outputs/checkpoints/B70_Taylor_CE_KL_from_B0/pruning_spec.json)은 단계별 154, 308, 615, 1229였다. 같은 방식으로 Tiny와 원본 Base를 계산한 값은 Native 비교표와 일치했다.

## 4. 사진과 종을 바꿔 보았을 때의 민감도

[민감도 표](sensitivity.csv)에서 각 사진의 값은 세 seed에 걸친 Tiny 정답 횟수에서 B70 정답 횟수를 뺀 정수다. 두 방법 모두 복원추출한 값의 합을 뽑힌 사진 수의 3배로 나누고 100을 곱했다. 같은 사진의 세 실행과 두 조건을 항상 함께 뽑았다.

- `within_species`는 각 종 안에서 원래 사진 수만큼 다시 뽑는다. 매번 각 종의 표본 수는 유지된다.
- `whole_species`는 해당 목록의 종 수만큼 종을 다시 뽑는다. 뽑힌 종의 모든 사진을 포함하고 중복 추출도 반영한다. 종별 사진 수가 달라 분모를 매번 다시 계산한다.
- `hard_minus_other`는 어려운 40종의 차이에서 나머지 160종의 차이를 뺀 값이다. 두 부분집합은 겹치지 않는다.

NumPy 2.2.5의 기본 난수 생성기에 seed 20261213을 주고 각각 20,000회 반복했다. 종별 사진 추출은 종 번호순으로 이미지 ID를 정렬하고 종마다 20,000행을 한 번에 뽑았다. 같은 난수열을 이어서 전체, 40종, 나머지 160종 순으로 종을 추출했다. 표에는 각 분포의 2.5, 97.5 백분위수를 기록했다.

이 구간은 **현재 모델을 고정한 상태에서 표본 구성이 달라질 때의 민감도**다. 새 Teacher 학습, 새 Student 초기화, 다른 데이터셋에 대한 변동을 담지 않는다. 세 seed가 모두 같은 방향이어도 세 쌍만으로는 양측 부호검정의 최소 p값이 0.25다. 한 Teacher씩만 학습한 점까지 감안해 방법의 통계적 우위나 동등성을 주장하지 않는다.
