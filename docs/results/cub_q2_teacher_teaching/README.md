# CUB-200-2011 가설 2: Teacher 정확도가 떨어져도 Student가 떨어지지 않는 이유

> **요약** Teacher B70은 처음 보는 사진(test)에서 B0보다 3.2%p 낮지만, Student가 KD로 배우는 학습 사진에서는 다섯 Teacher가 거의 같은 확률분포를 낸다. 1등 답은 99.9% 일치하고 B0와 다르게 준 확률은 2.5~5.9%에 그친다. Teacher의 정확도 하락은 학습에 쓰지 않은 사진에서 생기는 일이라 Student에게 거의 전달되지 않는다.

## 실행 정보

- 담당자: 이영민, 날짜: 2026-12-12, 상태: 완료
- 목적: 추가 연구 질문 2. Teacher의 정확도가 하락함에도 Student의 정확도가 향상되는 이유를 기존 실험 산출물로 설명한다.
- 새 학습과 새 추론은 하지 않았다. 분석은 CPU에서 NumPy로 실행했다.
- 로짓 입력: [B0 회복 대조군의 L4 로짓 배열](../cub_b0_recovered/logits/arrays.csv)에서 B0, B0rec, B30, B50, B70의 train과 test 배열을 사용했다. 배열의 SHA-256을 `arrays.csv`와 대조해 13개 파일이 모두 일치함을 확인했다. 실행 GPU는 NVIDIA L4다.
- 교차 확인: 같은 노트북을 T4 Colab에서 B0, B30, B50, B70에 다시 실행했다. 배열 SHA는 GPU 차이로 달랐지만 정확도와 아래 지표는 소수 둘째 자리까지 같았다. 이 T4 배열은 결과에 쓰지 않았다.
- 예측 입력: [Taylor KD 결과의 이미지별 예측](../cub_taylor_ce_kl_from_b0/predictions)과 [B0 Validation 혼동 기록](../cub_taylor_ce_kl_from_b0/evidence/teacher_complete.json)이다.
- split ID와 Hard40 목록은 두 입력 실험과 같다. Train 4,794장, Test 5,794장이다.
- KD 온도는 기존 실험과 같은 T=4다. Student 정확도는 기존 결과표의 seed 3개 평균과 표본 SD다.

## 결과 1. 학습 사진과 처음 보는 사진에서 Teacher가 B0와 달라진 정도

같은 사진에서 각 Teacher의 확률분포가 B0와 얼마나 다른지 Total Variation(TV)으로 쟀다. TV는 B0와 다르게 배분한 확률의 비율이며 0%면 완전히 같다.

| Teacher | Test 정확도 (%) | 학습 사진 TV (%) | 처음 보는 사진 TV (%) | 학습 사진 1등 일치 (%) | 처음 보는 사진 1등 일치 (%) | Student Test 정확도 (%) |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 82.50 | 0 | 0 | 100 | 100 | 72.22 ± 0.41 |
| B0rec | 83.52 | 2.49 | 3.52 | 99.9 | 95.3 | 72.58 ± 0.22 |
| B30 | 83.31 | 3.72 | 5.39 | 99.9 | 92.4 | 72.43 ± 0.30 |
| B50 | 82.36 | 3.71 | 6.70 | 99.9 | 90.9 | 72.76 ± 0.20 |
| B70 | 79.29 | 5.87 | 9.73 | 99.9 | 84.9 | 72.89 ± 0.18 |

![학습 사진과 처음 보는 사진에서 B0와 달라진 정도](figures/teacher_train_vs_test.png)

다섯 Teacher 모두 학습 사진 정확도가 99.9% 이상이고 1등 답 확신도 평균이 99.7~99.8%다. 온도 T=4에서 정답이 아닌 클래스에 나눠 준 확률도 82.5~82.7%로 같다. 학습 사진에서 Student가 받는 신호는 Teacher를 바꿔도 거의 그대로다. 처음 보는 사진에서는 가지치기 비율이 커질수록 B0와의 차이가 커지고 B70은 1등 답이 15% 사진에서 달라진다. Test 정확도 하락은 이 차이에서 나온다.

[전체 지표](tables/teacher_teaching.csv)에는 확신도, 정답 외 확률, B0와의 TV와 1등 일치율이 split별로 있다.

## 결과 2. 닮은 새를 틀리는 방식

Hard40의 각 클래스와 B0가 Validation에서 가장 많이 혼동한 클래스를 짝으로 묶었다(중복 제거 후 27쌍). Hard40의 Test 오답 중 그 짝으로 답한 비율을 비교했다.

| 모델 | Test 전체 (%) | Hard40 (%) | 나머지 160종 (%) | 짝으로 간 오답 (%) |
|---|---:|---:|---:|---:|
| Teacher B0 | 82.50 | 63.92 | 87.17 | 40.2 |
| Teacher B70 | 79.29 | 60.14 | 84.10 | 32.5 |
| Student KD 없음 | 67.48 | 47.25 | 72.57 | 23.1 ± 1.3 |
| Student KD B0 | 72.22 | 51.32 | 77.47 | 29.1 ± 0.4 |
| Student KD B70 | 72.89 | 52.06 | 78.12 | 29.2 ± 1.9 |

![닮은 짝으로 간 오답 비율](figures/partner_share.png)

![Hard40과 나머지 클래스의 정확도](figures/easy_vs_hard.png)

KD를 받은 Student는 닮은 새를 틀릴 때 Teacher처럼 짝 클래스로 답하는 비율이 높아진다. Teacher가 정답 외 클래스에 준 유사도 정보가 전달됐다는 뜻이다. Hard40과 나머지 160종의 정확도 차이는 모든 조건에서 23~26%p로 비슷해 가지치기나 KD가 닮은 새만 따로 떨어뜨리지 않았다. [전체 표](tables/pcr_summary.csv)와 [짝별 혼동률](tables/pcr_by_pair.csv)을 함께 확인한다.

## 해석

1. Teacher의 Test 정확도 하락은 학습에 쓰지 않은 사진에서 생긴다. Student는 학습 사진으로만 배우고 그 사진에서 다섯 Teacher의 출력은 거의 같으므로 하락이 전달되지 않는다.
2. KD로 전달되는 것은 정답뿐 아니라 어떤 클래스끼리 닮았는지에 대한 정보다. 짝으로 간 오답 비율이 이를 보여 준다.
3. Student 정확도 차이(72.22~72.89)는 0.7%p 안이고 seed 표본 SD와 비슷한 크기다. B0rec Student(72.58)와 B70 Student(72.89)의 차이도 작다. 가지치기 자체의 이득은 가설 1 결과와 함께 판단한다.

## 의의

1. KD에 쓸 Teacher를 Test 정확도만으로 고르면 잘못 판단할 수 있다. Student가 실제로 받는 신호는 학습 사진에서의 출력이며, Test 정확도가 3.2%p 낮은 B70도 학습 사진에서는 B0와 거의 같은 신호를 냈다.
2. 경량화 관점에서 B70 Teacher는 파라미터가 29.1M으로 B0(87.8M)의 약 1/3인데도 Student 성능을 해치지 않았다. KD 학습에서 Teacher 순전파 비용을 줄일 여지가 있다.
3. 학습 사진에서 B0와의 TV는 로짓 추출만으로 몇 분 안에 잴 수 있다. 가설 4의 85%, 90% Teacher에 같은 지표를 재면 KD를 돌리기 전에 Student 성능이 유지될지 미리 가늠하는 데 쓸 수 있다.

## 한계

- 로짓은 평가 전처리로 추출했다. KD 학습에서는 수평 반전과 밝기 증강이 들어가므로 학습 중 실제 차이는 이보다 클 수 있다.
- 짝은 Validation 클래스당 6장으로 정했다. 짝을 B0 기준으로 골랐으므로 B0를 닮은 모델일수록 짝 혼동이 크게 측정되는 방향의 치우침이 있다.
- Teacher는 조건마다 한 번 학습했다. B0rec Student는 이미지별 예측이 없어 결과 2에 넣지 않았다.

## 재현

로짓 배열은 [arrays.csv](../cub_b0_recovered/logits/arrays.csv)의 Drive 링크에서 한 폴더로 내려받는다. 저장소 루트에서 실행한다.

```bash
python docs/results/cub_q2_teacher_teaching/scripts/pcr_analysis.py
python docs/results/cub_q2_teacher_teaching/scripts/teacher_teaching.py <로짓_폴더>
python docs/results/cub_q2_teacher_teaching/scripts/plot_pcr.py
python docs/results/cub_q2_teacher_teaching/scripts/plot_teacher_teaching.py
```

그래프의 한글은 Noto Sans CJK, 맑은 고딕, AppleGothic 중 설치된 글꼴로 그린다.
