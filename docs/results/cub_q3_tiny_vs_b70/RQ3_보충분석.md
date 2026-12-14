# 가설 3 보충 분석 | 처음부터 작은 Tiny와 프루닝한 B70의 지식 전달

**연구 질문**　비슷한 크기의 Teacher를 쓸 때, 큰 모델을 프루닝해서 준비하면 처음부터 작은 모델을 쓰는 것보다 Student가 더 잘 배울까?

**이번 비교에서는 B70을 따로 준비할 성능상 이점이 확인되지 않았다.** 새로 학습한 두 쌍에서 Tiny로 증류한 Student가 전체 정확도에서 평균 1.49%p 앞섰다. 다만 Teacher 자체도 Tiny가 평균 1.89%p 앞섰고, 어려운 40종에서는 Student의 우열이 쌍마다 달랐다. 이 결과는 두 학습 방법을 적용해 관찰한 차이로 남긴다.

## 병합본에 보충할 내용

[팀이 병합한 가설 3 보고서](https://github.com/nicewei77-lang/ondeviceAI/blob/0fdae1b202d625d8fb609025fde1ca241747834f/docs/results/cub_q3_tiny_vs_b70/README.md)의 정확도와 같은 seed 간 차이는 저장된 예측을 다시 집계한 값과 일치했다. 원래 수치를 유지하고 다음 세 가지를 보충한다.

| 병합본의 해당 부분 | 보충할 내용 | 해석에 필요한 이유 |
| --- | --- | --- |
| 1절과 2절의 Student, Teacher 정확도 | 같은 두 쌍의 Teacher 평균과 Student 평균을 나란히 제시한다. | Teacher 자체의 성능 차이가 어느 정도인지 확인할 수 있다. |
| 1절의 Hard40 평균 | 두 쌍에서 Teacher와 Student의 차이가 각각 어떻게 달라졌는지 함께 제시한다. | 평균 +1.20%p만 보면 한 쌍에서 우열이 바뀐 사실이 드러나지 않는다. |
| 4절의 모델 크기와 학습 이력 | 블록 수, 채널 폭, 연산량과 학습 시간을 구분한다. | 파라미터 수가 비슷해도 모델을 구성하는 방식과 준비 비용은 다르다. |

## 1. Tiny가 더 잘 분류한 것과 더 잘 가르친 것을 구분할 수 있는가?

새 쌍 1과 2에 같은 가중치를 준 Test 평균이다. Teacher는 각 쌍에서 한 번씩 평가했고, Student는 동일한 MobileNetV3-Large를 seed 42, 43, 44로 학습해 쌍별로 먼저 평균했다. 차이는 반올림 전 Tiny 쪽 값에서 B70 쪽 값을 뺐다.

| 평가 대상 | Tiny | B70 | 차이 |
| --- | ---: | ---: | ---: |
| Teacher 전체 | 80.36% | 78.47% | +1.89%p |
| **Student 전체** | **74.30%** | **72.81%** | **+1.49%p** |
| Teacher Hard40 | 61.25% | 58.25% | +3.01%p |
| Student Hard40 | 53.65% | 52.45% | +1.20%p |

전체 정확도에서는 같은 seed끼리 비교한 여섯 번 모두 Tiny로 학습한 Student가 앞섰다. 이 결과는 두 Teacher 중 하나를 고르는 데 유용하다. 다만 Tiny 자체의 정확도가 이미 더 높으므로 **Teacher 정확도를 같게 맞춰도 Tiny가 더 잘 가르치는지는 알 수 없다.** 두 정확도 차이를 서로 빼거나 나눠 프루닝의 효과나 지식 전달 효율로 해석할 근거도 없다.

기존 쌍에서 나온 Student 전체 차이 +1.58%p와 Hard40 차이 +2.03%p는 참고값이다. 위 평균에는 새 두 쌍만 포함했다. 여섯 번의 비교에서 바뀐 것은 쌍마다 세 번 반복한 Student 초기화이며, 새로 준비한 Teacher는 모델별 두 개다.

## 2. 어려운 40종에서 평균이 가리는 차이

| Teacher 쌍 | Teacher의 Hard40 차이 | Student의 Hard40 차이 | Student 정답 수 차이, seed 42 / 43 / 44 |
| --- | ---: | ---: | ---: |
| 새 쌍 1 | +3.18%p | **−0.14%p** | −14장 / 0장 / +9장 |
| 새 쌍 2 | +2.84%p | **+2.55%p** | +36장 / +32장 / +21장 |

두 쌍 모두 Tiny Teacher가 어려운 새를 더 잘 분류했다. 그러나 첫 번째 쌍에서는 Tiny로 배운 Student가 세 번의 평가를 합쳐 5건 덜 맞혔고, 두 번째 쌍에서는 89건 더 맞혔다. 따라서 **Hard40의 평균 우위는 두 번째 쌍에서 나왔다.** 어려운 종에서도 Tiny가 일관되게 유리하다고 결론 내리기는 어렵다.

각 평가는 CUB-200-2011의 같은 Test 5,794장을 사용했다. Hard40은 B0가 검증에서 자주 혼동한 40종에 속하는 1,164장이다. 기존 Tiny의 별도 목록 1,191장은 사용하지 않았다. 예측은 항상 200종 전체에서 고른다.

## 3. 비슷한 파라미터 수가 같은 구조와 비용을 뜻하는가?

| 비교 항목 | DINOv3 ConvNeXt-Tiny | DINOv3 ConvNeXt-Base에서 만든 B70 |
| --- | ---: | ---: |
| Teacher 파라미터 수 | 27,973,928개 | 29,111,798개 |
| 네 단계의 블록 수 | 3, 3, 9, 3 (총 18개) | 3, 3, 27, 3 (총 36개) |
| 네 단계의 출력 채널 수 | 96, 192, 384, 768 | 128, 256, 512, 1,024 |
| 224 × 224 이미지 한 장당 이론 연산량 | 4.455 GMACs | 5.001 GMACs |
| CUB에서 Teacher 학습 | 분류층 5 + 전체 40 epoch | Base 20 + 회복 80 epoch |
| Teacher 학습과 검증 시간 | 17.30분 | 133.18분 |
| Student 증류 3회 학습과 검증 시간 | 63.05분 | 66.18분 |

Tiny는 블록이 적고 각 단계의 출력 폭도 좁다. B70은 Base의 36개 블록과 출력 폭을 유지하면서 블록 내부의 MLP 중간 채널을 약 70% 제거했다. 두 모델에 사용한 사전학습 가중치, 학습률, 손실 함수와 체크포인트 선택 범위도 다르다. **Tiny가 사전에 더 많이 최적화돼서 앞섰다는 설명은 이번 자료로 확인할 수 없다.**

시간은 새 두 쌍의 NVIDIA L4 기록에서 경로별 학습과 검증 시간을 합한 뒤 두 쌍을 평균했다. B70은 Base 학습부터 회복까지 포함했다. 두 Teacher를 처음부터 준비할 때 기록된 차이는 **115.88분**이고, 이미 두 Teacher가 준비돼 있을 때 Student 증류 3회의 차이는 **3.13분**이었다. 사전학습과 환경 설정에 든 시간, 모바일 추론 속도는 이 수치에 포함되지 않는다.

## 결론의 적용 범위

CUB-200-2011과 이번 MobileNetV3-Large 설정에서 Teacher를 새로 고른다면 Tiny가 전체 정확도와 준비 시간에서 유리했다. 기존 Base를 압축할 가치가 있는지, 프루닝 자체가 지식 전달을 약화하는지까지 이 비교로 판단할 수는 없다.

## 근거 자료

- [병합본의 평가 집계](https://github.com/nicewei77-lang/ondeviceAI/blob/0fdae1b202d625d8fb609025fde1ca241747834f/docs/results/cub_q3_tiny_vs_b70/test/summary.csv)와 [사진별 예측에서 다시 센 정답 수](accuracy_check.csv)를 대조했다. `historical`은 기존 쌍이고 `pair_1`, `pair_2`가 새 쌍이다.
- [병합본의 학습 기록](https://github.com/nicewei77-lang/ondeviceAI/blob/0fdae1b202d625d8fb609025fde1ca241747834f/docs/results/cub_q3_tiny_vs_b70/execution/history.csv)에서 `epoch_seconds`를 합산했다. [두 쌍의 시간 집계](epoch_time_summary.csv)에서 Teacher 학습과 Student 증류를 따로 확인할 수 있다.
- [DINOv3의 공식 구조 정의](https://github.com/facebookresearch/dinov3/blob/main/dinov3/models/convnext.py#L291-L303), [B70의 채널 구성](../../../outputs/checkpoints/B70_Taylor_CE_KL_from_B0/pruning_spec.json), [단계별 연산량](../cub_rq3_tiny_b70/teacher_macs.csv)을 기준으로 구조와 비용을 비교했다.
