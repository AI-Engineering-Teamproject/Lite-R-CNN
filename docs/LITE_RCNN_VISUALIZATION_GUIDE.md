# Lite R-CNN 시각화 안내

모델 구조도만으로는 구조의 선택 지점, 앵커 수, 학습 결과를 한눈에 설명하기 어렵다. 이 문서는 코드와 실제 실험 기록에 있는 그림을 목적별로 모은다. 도식 편집은 모델 구현 파일을 바꾸지 않는다.

## 구조와 연산 경로

| 그림 | 무엇을 보여주는가 | 파일 |
|---|---|---|
| v2 추론 구조 | C3-C5 → 96채널 BiFPN ×2 → anchor RPN → RoIAlign 및 box head | [PNG](figures/lite_rcnn_v2_channel_architecture.png) · [SVG](figures/lite_rcnn_v2_channel_architecture.svg) |
| v3 추론 구조 | C2-C5 → 64채널 Lite FPN → P2-P7 RPN / P2-P5 RoIAlign → box head | [PNG](figures/lite_rcnn_v3_channel_architecture.png) · [SVG](figures/lite_rcnn_v3_channel_architecture.svg) |
| 백본 계층도 | MobileNetV3-Large의 features 인덱스별 채널, 커널, 계층/누적 stride, 활성화와 SE, 실제 tap 위치 | [v2 PNG](figures/lite_rcnn_v2_backbone_layer_map.png) · [v3 PNG](figures/lite_rcnn_v3_backbone_layer_map.png) |
| RPN 앵커 분포 | 각 피라미드 레벨의 stride, feature-map 크기, 앵커 크기·비율 조합 및 명목 입력에서의 조합 수 | [v2 PNG](figures/lite_rcnn_v2_anchor_levels.png) · [v3 PNG](figures/lite_rcnn_v3_anchor_levels.png) |
| v3 지식 증류 경로 | 학생과 고정 교사, 공통 sampled RoI, feature/RoI-logit KD, 학습과 추론 경로의 차이 | [PNG](figures/lite_rcnn_v3_distillation_flow.png) · [SVG](figures/lite_rcnn_v3_distillation_flow.svg) |

## 실제 학습·평가 결과

| 그림 | 데이터 범위·내용 | 파일 |
|---|---|---|
| v2/v3 학습 곡선 | epoch별 validation AP, AP50/AP75, 크기별 AP, loss 및 learning rate | [PNG](../outputs/training_curves/lite_rcnn_v2_v3.png) · [SVG](../outputs/training_curves/lite_rcnn_v2_v3.svg) |
| GPU 3모델 비교 | COCO val2017 5,000장 평가 기록의 AP, 지연시간, 모델 크기 비교 | [PNG](../outputs/evaluation_runs/20261101_053245/cuda_three_model_comparison.png) |
| CPU 3모델 비교 | COCO val2017에서 같은 1,000장으로 측정한 AP·추론 성능 | [PNG](../outputs/evaluation_runs/20261101_054559/cpu_three_model_comparison.png) |
| CPU 논문용 지표 | AP50/AP@[.50:.95] 등과 전체 추론 시간 비교 그래프 | [PNG](../outputs/evaluation_runs/20261101_054559/cpu_paper_metrics.png) |
| CPU 객체 크기·재현율 | AP_S/M/L, AR_S/M/L, AR@1/10/100 | [PNG](../outputs/evaluation_runs/20261101_054559/cpu_object_scale_metrics.png) · [SVG](../outputs/evaluation_runs/20261101_054559/cpu_object_scale_metrics.svg) |
| CPU 점수·RPN 후보 진단 | score 0.5 고정 P/R, RPN R@100/300 at IoU 0.5/0.75 | [PNG](../outputs/evaluation_runs/20261101_054559/cpu_recall_diagnostics.png) · [SVG](../outputs/evaluation_runs/20261101_054559/cpu_recall_diagnostics.svg) |
| CPU 단계·후보 수 지연 | module hook 단계 시간과 RPN test cap 100/300 latency | [PNG](../outputs/evaluation_runs/20261101_054559/cpu_runtime_diagnostics.png) · [SVG](../outputs/evaluation_runs/20261101_054559/cpu_runtime_diagnostics.svg) |
| CPU 저장 공간·연산 | FP32 parameter footprint, 저장 checkpoint 크기, profiler 지원 연산량(부분 집계) | [PNG](../outputs/evaluation_runs/20261101_054559/cpu_model_storage_compute.png) · [SVG](../outputs/evaluation_runs/20261101_054559/cpu_model_storage_compute.svg) |
| CPU 검출 출력량 | 1,000장에 반환된 총 box 수와 검출이 하나 이상 반환된 이미지 수 | [PNG](../outputs/evaluation_runs/20261101_054559/cpu_detection_volume.png) · [SVG](../outputs/evaluation_runs/20261101_054559/cpu_detection_volume.svg) |
| CPU 원시 IoU 진단 | per-image 최고 IoU 기반의 비표준 중첩 지표(참고용) | [PNG](../outputs/evaluation_runs/20261101_054559/cpu_raw_overlap_diagnostics.png) · [SVG](../outputs/evaluation_runs/20261101_054559/cpu_raw_overlap_diagnostics.svg) |
| 별도 CPU latency 기록 | 16장 probe와 Faster R-CNN 단일 이미지 probe를 1,000장 평가의 latency probe와 분리해 표시 | [PNG](../outputs/evaluation_runs/20261101_054559/cpu_latency_separate_runs.png) · [SVG](../outputs/evaluation_runs/20261101_054559/cpu_latency_separate_runs.svg) |
| v2 GPU 단계 지연 | RTX 4090에서 기록한 transform·backbone·RPN·RoI heads의 CUDA 이벤트 중앙값 | [PNG](figures/lite_rcnn_v2_gpu_stage_latency.png) · [SVG](figures/lite_rcnn_v2_gpu_stage_latency.svg) |

## 실제 이미지 단위 추론 시각화

구조도는 연산 흐름을 설명하고, 아래 스크립트는 실제 입력 한 장에서 계산된 결과를 보여준다. v2와 v3에 같은 이미지를 넣어 입력/변환, backbone·pyramid 활성화 오버레이, RPN 점수·박스 보정 heatmap, proposal 상자, proposal crop과 RoIAlign 7×7 활성화, RoI 임베딩, 최종 NMS 전 class probability, 최종 검출 상자와 4단계 overview를 저장할 수 있다. 활성화 오버레이는 위치별 채널 절대값 평균으로 계산하며, 시각화 스크립트는 CUDA 실행을 요구한다.

실행 파일: [`scripts/visualize_lite_rcnn_inference.py`](../scripts/visualize_lite_rcnn_inference.py). 이 스크립트는 결과를 생성하는 도구이며, 아직 생성된 산출물처럼 인용하지 않는다.

```powershell
python scripts/visualize_lite_rcnn_inference.py --image <이미지_경로> --device cuda
```

실제 추론 단계 계측값은 v2 RTX 4090 기록만 있어 해당 그림에만 표시했다. v3의 같은 조건 프로파일이 없으므로 단계별 속도 그래프를 두 모델 비교로 해석하지 않는다. 재생성 명령은 `python docs/tools/plot_v2_stage_profile.py`이다.

## 측정 범위와 주의점

- CPU 단계별 시간은 `evaluation.json`에서 module forward hook으로 따로 잰 중앙값이다. 모듈 간 시간은 end-to-end 지연과 같지 않으며 합산하지 않는다. Faster R-CNN의 backbone hook은 ResNet-FPN을 함께 포함하지만, Lite의 backbone hook은 neck과 분리된 backbone body다. Faster R-CNN에는 BiFPN이 없어 해당 항목은 N/A다.
- RPN proposal cap 그래프는 cap을 바꾼 latency만 비교한다. 각 cap별 AP를 다시 평가하지 않았으므로 정확도·속도 trade-off 그래프로 읽지 않는다.
- Profiler 연산량은 지원되는 Conv2d/MatMul 연산만 합산한다. ROIAlign, NMS 등 빠진 연산이 있어 전체 FLOPs로 단정하지 않는다.
- 원시 IoU와 검출 box 개수는 `outputs/comparison_runs/val1000_cpu/`의 구형 JSON 기록에 담긴 진단값이다. 이 파일들에는 장치 메타데이터가 없으며, 원시 IoU 값은 이미지마다 반환된 box 전체 중 최고 중첩값이라 COCO AP/AR을 대신하지 않는다.
- CPU와 GPU latency 기록은 장치, 이미지 수, 반복 수가 다른 결과이므로 서로 섞지 않는다. CPU 평가 파일과 시각화 출처, 제외한 기록의 근거는 [CPU 시각화 점검표](CPU_VISUALIZATION_AUDIT.md)에 정리했다.
- 클래스별 AP 기록이 없어 class-wise 그래프는 만들지 않았다. 측정하지 않은 지연시간이나 연산량은 예상치로 그리지 않는다.

구조·채널·anchor 계산 근거는 [코드 기반 아키텍처 상세](LITE_RCNN_V2_V3_ARCHITECTURE_EVIDENCE.md)를 참고한다. 학습 곡선과 평가 그래프는 모델 구조 도식과 구분해 실험 결과 그림으로 사용한다.
