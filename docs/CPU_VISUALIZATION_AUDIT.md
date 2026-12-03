# CPU 평가 자료 시각화 점검

최종 확인: 2026-12-04

이 점검은 저장소의 `outputs/`, 평가 스크립트, 보고서에서 CPU 성능과 관련된 기록을 찾아 기존 그림 및 신규 그림과 대조한 결과다. 비교 가능한 주 결과는 `outputs/evaluation_runs/20261101_054559/evaluation.json`과 `summary.csv`에 저장된 COCO val2017 공통 1,000장(seed 42), 640px, batch 1, FP32 평가다.

## 기존 그림

| 파일 | 포함된 CPU 정보 |
|---|---|
| `outputs/evaluation_runs/20261101_054559/cpu_three_model_comparison.png` | AP@[.50:.95], AP50, AP75, 1,000장 평가 루프 시간, 단일 이미지 latency p50/p95, parameter 수 |
| `outputs/evaluation_runs/20261101_054559/cpu_paper_metrics.png` | AP@[.50:.95], AP50, 1,000장 전체 루프 시간 |

이 두 파일은 유지했다. FPS는 latency p50에서 계산한 값이라 별도 그림을 중복 생성하지 않았다.

## 추가한 CPU 시각화

모든 그림은 PNG와 SVG로 만들었다. 그림 생성 코드는 `scripts/plot_cpu_diagnostics.py`이며 원본 모델 구현은 수정하지 않았다.

| 그림 | 시각화한 값 | 원본 |
|---|---|---|
| `cpu_object_scale_metrics` | AP_S/M/L, AR_S/M/L, AR@1/10/100 | 공통 1,000장 평가 JSON |
| `cpu_recall_diagnostics` | score ≥ 0.5 기준 precision/recall; RPN R@100/300 at IoU 0.50/0.75 | 공통 1,000장 평가 JSON |
| `cpu_runtime_diagnostics` | Backbone/BiFPN/RPN/RoI hook 시간; RPN test proposal cap 100/300에 따른 p50 | 공통 1,000장 평가 JSON |
| `cpu_model_storage_compute` | FP32 parameter 저장량, v2/v3 checkpoint 파일 크기, profiler-supported 연산량 | 공통 1,000장 평가 JSON |
| `cpu_latency_separate_runs` | 이전 16장 probe, 공통 평가의 latency probe, Faster R-CNN 1장 전용 probe의 p50/p95 | `comparison_runs/cpu_val2017/`, `cpu_faster_rcnn_probe.json`, 공통 평가 JSON |
| `cpu_detection_volume` | 총 반환 box 수, 하나 이상의 box를 반환한 이미지 수 | `comparison_runs/val1000_cpu/*.json` |
| `cpu_raw_overlap_diagnostics` | per-image 최고 IoU 및 해당 최고 IoU가 0.5 이상인 이미지 수 | `comparison_runs/val1000_cpu/*.json` |

신규 그림은 모두 `outputs/evaluation_runs/20261101_054559/` 아래에 있다. CPU 관련 시각화의 전체 인덱스는 `LITE_RCNN_VISUALIZATION_GUIDE.md`를 참고한다.

## 기록 간 중복 및 제외 사유

- `outputs/comparison_runs/val1000_cpu/*.json`의 AP/AP50/AP75 및 크기별 AP는 공통 1,000장 평가와 정확히 일치한다(seed도 42). 새 정확도 그림을 중복으로 만들지 않고, 이 레코드에만 있는 출력 box 수와 원시 IoU 진단을 별도 그림으로 만들었다. 해당 JSON에는 장치 필드가 없으므로 두 그림에 이 제한을 명시했다.
- `outputs/comparison_runs/cpu_val2017/`은 처음 정렬된 16장, 5 warm-up, 30회 측정의 지연시간 기록이다. `REPORT.md`의 5,000장 예상 시간은 p50을 곱한 선형 추정이지 CPU에서 5,000장을 실제 측정한 값이 아니다. 추정치는 실측 그림에 넣지 않고, 16장 latency는 공통 평가의 latency와 분리해 표시했다.
- `cpu_faster_rcnn_probe.json`은 Faster R-CNN 한 장만 대상으로 2 warm-up, 10회 측정한 기록이다. 별도 probe 점으로 표시하고 3모델 비교 결과로 취급하지 않았다.
- `comparison_runs/20261020_012754/` 및 `20261031_144558/`는 CPU 장치로 기록되지 않았다. CPU 그래프에 포함하지 않았다.
- `evaluation_runs/20261101_052008/`은 CUDA 측정이고 `20261101_053245/`는 전체 5,000장 CUDA 평가다. 기존 GPU 그림을 유지하고 CPU 집계에 섞지 않았다.
- `coco_4090_v2/profile_20261028.json`은 RTX 4090 CUDA 프로파일이다. 파일 안의 `self_cpu_ms`와 `cpu_call_ms_median`은 CUDA 실행과 함께 기록한 호스트/프로파일러 CPU 구간이지 CPU-only 모델 추론시간이 아니다. CPU-only latency와 합치지 않았다.
- `research_smoke/history.jsonl`, `research_spatial_smoke/history.jsonl`, `continuous_smoke/round_001/history.jsonl`, `continuous_smoke/round_002/history.jsonl`, `roi_head_ablation/{gap,spatial}/history.jsonl`, `roi_head_ablation_200x500/gap/history.jsonl`도 확인했다. 1~2 epoch의 파이프라인·헤드 실험 기록이며 검증 범위는 16장 또는 500장, 기록된 AP는 모두 0이다. 학습 손실 숫자는 존재하지만 수렴 곡선이나 유효한 모델 비교로 볼 수 없어 성능 그림에는 넣지 않고 이 점검표에 기록했다.
- 구형 CPU comparison JSON의 `max_detection_score`는 세 모델 모두 거의 1에 가까운 단일 최댓값이라 유의미한 성능 비교축으로 쓰지 않았다. 최고 IoU 진단은 그림에 넣되, 점수 cutoff가 적용되지 않은 이미지별 최대 중첩값이므로 COCO AP/AR처럼 해석하지 않도록 주석했다.
- CPU 검증의 category별 AP 기록은 없다. class-wise AP 그래프는 생성할 원자료가 없다.

## 지표 해석

- AP_S/M/L과 AR_S/M/L, AR@1/10/100은 COCO 평가값이다.
- Precision/Recall은 평가 코드의 별도 operating-point 지표다: score ≥ 0.5, class-aware greedy matching, IoU ≥ 0.5. COCO AP와 같은 지표가 아니다.
- Proposal recall은 RoI 검출 결과가 아니라 RPN이 내보낸 상위 100/300 후보의 recall이다. 이미지 안에 GT box가 존재하는 986장에 대해 평균했다.
- 단계별 latency는 각 모듈 경계에서 반복 측정한 hook 중앙값이며 독립 계측값이다. 단계 값을 합산해 end-to-end latency로 해석하지 않는다. Faster R-CNN의 `backbone` hook에는 ResNet-FPN 전체가 포함되지만 Lite의 backbone hook은 neck을 제외한 body를 측정한다. Faster R-CNN은 BiFPN이 없어 해당 칸이 N/A다.
- profiler 연산량은 torch.profiler가 지원한 Conv2d/MatMul만 집계한다. ROIAlign/NMS 및 지원되지 않는 연산이 빠질 수 있으므로 총 FLOPs라고 부르지 않는다.
- `model_state_size_MB_fp32`는 parameter 수 × 4 bytes로 산출한 FP32 parameter tensor 크기다. 저장 checkpoint 파일 크기와 다른 값이며 Faster R-CNN checkpoint 파일 크기는 해당 결과에 기록되지 않았다.
