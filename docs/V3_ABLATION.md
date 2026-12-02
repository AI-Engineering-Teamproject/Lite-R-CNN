# Lite R-CNN v3: 증류와 백본 초기화 어블레이션

## 설계

기준은 `configs/coco_v3.yaml`이다. COCO train2017 전체와 val2017 전체, 이미지 크기 640, 학습/검증 배치 4, 48 epochs, AdamW 학습률 1e-4, weight decay 1e-4, warmup 1,000 steps, milestones 32/42, gamma 0.1, 수평 뒤집기 확률 0.5, seed 42, CUDA AMP 및 매 epoch 공식 COCO bbox 평가를 사용한다. 기존 v3 학습 당시 코드가 dirty 상태였으므로 A를 포함해 현재 코드로 재학습한다.

| 모델 | 백본 초기화 | 특징 증류 | RoI 분류 증류 |
|---|---|---:|---:|
| A | v2 `best.pth` | 0.5 | 1.0 |
| B | v2 `best.pth` | 0 | 0 |
| C | v2 `best.pth` | 0.5 | 0 |
| D | v2 `best.pth` | 0 | 1.0 |
| E | ImageNet MobileNetV3 | 0.5 | 1.0 |

A~D는 v2의 `backbone.body.features.*` 전체만 로드하고 FPN, RPN, RoI 헤드는 새로 초기화한다. E는 torchvision `MobileNet_V3_Large_Weights.IMAGENET1K_V2`를 사용한다. 0인 증류 손실의 경로는 계산하지 않으며 B에서는 교사를 생성하지 않는다. 교사는 고정되고 특징 증류 어댑터는 학습 및 체크포인트 저장 대상이다.

선택적 교사·어댑터 생성이 같은 seed의 데이터 셔플에 영향을 주지 않도록 모델 생성 후 학습 RNG를 다시 설정한다. 이는 기존 v3 대비 추가한 재현성 변경이다. 같은 seed가 모든 CUDA 연산의 비트 단위 결정성을 보장하지는 않는다.

## 준비와 실행

저장소 루트에서 실행한다. 설정에 명시된 `data/coco/...`에 전체 COCO train2017/val2017 이미지와 annotation을 준비하고 CUDA 호환 PyTorch/torchvision과 pycocotools를 설치한다. 기존 v2 체크포인트 SHA-256은 `aae85de5ecd901f84ad02d802316617bdb9a2403b9877b3a40d6e31908ed2a74`다. 동일한 GPU, 소프트웨어, 데이터, 코드로 다섯 실험을 실행하고 실행 중 코드를 수정하지 않는다.

```bash
source .venv/bin/activate  # CUDA용 환경을 준비한 경우 해당 환경 사용
export TORCH_HOME=/workspace/torch-cache
python -c 'from torchvision.models import MobileNet_V3_Large_Weights as M; from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights as F; [w.get_state_dict(progress=True, check_hash=True) for w in (M.DEFAULT, F.COCO_V1)]'
for model in A B C D E; do
  python scripts/run_v3_ablation.py "$model" --seed 42 --device cuda || break
done
```

출력은 `outputs/ablation_v3/seed_42/{A,B,C,D,E}`에 분리되며, 이미 존재하는 디렉터리는 덮어쓰지 않는다. 설정, 코드 revision/status와 소스 스냅샷 및 해시, 체크포인트와 annotation 해시, 이미지 파일명·크기 목록 해시, 환경, checkpoint, history를 기록한다. 이미지 목록 해시는 이미지 내용 해시가 아니므로 원본 COCO 배포본을 확인해야 한다. 실행별 manifest에서 동일한 코드·데이터·환경인지 대조한다.

유효한 `last.pth`가 있는 경우 동일한 코드, 데이터, 교사 가중치 및 환경을 확인한 뒤 재개한다. optimizer, scheduler, scaler, RNG 및 활성 어댑터가 복원된다. 교사는 checkpoint에 포함되지 않으므로 manifest에 기록된 같은 파일을 유지해야 한다.

```bash
python scripts/train.py --resume outputs/ablation_v3/seed_42/A/last.pth
# 추가 반복 예시: 전체 데이터 및 동일 설정에서 다른 seed 사용
python scripts/run_v3_ablation.py A --seed 43 --device cuda
python scripts/run_v3_ablation.py B --seed 43 --device cuda
```

`history.jsonl`의 `training_seconds`는 epoch 학습 loop, `validation_seconds`는 검증 시간이며 초기 로드 및 checkpoint 쓰기는 제외한다. epoch 시간을 합산해 같은 장치에서 A−B, C−B, D−B를 비교한다. 증류 추가 비용에는 교사 계산과 어댑터 비용이 함께 포함된다.

## 평가와 보고

최고 validation AP@[.50:.95]를 선택한 `best.pth`의 선택 epoch와 AP, AP50, AP75, AP-small/medium/large를 기록한다. 동률은 처음 나온 epoch를 선택한다. 아래 명령은 동일 이미지·장치에서 배치 1, FP32 추론 시간과 파라미터 수도 기록한다. 기존 평가 파일을 덮어쓰므로 최초 측정에서 사용한다.

```bash
for model in A B C D E; do
  dir="outputs/ablation_v3/seed_42/$model"
  python scripts/evaluate_coco.py --model light_rcnn --weights "$dir/best.pth" --device cuda --output "$dir/validation.json"
  python scripts/benchmark.py --weights "$dir/best.pth" --device cuda --size 640 --source data/coco/images/val2017 --image-count 64 --warmup 50 --iterations 200 --output "$dir/latency.json"
done
```

추론 시간은 메모리에 적재된 같은 64장에 대한 모델 호출로, resize·정규화, 검출과 NMS를 포함하고 디코딩과 파일 읽기는 제외한다. 학습용 교사와 어댑터는 포함하지 않는다. 동일 장치에서 다른 부하 없이 측정한다.

| 모델 | best epoch | AP | AP50 | AP75 | AP-small | AP-medium | AP-large | p50/p95 | 파라미터 | 학습 시간 |
|---|---|---|---|---|---|---|---|---|---|---|
| A–E | 미실행 | — | — | — | — | — | — | — | — | — |

A−B는 증류 전체, C−B는 특징 증류만, D−B는 RoI 증류만의 효과, A−E는 두 증류를 사용한 조건에서 초기화 차이를 나타낸다. 상호작용은 A−C−D+B로 살펴볼 수 있다. 단일 seed만으로 일반적인 효과를 단정하지 말고 반복 seed별 차이와 범위를 함께 보고한다. val2017은 매 epoch 선택에 사용하므로 독립 test가 아니다. 최종 독립 test는 별도 고정된 라벨 보유 split 또는 COCO test-dev 공식 서버 결과로 구분하며 선택·튜닝에 사용하지 않는다.

## 동작 확인 및 한계

2026-11-17, 기준 revision `26a03bac0043a7d97d97c3da0ab584b77e81e958`의 수정 작업 트리, Python 3.12, torch 2.8.0+cpu, torchvision 0.23.0+cpu 환경에서 실제 v2·ImageNet·COCO 교사 가중치와 합성 이미지 2장으로 A~E 학습, 검증, best/last 저장 및 epoch 2 재개를 확인했다. 합성 검사는 64px, 배치 2, CPU, AMP off, workers 0을 사용한 기능 검사이며 성능 결과가 아니다. 각 손실 경로, 어댑터, 교사 고정을 확인했고 v2 및 ImageNet 백본 텐서 308개와 백본 외 텐서 65개를 검사했다. 전체 COCO와 CUDA가 없어 전체 학습과 독립 test는 실행하지 않았다.
