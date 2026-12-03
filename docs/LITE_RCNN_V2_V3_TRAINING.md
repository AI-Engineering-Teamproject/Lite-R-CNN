# Lite R-CNN v2·v3 학습 과정 상세 설명

> 이 문서는 저장소의 학습 코드, 모델 구현, YAML 설정 및 저장된 RTX 4090 학습 결과를 대조해 작성했다. 코드나 실행 기록에 없는 값을 논문 원문이나 일반적인 Faster R-CNN 설정에서 가져와 우리 실험의 값처럼 쓰지 않는다. **구현에 명시된 내용**, **실행 설정**, **실험 결과**, **기록되지 않은 내용**을 구분한다.

## 1. 문서 범위와 확인 기준

이 문서는 Lite R-CNN v2와 v3의 학습 데이터 준비부터 손실 계산, optimizer 업데이트, validation, checkpoint 저장과 재개까지를 설명한다. 추론 구조의 전체 세부 계층 목록은 [v3 전체 구현 설명](lite_rcnn_v3/LITE_RCNN_V3_FULL.md)을 참고한다.

확인에 사용한 주요 자료는 다음과 같다.

- 학습 실행·손실 합산·optimizer·scheduler·checkpoint: [`scripts/train.py`](../scripts/train.py)
- COCO 입력·target 생성·증강: [`src/light_rcnn/data.py`](../src/light_rcnn/data.py)
- v2 모델·RPN·RoI 구성: [`src/light_rcnn/model/detector.py`](../src/light_rcnn/model/detector.py)
- v2 MobileNetV3·BiFPN 계층: [`src/light_rcnn/model/layers.py`](../src/light_rcnn/model/layers.py)
- v3 모델·FPN·RPN·RoI 구성: [`src/light_rcnn/model/v3.py`](../src/light_rcnn/model/v3.py)
- 증류 teacher와 feature/logit 손실: [`src/light_rcnn/distillation.py`](../src/light_rcnn/distillation.py)
- COCO AP 계산: [`src/light_rcnn/evaluation.py`](../src/light_rcnn/evaluation.py)
- 실행 설정: [`configs/coco.yaml`](../configs/coco.yaml), [`configs/coco_v3.yaml`](../configs/coco_v3.yaml)
- 보관된 실행 설정과 결과: [`outputs/coco_4090_v2/`](../outputs/coco_4090_v2/), [`outputs/coco_4090_v3/`](../outputs/coco_4090_v3/)

### 1.1 Faster R-CNN 논문 인용문과 우리 구현의 차이

제공된 Faster R-CNN 논문 발췌에는 anchor positive/negative 기준, RPN mini-batch 256개, `Ncls`, `Nreg`, `λ=10` 등의 구체적인 값이 나온다. **그 수치를 Lite R-CNN v2·v3의 설정으로 간주하면 안 된다.** 이 저장소는 `torchvision.models.detection.FasterRCNN`을 기반으로 하며, 프로젝트 코드에서 지정한 값 이외의 anchor matching, sampler, 손실 정규화와 box coder 세부사항은 사용 중인 TorchVision 구현에 위임한다. RTX 4090 실행 기록에는 TorchVision 버전이 남아 있지 않아 그 실행의 모든 상속 기본값을 수치로 복원할 수 없다.

이 프로젝트 설정에서 직접 확인되는 RPN 관련 값은 anchor 크기/종횡비와 train/test proposal top-k다. `box_batch_size_per_image: 512`는 **RoI box head에 쓰는 sampled proposal 수 설정**이며 RPN anchor mini-batch 크기 256을 뜻하지 않는다. 코드에는 Faster R-CNN 논문 식의 `λ=10`을 지정하지 않는다. v3의 증류 가중치 `feature_weight=0.5`, `roi_kl_weight=1.0`은 서로 다른 보조 손실의 가중치다.

## 2. 학습 설정 비교

아래 표는 기본 설정과 보관된 전체 COCO 실행 기록을 함께 요약한다. `configs/coco.yaml`은 v2 설정이고 `configs/coco_v3.yaml`은 v3 설정이다. 실제 run 폴더의 `config.yaml`은 해당 실행에 저장된 설정이다.

| 항목 | Lite R-CNN v2 | Lite R-CNN v3 |
|---|---:|---:|
| 학습 split | COCO 2017 train, 118,287장 | COCO 2017 train, 118,287장 |
| 검증 split | COCO 2017 val, 5,000장 | COCO 2017 val, 5,000장 |
| 입력 크기 설정 | 640 | 640 |
| batch size / validation batch size | 8 / 4 | 4 / 4 |
| DataLoader workers | 8 | 8 |
| random seed | 42 | 42 |
| 총 epoch | 36 | 48 |
| optimizer | AdamW | AdamW |
| 초기 learning rate | `2e-4` | `1e-4` |
| weight decay | `1e-4` | `1e-4` |
| warmup steps | 500 | 1,000 |
| LR milestones / gamma | 24, 32 / 0.1 | 32, 42 / 0.1 |
| CUDA mixed precision | 설정 on; CUDA에서 활성 | 설정 on; CUDA에서 활성 |
| max gradient norm | 10 | 10 |
| 좌우 반전 확률 | 0.5 | 0.5 |
| RoI sampled proposals / image | 512 | 512 |
| teacher distillation | 사용 안 함 | 사용 |
| MobileNetV3 초기화 | TorchVision MobileNetV3-Large pretrained weights 사용 설정 | v2 checkpoint의 MobileNetV3 feature extractor만 초기화 |
| 저장된 최고 validation AP@[.50:.95] | 28.82% (epoch 25) | 26.80% (epoch 42) |

학습 실행 보고서에는 두 run 모두 NVIDIA GeForce RTX 4090, PyTorch `2.7.1+cu128`, CUDA runtime `12.8`, 전체 train/val split 사용으로 기록되어 있다. 프로젝트 manifest는 Python `>=3.10`, PyTorch `>=2.2`, TorchVision `>=0.17`을 요구하고 `train` 선택 의존성에 `pycocotools`를 둔다. 이는 최소 요구 버전일 뿐 RTX 실행의 실제 Python/TorchVision 버전은 아니다. 실제 Python과 TorchVision 실행 버전은 보관된 보고서에 기록되지 않았다. ([v2 결과](../outputs/coco_4090_v2/RESULTS.md), [v3 결과](../outputs/coco_4090_v3/RESULTS.md), [project manifest](../pyproject.toml))

## 3. 입력 데이터와 전처리

### 3.1 COCO annotation을 학습 target으로 만드는 방법

`CocoTensorDataset`은 TorchVision `CocoDetection`을 바탕으로 COCO 이미지와 annotation을 읽는다.

1. 이미지를 RGB 3채널로 변환한다.
2. COCO의 `[x, y, width, height]` 상자를 `[x1, y1, x2, y2]`로 변환한다.
3. `iscrowd=1` annotation은 일반 양성 객체 상자에서 제외한다.
4. width 또는 height가 0 이하인 상자는 제외한다.
5. 클래스에는 COCO의 원래 category ID를 사용한다. 모델 설정의 `num_classes=91`은 background와 COCO category ID 공간을 포함한다.
6. 학습 이미지에는 확률 0.5로 좌우 반전을 적용하고, 상자의 x 좌표도 이미지 폭 기준으로 함께 뒤집는다.
7. `torchvision.transforms.functional.to_tensor`로 이미지를 float tensor `[0, 1]`로 반환한다.

색상 증강, crop, mosaic, mixup은 이 dataset 코드에서 적용하지 않는다. validation dataset에는 좌우 반전을 적용하지 않는다. 이미지 크기가 서로 달라 batch 안의 이미지를 하나의 고정 tensor로 쌓지 않고 `detection_collate`가 이미지와 target을 각각 list로 전달한다. ([dataset 구현](../src/light_rcnn/data.py))

`train_limit: 0`, `val_limit: 0`은 각 split 전체를 뜻한다. 양수 limit을 주면 seed가 지정된 random permutation에서 고정된 subset을 선택한다. DataLoader는 training에서 `shuffle=True`로 배치를 섞고, `workers` 수만큼 worker를 사용한다. CUDA일 때 pin memory를 켠다. subset 학습에서는 코드가 warmup 길이를 `min(configured_warmup, max(1, ceil(train_limit/batch_size)//5))`로 축소한다. 두 기록 run은 train/val limit이 모두 0이라 전체 split을 사용했다.

### 3.2 모델 내부 이미지 transform

두 설정은 `image_size: 640`을 사용하며, 모델 생성 시 TorchVision Faster R-CNN의 `min_size`와 `max_size`에 모두 640을 전달한다. TorchVision transform은 이미지 비율을 유지해 긴 변이 최대 약 640이 되도록 조정한 뒤 모델 기본 mean/std로 normalize하고 batch tensor를 padding한다. 따라서 이 설정은 모든 원본 이미지를 강제로 640×640으로 왜곡한다는 뜻이 아니다. 정확한 padding 내부 기본값은 실행된 TorchVision 버전에 종속된다.

## 4. 학습 forward와 지도학습 손실

v2와 v3는 모두 `FasterRCNN` 기반의 2단계 학습을 한다. backbone과 neck이 만든 특징으로 anchor 기반 RPN이 proposal을 만들고, RoI 단계에서 proposal별 클래스와 상자 보정을 학습한다.

| 학습 경로 | Lite R-CNN v2 | Lite R-CNN v3 |
|---|---|---|
| 특징 추출·융합 | MobileNetV3-Large C3–C5 → 96채널 BiFPN ×2 | MobileNetV3-Large C2–C5 → 64채널 top-down Lite FPN ×1 |
| RPN 특징 | 세 BiFPN 출력 레벨 | P2–P7; P6/P7은 max-pool로 추가 |
| RPN → RoI 후보 | train pre/post-NMS 최대 2,000/1,000 | train pre/post-NMS 최대 2,000/1,000 |
| RoI feature route | RoIAlign 전에 96→64 projection → 7×7 MultiScaleRoIAlign | P2–P5 MultiScaleRoIAlign 7×7 → box head에서 64→32 projection |
| RoI representation | 7×7 adaptive pooling → FC 3,136→256 | 7×7 adaptive pooling → FC 1,568→256 |
| 학습만의 추가 경로 | 기록된 run에서 없음 | 고정 Faster R-CNN ResNet50-FPN teacher → feature/logit KD loss |

이 표는 각 모델이 지도학습 batch에서 실제 거치는 구성이다. v3 teacher는 v3 학생의 RPN을 대체하거나 student proposals를 따로 생성하지 않는다.

```text
이미지 + 정답 상자/클래스
        ↓
모델 transform → backbone + 특징 융합부
        ├── RPN: objectness + anchor box deltas → proposals + RPN losses
        └── proposal sampling → RoIAlign → box head → class logits + box deltas
                                                     ↓
                                             RoI classification/box losses
```

TorchVision RPN과 RoI head가 반환한 손실 딕셔너리는 다음 항목을 포함한다.

| history key | 학습 대상 | 설명 |
|---|---|---|
| `loss_objectness` | RPN | anchor별 물체/배경 objectness 예측 |
| `loss_rpn_box_reg` | RPN | 양성 anchor의 상자 위치 보정 |
| `loss_classifier` | RoI head | sampled RoI의 background/COCO class 분류 |
| `loss_box_reg` | RoI head | sampled 양성 RoI의 class-specific 상자 보정 |

`train.py`는 이 손실값을 합산해 역전파한다.

\[
L_{sup}=L_{objectness}+L_{rpn\_box\_reg}+L_{classifier}+L_{box\_reg}
\]

개별 손실의 label assignment, positive/negative sampling, 내부 reduction/정규화 방식은 TorchVision의 RPN·RoI 구현에서 수행된다. 모델 생성 시 프로젝트는 RPN head와 anchor generator, train/test proposal top-k, RoI sampler 크기 등을 전달하지만 논문 발췌의 모든 수치를 별도로 재구현하지 않는다. 따라서 논문 발췌의 “RPN은 256 anchor를 샘플링하고 λ=10”을 현재 학습 설정이라고 기술하지 않는다.

### 4.1 v2의 anchor와 RPN training 설정

v2는 MobileNetV3-Large의 stride 8/16/32 특징을 BiFPN에 전달하고, 세 출력 레벨에 anchor generator를 적용한다. 설정된 크기 그룹은 `[16, 32, 64]`, `[64, 128, 256]`, `[128, 256, 512]`이며, 각 레벨에서 종횡비 `0.5`, `1.0`, `2.0`을 사용한다. 따라서 각 위치마다 크기 3개와 비율 3개의 조합, 즉 9개 anchor가 생성된다. 구현은 anchor-free가 아니다. ([v2 config](../configs/coco.yaml), [v2 model](../src/light_rcnn/model/detector.py))

v2 constructor는 학습 중 RPN pre-NMS top-k를 각 feature level에서 최대 2,000, post-NMS proposal 상한을 이미지당 1,000으로 설정한다. RoI head의 proposal sampling 상한은 이미지당 512다. 이 세 수치는 각각 RPN 사전 후보, RPN 후처리 proposal, RoI 학습 proposal을 가리키며 서로 대체되는 값이 아니다.

### 4.2 v3의 anchor와 RPN training 설정

v3의 P2–P7 여섯 레벨에 anchor 크기 `[8]`, `[16]`, `[32]`, `[64]`, `[128]`, `[256]`을 하나씩 둔다. 모든 레벨은 종횡비 `0.5`, `1.0`, `2.0`을 사용하므로 각 위치에 3개 anchor가 생성된다. 학습 중 RPN pre-NMS top-k는 레벨별 최대 2,000, post-NMS proposal은 이미지당 최대 1,000이며, RoI proposal sampling 상한은 이미지당 512다. ([v3 config](../configs/coco_v3.yaml), [v3 model](../src/light_rcnn/model/v3.py))

v3 FPN의 P2–P5는 RoIAlign과 RPN 입력에 사용하고, 추가 max-pool로 만든 P6/P7은 RPN에만 사용한다. proposal 수 제한은 RPN 학습 연산을 제한하는 값이지 최종 반환 객체 개수 설정이 아니다.

## 5. v2 학습 절차와 초기화

### 5.1 초기화

새 v2 run은 `light_rcnn_from_config`가 v2 모델을 만든다. `configs/coco.yaml`은 `model.pretrained: true`이므로 MobileNetV3-Large의 TorchVision pretrained backbone weights를 요청한다. BiFPN, RPN, RoIAlign 전 projection, RoI box head와 predictor는 v2 모델 구성에 따라 새로 만들어진다. 실제 4090 run 설정은 `outputs/coco_4090_v2/config.yaml`에서 확인할 수 있다.

### 5.2 학습 손실

실제 v2 run은 `distillation.enabled: false`다. 따라서 각 batch의 최종 손실은 네 가지 Faster R-CNN 지도학습 손실의 합이다.

\[
L_{v2}=L_{sup}
\]

v2 설정 파일에는 teacher 정보와 증류 가중치 칸이 있어도 `enabled: false`이면 `DistillationTrainer`를 생성하지 않고 teacher forward도 실행하지 않는다. 즉 v2의 기록된 학습은 Faster R-CNN 교사 증류를 사용한 run이 아니다.

학습 코드 자체는 v2에 증류를 켜는 실험도 지원한다. `--distill` 또는 config의 `distillation.enabled: true`를 사용하면 student의 BiFPN 출력 세 레벨(코드 키 `0/1/2`, stride 8/16/32)을 teacher FPN 키 `1/2/3`과 대응시키고, 학습 adapter로 96→256 채널을 맞춘 feature loss와 같은 student-sampled RoI의 logits KL loss를 더한다. v2 config의 증류 가중치 칸은 feature `1.0`, RoI KL `1.0`, temperature `2.0`이다. `--distill-roi-only`는 feature loss를 끄고 RoI-logit 항만 켜는 옵션이다. **이 옵션 경로가 코드에 있다는 사실은 저장된 v2 학습이 증류를 사용했다는 뜻이 아니며**, 보관된 v2 run은 KD off다.

### 5.3 저장된 v2 전체 학습 결과

`outputs/coco_4090_v2/RESULTS.md`는 36/36 epoch 완료, train 118,287장, validation 5,000장, batch 8, validation batch 4, AMP 사용으로 기록한다. 최고 AP@[.50:.95]는 epoch 25의 28.82%였고, epoch 36 AP는 28.48%다. 해당 결과의 epoch별 손실·AP 기록은 [`history.jsonl`](../outputs/coco_4090_v2/history.jsonl)에 보관되어 있다.

## 6. v3 학습 절차와 지식 증류

### 6.1 학생 모델 초기화

기록된 v3 학습은 다음처럼 v2 checkpoint를 전달했다.

```bash
python scripts/train.py --config configs/coco_v3.yaml --device cuda --init-backbone outputs/coco_4090_v2/best.pth
```

`--init-backbone`은 입력 checkpoint의 `backbone.body.features.*` 중 이름과 shape가 맞는 모든 MobileNetV3 feature extractor tensor만 v3 학생에 복사한다. v2의 BiFPN, RPN, RoI projection/head/predictor는 v3 구조와 다르므로 초기화 대상으로 복사하지 않는다. v3 Lite FPN, RPN, RoI head와 predictor는 v3 새 모델에 만들어진 상태에서 학습된다. 이 초기화 방식은 v3 저장 config에도 `mobilenet_v3_backbone_only`로 기록되어 있다. ([초기화 코드](../scripts/train.py), [v3 run config](../outputs/coco_4090_v3/config.yaml))

### 6.2 teacher와 student가 수행하는 연산

v3 config는 COCO_V1 가중치를 사용하는 ResNet50-FPN Faster R-CNN을 teacher로 지정한다. teacher는 `eval()` 상태이고 `requires_grad_(False)`로 고정된다. 학생과 teacher는 동일한 `num_classes=91`을 사용한다.

한 학습 batch에서 수행되는 순서는 다음과 같다.

1. 학생 Faster R-CNN transform이 이미지와 target을 resize/normalize/pad한다.
2. 학생 MobileNetV3-Large C2–C5와 Lite FPN이 P2–P5를 계산하고 P6/P7도 만든다.
3. 학생 RPN이 P2–P7 특징으로 proposals와 RPN 손실을 계산한다.
4. 학생 RoI head가 proposal을 학습용으로 선택하고 RoIAlign/box head/predictor에서 분류 logits와 box regression을 계산한다.
5. teacher는 같은 변환 이미지 tensor에서 ResNet50-FPN 특징을 계산한다. teacher RPN은 호출하지 않는다.
6. teacher RoI head는 학생이 선택한 동일한 proposals에 대해 class logits를 계산한다.
7. 학생 지도학습 손실에 feature loss와 RoI-logit KL loss를 더해 역전파한다.

```text
같은 batch → 학생 transform → 학생 MobileNetV3 + Lite FPN + RPN + sampled RoI head
                                      ├── Faster R-CNN 지도학습 손실
                                      ├── P2–P5 feature 비교 ─┐
                                      └── student RoI logits ─┼→ 총 손실 → student/adapter 업데이트
같은 변환 tensor → 고정 ResNet50-FPN teacher backbone + 동일 student RoIs → teacher logits ─┘
```

teacher 네트워크 객체 자체가 생성되기는 하지만 `DistillationTrainer.forward`에서는 teacher RPN을 실행하지 않는다. teacher는 학습 시 보조 손실을 만드는 데만 쓰이며 validation/inference는 학생 모델만 사용한다. ([증류 trainer](../src/light_rcnn/distillation.py))

### 6.3 Feature-map 증류

v3에서 student 증류 대상은 원본 backbone의 C2–C5가 아니라 **Lite FPN을 지난 P2–P5 출력**이다. 이 네 레벨은 teacher ResNet50-FPN의 stride 4/8/16/32 특징에 대응한다.

1. 학습 가능한 `1×1 Conv2d` adapter가 학생 특징의 64채널을 teacher backbone의 출력 폭인 256채널에 대응시킨다.
2. teacher 특징의 spatial 크기가 학생 특징과 다르면 bilinear interpolation으로 맞춘다.
3. 채널 축에서 각각 `F.normalize(..., dim=1)`을 적용한다.
4. 정규화 특징 사이에 Smooth L1 loss를 계산한다.
5. 네 레벨 손실을 평균하고 `feature_weight=0.5`를 곱한다.

v3의 실제 feature 항은 다음과 같다.

\[
L_{feature}=0.5\times\frac{1}{4}\sum_{l\in\{P2,P3,P4,P5\}}
\operatorname{SmoothL1}(\operatorname{Norm}(A_l(F^s_l)),\operatorname{Norm}(F^t_l))
\]

여기서 `A_l`은 학습 가능한 student channel adapter다. teacher 특징에는 gradient를 전달하지 않는다.

### 6.4 RoI 분류-logit 증류

teacher와 student는 RPN이 별도로 만든 제안 상자를 비교하는 것이 아니다. **학생 RoI head가 학습을 위해 선택한 동일한 RoI proposals**를 양쪽 RoI head에 입력한다. 양쪽 predictor에서 얻은 91개 클래스 logits에 temperature `T=2.0`을 적용하고 KL divergence를 계산한다. 구현은 KL 결과에 `T²`를 곱한 다음 `roi_kl_weight=1.0`을 곱한다.

\[
L_{roiKD}=1.0\times T^2\,KL(\operatorname{softmax}(z_t/T)\;||\;\operatorname{softmax}(z_s/T)),\quad T=2.0
\]

teacher box-regression 결과는 증류하지 않는다. RoI loss는 classification logits 분포만 모방한다.

### 6.5 v3 총 손실과 gradient 흐름

실제 v3 run의 총 손실은 다음 항목을 합산한다.

\[
L_{v3}=L_{objectness}+L_{rpn\_box\_reg}+L_{classifier}+L_{box\_reg}
+0.5L_{feature}+1.0L_{roiKD}
\]

코드가 `loss_kd_feature`와 `loss_kd_roi` history 값을 기록하기 전에 각 증류 항에 config 가중치를 이미 곱한다. `loss_total`은 지도 손실과 가중된 증류 손실을 모두 합한 값이다. gradient는 student와 feature adapter에 전달된다. teacher parameter는 frozen/no-grad라 업데이트되지 않는다.

### 6.6 저장된 v3 전체 학습 결과

`outputs/coco_4090_v3/RESULTS.md`는 48/48 epoch 완료, train 118,287장, validation 5,000장, batch 4, validation batch 4, AMP 사용 및 증류 enabled로 기록한다. 최고 AP@[.50:.95]는 epoch 42의 26.80%이며, epoch 48 AP는 26.76%다. epoch별 KD loss를 포함한 기록은 [`history.jsonl`](../outputs/coco_4090_v3/history.jsonl)에 있다.

v2와 v3는 구조·anchor 설정·batch size·학습률·epoch 수·증류 사용 여부가 다르다. 그러므로 두 run의 AP 차이만으로 지식 증류가 정확도를 낮추거나 높였다고 인과 해석할 수 없다. 증류 자체의 효과를 확인하려면 v3 구조/데이터/seed/optimizer/학습 일정을 고정하고 `distillation.enabled`만 바꾼 대조 run이 필요하다.

## 7. Optimizer, learning rate, AMP와 gradient 처리

### 7.1 Optimizer

`train.py`는 `requires_grad=True`인 parameter에 AdamW를 적용한다. v2에서는 학생 모델 parameter, v3에서는 학생 모델과 feature adapter parameter가 optimizer 대상이다. v3 teacher는 frozen이므로 optimizer parameter 목록에서 제외된다. config가 정하는 값은 초기 learning rate와 weight decay이며 AdamW의 나머지 옵션은 Torch/PyTorch 기본값을 쓴다.

| 항목 | v2 | v3 |
|---|---:|---:|
| Optimizer | AdamW | AdamW |
| Initial LR | 0.0002 | 0.0001 |
| Weight decay | 0.0001 | 0.0001 |

### 7.2 Warmup과 milestone scheduler

LambdaLR는 **optimizer update마다** 호출된다. 처음 `warmup_steps` update 동안 factor는 `(step+1)/warmup_steps`에 따라 최대 1까지 증가한다. 이후 설정된 milestone epoch의 `milestone × len(train_loader)` update 경계마다 LR에 `gamma=0.1`을 한 번씩 곱한다.

- v2: warmup 500 update, milestone 24·32, gamma 0.1. 결과 보고서에서는 epoch 25와 33부터 LR이 각각 `2e-5`, `2e-6`으로 기록된다.
- v3: warmup 1,000 update, milestone 32·42, gamma 0.1. 결과 보고서에서는 epoch 33과 43부터 LR이 각각 `1e-5`, `1e-6`으로 기록된다.

### 7.3 AMP와 gradient clipping

설정의 `amp: true`는 CUDA에서만 켜진다. CUDA 학습은 autocast와 GradScaler를 사용한다. CPU에서는 `amp_enabled`가 false이므로 FP32로 실행된다. 역전파 후 scaler를 unscale하고 gradient norm을 10으로 clip한 다음 optimizer/scheduler step 경로를 밟는다. loss가 non-finite면 학습을 중단한다. AMP에서 gradient norm이 non-finite이면 해당 batch의 update와 scheduler step을 건너뛰고 scaler를 갱신한다. 따라서 history의 `global_step`은 단순 loader batch 누적 수와 다를 수 있다. 코드상 이 값은 finite-gradient check를 통과해 `scaler.step`/`scheduler.step` 경로까지 진행한 횟수다.

### 7.4 Seed와 재현성 범위

seed는 42다. `seed_everything`은 Python `random`, NumPy, PyTorch CPU와 CUDA RNG를 설정한다. subset 선택은 seed가 지정된 별도 Torch generator를 써서 train RNG 상태와 분리한다. 코드에서 deterministic kernel 모드를 강제하지는 않으므로 이 seed만으로 GPU bitwise 재현이 보장된다고 설명하지 않는다.

## 8. Validation과 best checkpoint 선택

각 epoch마다 기본 설정의 `validate_every: 1`에 따라 student를 COCO val2017에서 평가한다. v3 distillation run에서도 validation 함수에는 student만 전달되며 teacher는 평가하지 않는다.

- validation 이미지 수: 전체 val split 5,000장 (`val_limit: 0`)
- validation batch size: 4
- metric: `pycocotools.COCOeval`, `iouType="bbox"`
- 주 best-checkpoint 지표: AP@[.50:.95]
- 추가 저장 지표: AP50, AP75, AP-small/medium/large 등 COCOeval 통계
- 평가 시: `torch.inference_mode()`와 `model.eval()` 사용

현재 AP 평가는 confidence threshold를 고정해 단일 점수를 계산하는 방식이 아니라 COCOeval의 detection score ranking과 여러 IoU threshold를 사용한다. 따라서 `box_score_thresh=0.05`는 모델 후보 출력 필터 설정이고, 모델의 classification loss 하한이나 학습 정답 confidence가 아니다. ([evaluator](../src/light_rcnn/evaluation.py), [v2 config](../configs/coco.yaml), [v3 config](../configs/coco_v3.yaml))

`best.pth`는 validation AP@[.50:.95]가 이전 최고보다 **strictly greater**인 epoch에서 교체된다. 동점이면 앞서 저장된 checkpoint를 유지한다. `last.pth`는 매 epoch 마지막에 갱신된다.

## 9. 학습 기록과 checkpoint 내용

매 epoch run directory에는 다음 자료가 기록된다.

| 파일 | 내용 |
|---|---|
| `config.yaml` | 실행 시 확정된 data/model/train/distillation 설정 및 v3 초기화 기록 |
| `history.jsonl` | epoch별 global step, loss 평균, learning rate, validation 통계, best epoch |
| `RESULTS.md` | 장치·환경 요약, best/last 지표, 사람이 읽을 수 있는 epoch 표 |
| `last.pth` | 마지막 완료 epoch의 student state, optimizer, scheduler, scaler, config, RNG, best 정보 |
| `best.pth` | 최고 validation AP에서 저장한 전체 checkpoint |

증류를 켠 경우 checkpoint에는 `distillation_adapters`도 추가 저장한다. teacher 가중치는 학생 checkpoint의 일부로 저장하지 않는다. 저장은 `.tmp` 파일 작성 후 교체 방식으로 이뤄져 epoch boundary checkpoint를 남긴다.

`--resume`은 단순 가중치 초기화가 아니라 model/optimizer/scheduler/scaler/RNG를 복원해 다음 epoch부터 이어가는 옵션이다. `--config`를 생략하면 checkpoint에 저장된 설정을 그대로 불러온다. 별도 config를 줄 경우 코드는 model, class count, image size, distillation, data, seed와 batch size, learning rate, weight decay, AMP, warmup, LR milestones/gamma, subset limit, validation 주기, gradient clipping, flip 확률을 검사한다. subset을 쓰는 경우 subset selection 방식도 확인한다. `workers`, `val_batch_size`, `box_batch_size_per_image`는 해당 resume 비교 목록에 들어 있지 않으므로, 재개 시 이들 값까지 동일하게 유지하려면 저장 config를 그대로 사용하는 것이 안전하다. 설정을 바꾼 새 실험에는 기존 checkpoint를 `--init-weights` 또는 `--init-backbone`로 가져오고 새 output directory를 사용한다.

스크립트는 epoch 경계에서 저장하고 단일 process/device의 한 학습 loop를 실행한다. gradient accumulation, DDP, EMA, validation 기반 early stopping은 구현되어 있지 않다. 설정한 총 epoch까지 학습하되, 매 epoch의 best checkpoint를 별도로 저장한다.

## 10. run 결과 해석

| 모델 run | 학습 종료 | best epoch | 최고 AP@[.50:.95] | 마지막 epoch AP |
|---|---:|---:|---:|---:|
| v2, KD off | 36/36 | 25 | 28.82% | 28.48% (epoch 36) |
| v3, feature + RoI-logit KD | 48/48 | 42 | 26.80% | 26.76% (epoch 48) |

이는 서로 다른 model/training recipe 두 건의 관측 결과다. v2와 v3 간의 AP 차이를 증류 효과만으로 해석하거나, 두 구조 중 하나가 더 일반적으로 우수하다고 단정하지 않는다. 같은 구조에서 KD on/off를 통제한 실험은 현재 결과 파일에 없다.

## 11. 실행 명령

### 11.1 새 v2 학습 예시

저장소 루트에서 전체 COCO 학습을 시작하는 설정 예시다. 이미 존재하는 output directory를 재사용하면 스크립트가 거부하므로 새 경로를 지정한다.

```bash
python scripts/train.py --config configs/coco.yaml --device cuda --epochs 36 --output-dir outputs/coco_v2_new
```

### 11.2 새 v3 학습 예시

v2의 best checkpoint로 MobileNetV3 feature extractor만 초기화하며, 나머지 student 모듈은 v3 구조에서 새로 학습한다.

```bash
python scripts/train.py --config configs/coco_v3.yaml --device cuda --init-backbone outputs/coco_4090_v2/best.pth --epochs 48 --output-dir outputs/coco_v3_new
```

`configs/coco_v3.yaml`의 `distillation.enabled: true`가 student feature와 RoI logits 증류를 활성화한다. teacher COCO_V1 weights는 첫 실행 시 내려받거나 설정된 local checkpoint를 사용한다.

### 11.3 이어서 학습

```bash
python scripts/train.py --resume outputs/coco_v3_new/last.pth --epochs 60
```

`--epochs`는 추가 epoch 수가 아니라 재개 후 도달할 총 epoch 목표다. 예를 들어 48 epoch 완료 run에서 `--epochs 60`은 12 epoch를 더 진행한다. 이때 model/data/distillation 및 resume 검사에 걸리는 학습 조건은 변경할 수 없다.

## 12. 기록되지 않았거나 이 문서에서 수치화하지 않은 항목

코드 기반 문서의 경계를 분명히 하기 위해 다음은 확정값으로 채우지 않았다.

1. RTX 4090 run의 Python과 TorchVision 정확 버전, GPU driver 버전은 결과 요약 파일에 없다. PyTorch 버전만 `2.7.1+cu128`로 기록돼 있다.
2. 실행 시 TorchVision `FasterRCNN`이 상속 적용한 RPN anchor IoU matcher, positive/negative sample ratio, 손실 내부 정규화 계수 등의 정확한 숫자는 run config에 저장되지 않는다. 코드에서 override하지 않은 값은 실행 당시 TorchVision 버전 확인 없이 역사적 run 값으로 단정하지 않는다.
3. anchor assign 및 RoI sampler의 구체적인 sample outcome은 이미지 annotation과 모델 예측에 따라 달라지므로 고정 숫자가 아니다.
4. v3가 v2보다 AP가 낮은 원인을 KD 하나로 설명할 수 없다. architecture, batch size, LR, epoch 수와 KD가 동시에 바뀌었다.
5. v3 결과 파일은 실행 revision을 `9465b59`로 기록하고 worktree dirty라고 표시한다. 결과 숫자는 보관된 run report/history의 결과로 인용하고, 현재 작업 트리의 코드가 당시 파일과 완전히 동일했다고 가정하지 않는다.

## 13. 세 차례 검토 기록

### 검토 1 — 코드 대 설정 일치

학습 옵션·입력 처리·anchor generator·loss key·optimizer/scheduler·checkpoint 흐름을 `train.py`, `data.py`, `detector.py`, `layers.py`, `v3.py`, `distillation.py`와 v2/v3 YAML에서 교차 확인했다. 설정에서 켜지지 않은 v2 distillation은 사용하지 않는다고 정정했고, v3 초기화는 `backbone.body.features.*`만 복사하는 것으로 한정해 기술했다.

### 검토 2 — 저장된 실행 기록 대 문서 수치

v2/v3 `RESULTS.md`, 저장된 `config.yaml`, `history.jsonl`의 데이터 수, epoch, batch size, AMP, best/last AP, LR schedule, KD 활성 여부를 다시 대조했다. v2 best 28.82%/epoch 25, v3 best 26.80%/epoch 42 및 마지막 AP를 run artifact와 맞췄다. 기록되지 않은 Python/TorchVision 버전은 미기록으로 남겼다.

### 검토 3 — 범위·누락·과장 방지

v2와 v3의 지도학습 손실, 증류 loss별 입력과 가중치, gradient가 흐르는 구성요소, validation/best 선택, 저장/재개 흐름이 모두 들어 있는지 항목별 확인했다. Faster R-CNN 원문 발췌의 `λ=10`, RPN sample 수, IoU 기준을 우리 실험에 그대로 귀속하지 않았고, v3와 v2 성능 차이를 KD의 인과 효과라고 단정하지 않도록 한계를 명시했다.

**최종 확인:** 이 문서의 학습 설정과 결과는 코드/config/run artifact로 추적 가능하다. 코드 또는 실행 로그가 확정하지 않는 내부 TorchVision 기본값은 숫자를 만들어 넣지 않았다.
