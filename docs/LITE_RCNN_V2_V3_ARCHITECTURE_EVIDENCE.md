# Lite R-CNN v2·v3 아키텍처: 코드 계층, 채널 수와 설계 근거

> 이 문서는 현재 저장소의 모델 코드, 설정 파일, 실험 기록을 근거로 작성했다. 모델 구현 파일은 수정하지 않았다. 코드에 적힌 값, 기록에 명시된 설계 이유, 코드만으로 확인할 수 없는 이유를 구분한다.

## 핵심 요약

- v2와 v3 모두 TorchVision의 MobileNetV3-Large를 백본으로 사용하고, Faster R-CNN의 앵커 기반 RPN과 RoI 검출 단계를 유지한다.
- v2는 C3–C5 stride 8/16/32를 뽑아 96채널 BiFPN을 두 번 적용한다. RPN에는 세 스케일별로 9 anchors/location을 사용한다.
- v3는 C2–C5 stride 4/8/16/32를 뽑아 64채널 단일 top-down Lite FPN을 적용한다. P6/P7을 덧붙여 RPN에는 6개 레벨, 3 anchors/location을 사용한다. RoIAlign은 P2–P5만 사용한다.
- 두 모델의 백본 아키텍처는 기존 MobileNetV3-Large다. 우리 프로젝트가 구현한 부분은 각 버전의 특징 선택, BiFPN/Lite FPN 구성, RPN·RoI 설정과 검출기 조립 방식이다.
- 96, 64, 32 채널 값은 현재 코드·설정의 사실이다. 일부 선택 이유는 기록되어 있지만, 이 채널 수가 최적임을 입증하는 독립적인 ablation은 없다.

## 다이어그램

### Lite R-CNN v2

![Lite R-CNN v2 channel and operator architecture](figures/lite_rcnn_v2_channel_architecture.png)

[Vector SVG source](figures/lite_rcnn_v2_channel_architecture.svg)

### Lite R-CNN v3

![Lite R-CNN v3 channel and operator architecture](figures/lite_rcnn_v3_channel_architecture.png)

[Vector SVG source](figures/lite_rcnn_v3_channel_architecture.svg)

도식의 공간 크기는 정사각형 640 입력의 명목상 예다. 모델 변환은 종횡비를 유지하므로 실제 비정사각형 입력의 특징맵 크기는 달라진다.

### 추가 코드 기반 시각화

아래 그림은 전체 구조도에서 읽기 어려운 백본 계층별 채널·stride, RPN의 레벨별 앵커 수, v3 학습 전용 증류 흐름을 따로 보여준다. 각 그림은 SVG 원본과 PNG 미리보기로 저장했다.

같은 설정에서 그림을 다시 만들 수 있도록 생성 스크립트도 함께 둔다. 저장소 루트에서 `python docs/tools/generate_architecture_visuals.py --project-root . --output-dir docs/figures`를 실행한다. 실행에는 Matplotlib과 PyYAML이 필요하다.

#### MobileNetV3-Large 계층과 특징 추출 지점

두 그림 모두 `features[0]`부터 `features[16]`까지의 블록 채널 흐름, 공간 커널, 계층별·누적 stride, 활성화 함수와 SE 사용 여부를 표시한다. 색으로 강조된 행은 해당 Lite R-CNN 버전이 백본에서 실제로 추출하는 피처다.

![Lite R-CNN v2 MobileNetV3-Large layer map](figures/lite_rcnn_v2_backbone_layer_map.png)

![Lite R-CNN v3 MobileNetV3-Large layer map](figures/lite_rcnn_v3_backbone_layer_map.png)

#### RPN 레벨별 앵커 조합 수

아래 수치는 설정된 앵커 크기와 종횡비를 적용한 위치-앵커 조합의 수다. 명목상 640×640 정사각 입력을 가정해 계산했으며 실제 피처맵 크기는 이미지 종횡비에 따라 달라진다. 막대 수치는 RPN의 top-k/NMS 이후 남는 proposal 수를 뜻하지 않는다.

![Lite R-CNN v2 RPN feature levels and anchor counts](figures/lite_rcnn_v2_anchor_levels.png)

![Lite R-CNN v3 RPN feature levels and anchor counts](figures/lite_rcnn_v3_anchor_levels.png)

#### v3 학습 전용 지식 증류 흐름

이 그림은 학생 검출기의 일반 손실과 feature/RoI-logit 증류 손실이 합쳐지는 학습 경로를 분리해 보여준다. 교사는 학생과 동일한 변환 텐서를 사용하고, 교사 RPN을 건너뛴다. 학생이 샘플링한 proposal을 교사 RoI head에도 전달한다. 추론에는 교사 및 증류 경로가 없다.

![Lite R-CNN v3 training-only knowledge distillation paths](figures/lite_rcnn_v3_distillation_flow.png)

[Vector SVG source](figures/lite_rcnn_v3_distillation_flow.svg)

## 1. 공통 백본: MobileNetV3-Large

코드는 `torchvision.models.mobilenet_v3_large`의 `features`를 그대로 만들고, 지정한 인덱스의 출력을 피처로 꺼낸다. 따라서 프로젝트가 MobileNetV3의 내부 블록을 다시 설계하거나 NAS/NetAdapt를 다시 수행하지 않는다. MobileNetV3 논문은 모바일 플랫폼을 고려한 NAS와 NetAdapt로 정확도·지연시간 균형을 탐색한 기존 백본을 설명한다([Howard et al., ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html)). 이 논문상의 탐색 결과를 우리 프로젝트가 직접 재현했다는 뜻은 아니다.

### 1.1 블록과 stride 읽는 법

- `InvertedResidual` 표기 `입력 채널 → 확장 채널 → 출력 채널`은 확장 1×1 합성곱, depthwise 합성곱, 선택적 SE, projection 1×1 합성곱의 채널 흐름이다. 확장 계층은 입력과 확장 채널이 같은 경우 생략될 수 있다.
- 표의 `계층별 stride`는 그 계층의 stride다. `누적 stride`는 이미지 입력 대비 해당 계층 출력의 간격이다. 공간 크기를 줄이는 계층의 stride가 누적되므로 C2/C3/C4/C5의 누적 stride는 각각 4/8/16/32다.
- `RE`는 ReLU, `HS`는 Hardswish, `SE`는 Squeeze-and-Excitation이다.
- 아래 내부 블록 상세는 로컬 개발 환경의 TorchVision 0.29.1 소스 기준이다. RTX 4090 학습 실행 당시 TorchVision 버전은 기록되어 있지 않으므로, 아래 표를 원격 실행 환경의 바이너리 버전까지 증명하는 자료로 해석하면 안 된다.

| features index | 코드 블록·채널 흐름 | 커널 / 계층별 stride | SE / 활성화 | 누적 stride | v2 선택 | v3 선택 |
|---:|---|---|---|---:|---|---|
| 0 | Stem Conv-BN-HS, 3→16 | 3×3 / 2 | 없음 / HS | 2 | — | — |
| 1 | IR 16→16→16 | 3×3 / 1 | 없음 / RE | 2 | — | — |
| 2 | IR 16→64→24 | 3×3 / 2 | 없음 / RE | 4 | — | — |
| 3 | IR 24→72→24 | 3×3 / 1 | 없음 / RE | 4 | — | **C2: 24ch** |
| 4 | IR 24→72→40 | 5×5 / 2 | 있음 / RE | 8 | — | — |
| 5 | IR 40→120→40 | 5×5 / 1 | 있음 / RE | 8 | — | — |
| 6 | IR 40→120→40 | 5×5 / 1 | 있음 / RE | 8 | **C3: 40ch** | **C3: 40ch** |
| 7 | IR 40→240→80 | 3×3 / 2 | 없음 / HS | 16 | — | — |
| 8 | IR 80→200→80 | 3×3 / 1 | 없음 / HS | 16 | — | — |
| 9 | IR 80→184→80 | 3×3 / 1 | 없음 / HS | 16 | — | — |
| 10 | IR 80→184→80 | 3×3 / 1 | 없음 / HS | 16 | — | — |
| 11 | IR 80→480→112 | 3×3 / 1 | 있음 / HS | 16 | — | — |
| 12 | IR 112→672→112 | 3×3 / 1 | 있음 / HS | 16 | **C4: 112ch** | **C4: 112ch** |
| 13 | IR 112→672→160 | 5×5 / 2 | 있음 / HS | 32 | — | — |
| 14 | IR 160→960→160 | 5×5 / 1 | 있음 / HS | 32 | — | — |
| 15 | IR 160→960→160 | 5×5 / 1 | 있음 / HS | 32 | — | — |
| 16 | Final Conv-BN-HS, 160→960 | 1×1 / 1 | 없음 / HS | 32 | **C5: 960ch** | **C5: 960ch** |

### 1.2 640×640 정사각 입력의 피처 크기

| 출력 | 누적 stride | 크기 예 | 사용 버전 |
|---|---:|---:|---|
| C2 | 4 | 24×160×160 | v3 |
| C3 | 8 | 40×80×80 | v2, v3 |
| C4 | 16 | 112×40×40 | v2, v3 |
| C5 | 32 | 960×20×20 | v2, v3 |

## 2. Lite R-CNN v2

근거 코드: [v2 backbone·BiFPN·detector](../src/light_rcnn/model/layers.py), [Faster R-CNN 조립 및 설정 로더](../src/light_rcnn/model/detector.py), [v2 설정](../configs/coco.yaml).

### 2.1 특징 선택과 BiFPN

1. MobileNetV3-Large의 `features[6]`, `features[12]`, `features[16]` 출력을 사용한다. 이들은 각각 C3/C4/C5, 40/112/960채널, 누적 stride 8/16/32다.
2. 각 피처를 `1×1 Conv → BatchNorm → SiLU`로 96채널에 맞춘다.
3. 프로젝트의 `BiFPNLayer`를 두 번 통과한다. 각 pass는 top-down과 bottom-up의 양방향 경로를 가진다. top-down은 nearest upsample 후 같은 해상도 피처와 가중합하고, bottom-up은 max-pooling 후 가중합한다.
4. 융합 가중치는 ReLU로 음수를 제거한 다음 합으로 정규화한다(`epsilon=1e-4`). 각 융합 결과는 depthwise 3×3(`groups=96`) → pointwise 1×1 → BatchNorm → SiLU로 처리된다.
5. 출력은 stride 8/16/32의 96채널 피처 세 개다. 코드 내부 이름은 `"0"`, `"1"`, `"2"`다. 그림에서 P3/P4/P5에 대응하는 stride 레벨로 설명했다.

### 2.2 앵커 기반 RPN

설정된 앵커 크기 그룹은 stride 8/16/32 레벨별로 `[16,32,64]`, `[64,128,256]`, `[128,256,512]` 픽셀이다. 모든 레벨에 종횡비 0.5/1.0/2.0을 적용하므로 위치당 9개 앵커다. 모델은 TorchVision `AnchorGenerator`와 `RPNHead(in_channels=96)`를 사용한다.

추론 설정은 NMS 전 최대 1,000개/레벨, RPN NMS 후 최대 300개/이미지다. 학습 설정은 NMS 전 최대 2,000개/레벨, NMS 후 최대 1,000개/이미지다. 이는 RPN proposal 수이며, 최종 검출 개수와는 다른 상한이다.

### 2.3 RoI 및 box head

1. `CompressedMultiScaleRoIAlign`은 RoIAlign보다 먼저 각 96채널 피처맵을 `1×1 Conv → BatchNorm → ReLU`로 64채널에 투영한다.
2. TorchVision `MultiScaleRoIAlign`은 세 피처 레벨에서 7×7 RoI를 만들고 `sampling_ratio=2`를 쓴다.
3. `LightRoIHead`는 `AdaptiveAvgPool2d(7)` 뒤 64×7×7을 펼친다(3,136개 값). 그 뒤 `Linear(3136→256) → ReLU`를 적용한다.
4. `FastRCNNPredictor`가 클래스 점수와 클래스별 box 회귀를 출력한다.

### 2.4 코드에 남아 있는 v2 채널 설계 근거

`configs/coco.yaml`의 주석에는 RoI 입력 폭을 10에서 64로 키워 지나치게 좁은 특징 병목을 피하고, FC 차원을 128에서 256으로 키워 분류·회귀 용량을 확보하며, 7×7 공간 구조를 보존하도록 적혀 있다. 이것은 코드에 남은 설계 의도다. 64 또는 256이 다른 선택지보다 최적이라고 입증하는 동일 조건의 ablation 결과는 여기서 확인되지 않는다.

- 백본 출력: 40/112/960채널 (서로 다른 입력 폭)
- BiFPN 출력: 96채널 × 3 레벨, 2회 반복
- RoI 입력: 96→64채널, 7×7
- FC 입력/출력: 3,136→256
- 기록된 파라미터 수: 4,187,700개 (약 4.19M)

## 3. Lite R-CNN v3

근거 코드: [v3 backbone·Lite FPN·RPN·RoI 조립](../src/light_rcnn/model/v3.py), [공통 RoI head](../src/light_rcnn/model/detector.py), [v3 설정](../configs/coco_v3.yaml), [v3 설계 기록](experiments/2026-10-28-v3-design.md).

### 3.1 C2 추가와 Lite FPN

1. MobileNetV3-Large의 `features[3]`, `[6]`, `[12]`, `[16]`을 뽑아 C2–C5로 사용한다. C2는 stride 4, 24채널이고, C3–C5는 v2와 같은 세 출력이다.
2. 각 입력에 `1×1 Conv → BatchNorm → ReLU`를 적용해 64채널로 맞춘다.
3. top-down 경로에서 상위 피처를 nearest 방식으로 확대해 하위 피처와 더한다.
4. 네 레벨 각각에 depthwise 3×3(`groups=64`) → pointwise 1×1 → BatchNorm → SiLU 출력 계층을 적용한다. 이 프로젝트의 `LiteFeaturePyramid`는 한 번의 top-down 융합을 구현한다.
5. P5에 `MaxPool2d(kernel=1,stride=2)`를 두 번 적용해 P6, P7을 만든다. P2–P5는 RPN과 RoIAlign 양쪽에서 사용하고, P6–P7은 RPN에서만 사용한다.

### 3.2 앵커 기반 6레벨 RPN

RPN은 P2–P7을 모두 사용한다. 레벨별 앵커 크기는 각각 `[8]`, `[16]`, `[32]`, `[64]`, `[128]`, `[256]` 픽셀이고, 각 크기에 종횡비 0.5/1.0/2.0을 적용한다. 따라서 위치당 앵커 수는 3개이며, `RPNHead` 입력 폭은 64채널이다. 추론시 RPN NMS 전 상한은 최대 1,000개/레벨, RPN NMS 후 최대 300개/이미지다.

**위치당 앵커 수 감소가 이미지 전체 앵커 수 감소를 뜻하지는 않는다.** 640×640 정사각 입력 기준으로, v2는 (80²+40²+20²)×9 = 75,600개, v3는 (160²+80²+40²+20²+10²+5²)×3 = 102,375개 위치-앵커 조합이다. v3는 C2를 추가했기 때문에 이 계산상 전체 조합 수는 약 35.4% 많다. 이는 생성 앵커 개수 계산이며, RPN에서 점수순으로 남기는 proposal 상한과는 구별해야 한다.

### 3.3 RoI 및 box head

1. TorchVision `MultiScaleRoIAlign`은 P2–P5에서 7×7 RoI를 만들고 `sampling_ratio=2`를 사용한다.
2. 그 뒤 RoI별 `1×1 Conv`로 채널을 64→32로 투영한다.
3. `AdaptiveAvgPool2d(7)` 후 32×7×7을 펼친다(1,568개 값). `Linear(1568→256) → ReLU`를 적용하고, `FastRCNNPredictor`가 클래스 점수와 클래스별 box 회귀를 출력한다.
4. 모델 설정에는 score threshold 0.05, 클래스별 box NMS IoU 0.5, 이미지당 최종 검출 상한 100이 적혀 있다.

기록된 파라미터 수는 3,622,918개(약 3.62M)다. v2보다 약 13.5% 적지만, 이는 전체 모델 구성 간 수치 비교다. 변경 요소 하나가 파라미터 감소나 정확도 차이를 일으켰다고 분리해 결론 내릴 수는 없다.

### 3.4 코드·설계 기록에 명시된 v3 선택 이유

- 설계 기록은 v2의 최저 피처 stride가 8이라 stride 4 특징이 없었던 점을 소형 객체 대응의 동기로 들고, v3에서 C2/P2를 추가했다.
- P2는 공간 위치가 많아 추가 연산이 생긴다. 설계 기록은 이를 고려해 v2의 96채널 2-pass BiFPN 대신 64채널 1-pass Lite FPN과 RoI 32채널 투영을 사용했다고 설명한다.
- RoI의 64→32 투영은 전체 피처맵이 아니라 pooled RoI마다 적용된다. 따라서 이 투영 자체가 모든 FPN 위치에 적용되는 것은 아니다.
- 레벨마다 한 가지 앵커 크기를 쓰면 위치당 앵커가 9개에서 3개로 줄어든다. 그러나 P2–P7 위치까지 포함한 전체 앵커 조합은 위 계산대로 v3에서 더 많다.
- 설계 기록에는 P6/P7을 max-pooling으로 저비용 추가 레벨로 만든다고 적혀 있다.

위 내용은 설계 시의 동기·계산을 설명한다. 현재 기록에는 C2, 64채널, 32채널 등 각 변경만 따로 바꾸어 효과를 검증한 통제 실험이 없다. 따라서 이 이유들을 성능 향상의 인과관계나 최적성 증명으로 표현하면 안 된다.

## 4. v3 학습 시에만 있는 지식 증류

v3 설정은 증류를 켜고, v2 설정은 증류를 끈다. 기록된 v3 실행은 v2 체크포인트에서 호환되는 MobileNetV3 백본 텐서만 초기화에 복사했다. 새로운 FPN, RPN, RoI 모듈은 해당 실행의 학습 대상이었다.

v3 학습 파이프라인에서 고정된 COCO 사전학습 Faster R-CNN ResNet50-FPN 교사는 보조 손실을 제공한다. 교사의 RPN은 실행하지 않는다. 코드는 학생의 Lite FPN 출력 P2–P5와 teacher FPN 특징을 대응해 feature loss를 계산하고, 학생이 샘플링한 동일 RoI의 teacher/student class logits에 KL 손실을 적용한다. 설정은 feature weight 0.5, RoI KL weight 1.0, temperature 2.0이다. 교사 box-regression 출력을 증류하지 않는다. 교사·증류 모듈은 추론 그래프에 포함되지 않는다.

따라서 v3에서 distillation은 MobileNetV3 계층을 새로 만드는 방법이 아니라, 학습 중 학생의 특징과 분류 출력을 감독하는 추가 손실 경로다. 기록된 v2/v3 비교만으로 증류의 순수 효과를 분리할 수는 없다. ([전체 v3 구현 기록](lite_rcnn_v3/LITE_RCNN_V3_FULL.md), [증류 구현](../src/light_rcnn/distillation.py), [v3 학습 코드](../scripts/train.py))

## 5. 사실과 해석의 경계

| 구분 | 말할 수 있는 내용 | 단정하면 안 되는 내용 |
|---|---|---|
| MobileNetV3 | 두 버전 모두 기존 TorchVision MobileNetV3-Large 구조를 사용하고 서로 다른 features 출력을 선택한다. | 우리 프로젝트가 MobileNetV3의 NAS/NetAdapt를 재수행했다. |
| FPN 폭·반복 | v2 BiFPN=96채널×2, v3 Lite FPN=64채널×1이라는 코드/config 사실이 있다. | 이 폭과 반복 수가 실험적으로 최적임이 증명됐다. |
| RoI 폭 | v2는 RoIAlign 전 96→64, v3는 RoIAlign 후 64→32다. | 채널 폭만 바꾼 결과가 AP·속도 차이를 만들었다고 단정한다. |
| RPN | 두 버전 모두 앵커 기반이며, v2 9 anchors/location, v3 3 anchors/location이다. | v3의 전체 앵커 개수 또는 proposal 계산이 무조건 줄었다. |
| v3 성능 동기 | 설계 기록에는 stride-4 C2/P2 추가가 소형 객체 대응 동기로 적혀 있다. | P2 하나 때문에 실제 AP-small이 개선됐다고 인과관계를 주장한다. |
| 지식 증류 | 기록된 v3 학습은 feature 및 RoI-logit 증류를 사용했다. | v3가 v2보다 달라진 성능 전부를 증류 효과로 돌린다. |

## 6. 근거 파일과 참고 자료

### 저장소 코드·설정·기록

- [v2 backbone, BiFPN, separable convolution](../src/light_rcnn/model/layers.py)
- [v2 detector, RPN, RoI construction](../src/light_rcnn/model/detector.py)
- [v3 backbone, Lite FPN, six-level RPN](../src/light_rcnn/model/v3.py)
- [v2 configuration](../configs/coco.yaml)
- [v3 configuration](../configs/coco_v3.yaml)
- [v3 design rationale and anchor-count analysis](experiments/2026-10-28-v3-design.md)
- [v3 implementation and run record](lite_rcnn_v3/LITE_RCNN_V3_FULL.md)
- [v3 distillation implementation](../src/light_rcnn/distillation.py)
- [v3 training code](../scripts/train.py)
- [local TorchVision and framework environment snapshot](lite_rcnn_v3/ENVIRONMENT_SNAPSHOT.md)

### 외부 문헌·구현

- Howard et al., “[Searching for MobileNetV3](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html),” ICCV 2019.
- [TorchVision v0.29.1 MobileNetV3 implementation](https://github.com/pytorch/vision/blob/v0.29.1/torchvision/models/mobilenetv3.py).
- [EfficientDet: Scalable and Efficient Object Detection](https://openaccess.thecvf.com/content_CVPR_2020/html/Tan_EfficientDet_Scalable_and_Efficient_Object_Detection_CVPR_2020_paper.html) describes the published BiFPN concept; the project-specific `BiFPN` and `LiteFeaturePyramid` implementations are defined in this repository.
