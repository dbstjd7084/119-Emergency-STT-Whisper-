# 119-Emergency-STT-Whisper

[기존 배포 119 긴급 음성 인식 모델(STT) ESPnet](https://aihub.or.kr/aihubdata/data/view.do?pageIndex=1&currMenu=115&topMenu=100&srchOneDataTy=DATA004&srchOptnCnd=OPTNCND001&searchKeyword=&srchDetailCnd=DETAILCND001&srchOrder=ORDER001&srchPagePer=20&aihubDataSe=data&dataSetSn=71768, "AI 허브 이동")은 긴 추론 시간과 연속 통화 환경에서의 저조한 인식률을 보였습니다. 이를 해결하기 위해 **Whisper-Large-v3-Turbo(0.8B params)** 모델에 **DoRA(Weight-Decomposed Low-Rank Adaptation)** 및 **Schedule-Free AdamW 옵티마이저** 기반 파인튜닝을 적용하여 추론 속도와 인식 정확도를 동시에 개선했습니다.

기존 ESPnet이 50 Epochs를 학습한 것과 달리, 사전학습된 Whisper-Large-v3-Turbo는 **최대 1 Epoch(`EarlyStopping` 적용)** 만으로 효율적인 도메인 적응을 완료했습니다.

## 빠른 이동
1. [성능 평가 결과 (ESPnet vs Whisper DoRA)](#성능-평가-결과-espnet-vs-whisper-dora)
2. [학습 설정 및 하이퍼파라미터](#학습-설정-및-하이퍼파라미터)
3. [모델 실행 결과](#모델-실행-결과)
   1. [기존 ESPnet 배포 모델](#기존-espnet-배포-모델)
   2. [Whisper-Large-v3-Turbo(0.8B params)](#whisper-large-v3-turbo08b-params)
4. [실행 방법 (How to Run)](#실행-방법-how-to-run)

## 성능 평가 결과 (ESPnet vs Whisper DoRA)

실제 119 관제 환경과 동일하게 개별 발화 조각이 아닌 **전체 통화(`.wav`) 단위**로 검증 데이터셋(**총 100개 통화 / 2,905개 발화 / 총 오디오 길이 109.3분**)을 평가한 결과입니다.

- **측정 환경:** Windows OS / Python 3.10 / 16GB VRAM GPU (`flash-attn` 미설치 환경: ESPnet은 기본 PyTorch 어텐션으로 폴백, Whisper는 PyTorch 내장 `SDPA` 및 `bfloat16` 적용)

| 평가 지표 | 기존 ESPnet (Conformer) | Whisper-Large-v3-Turbo (DoRA) | 개선 폭 |
| :--- | :---: | :---: | :---: |
| **CER (음절 단위, 공백 제외)** | 59.48% | **48.40%** | **-11.07%p 개선** |
| **CER (공백 포함)** | 56.92% | **47.90%** | **-9.02%p 개선** |
| **통화당 평균 추론 시간** | 26.18초 | **3.79초** | **약 6.9배 단축 (-85.5%)** |
| **100통화 총 추론 시간** | 2,617.8초 (43분 37초) | **379.4초 (6분 19초)** | **37분 18초 단축** |
| **모델 로딩 시간** | 14.71초 | **5.34초** | **약 2.75배 단축 (-63.7%)** |
| **실시간 계수 (RTF)** | 0.399 | **0.058** | **실시간 대비 약 17.3배 빠름** |

> **참고:**
> - AI 허브 공식 배포 모델의 `CER 10 미만` 수치와는 달리, 실제 통화 전체(`.wav`, 평균 65초 내외, 무음 및 `[개인정보]` 마스킹 구간 포함)를 연속 추론할 경우 기존 ESPnet은 59.48%의 CER을 기록했습니다.
> - Windows 환경 특성상 별도의 `flash-attn` 패키지를 빌드하지 않은 상태에서 측정되었으며, ESPnet은 기본 PyTorch 어텐션으로 동작한 반면 Whisper는 PyTorch 내장 `SDPA` 가속과 4층 경량 디코더 구조 덕분에 통화당 **3.79초(RTF 0.058)** 의 빠른 추론 속도를 달성했습니다.

## 학습 설정 및 하이퍼파라미터

16GB VRAM 환경에서 **Whisper-Large-v3-Turbo** 모델의 119 긴급신고 도메인 적응을 위해 적용한 핵심 학습 파라미터입니다.

### 1. 모델 및 PEFT (DoRA) 설정
| 구분 | 파라미터 | 설정값 | 비고 |
| :--- | :--- | :--- | :--- |
| **Base Model** | `MODEL_NAME` | `openai/whisper-large-v3-turbo` | 한국어 전사(`language="Korean"`, `task="transcribe"`) |
| **어댑터 기법** | `use_dora` | `True` (DoRA) | Weight-Decomposed Low-Rank Adaptation |
| **Rank / Alpha** | `r` / `lora_alpha` | `16` / `32` | Scaling Factor = 2.0 |
| **적용 레이어** | `target_modules` | `q_proj`, `k_proj`, `v_proj`, `out_proj` | 어텐션 전체 프로젝션 레이어 |
| **Dropout** | `lora_dropout` | `0.05` | 어댑터 과적합 방지 (`bias="none"`) |
| **음향 증강** | `SpecAugment` | `mask_time_prob=0.05` (len 10)<br>`mask_feature_prob=0.05` (len 10) | 긴급신고 통화 잡음 및 억양 강건성 확보 |

### 2. 최적화 및 수렴 제어 파라미터
| 구분 | 파라미터 | 설정값 | 상세 설명 |
| :--- | :--- | :--- | :--- |
| **Effective Batch Size** | `per_device_train_batch_size`<br>`gradient_accumulation_steps` | `32`<br>`1` | 실질 배치 크기 = `32` |
| **Optimizer** | **`AdamWScheduleFree`** | **`lr=1e-4`, `weight_decay=0.01`** | Meta Schedule-Free 옵티마이저 적용 |
| **LR Scheduler / Warmup** | **`lr_scheduler_type` / `warmup_steps`** | **`constant` (자체 스케줄링) / `3%`** | 조기 종료(`EarlyStopping`) 시 총 스텝 의존성을 제거하여 어느 시점에 중단해도 최적 가중치 보장 |
| **Epoch** | `num_train_epochs` | `1` | 대규모 도메인 데이터 과적합 및 기존 언어 능력 망각 방지 |
| **Precision** | `bf16` / `tf32` | `True` / `True` | 16GB VRAM 연산 가속 및 수치 안정성 확보 |
| **Early Stopping** | `EarlyStoppingCallback` | `patience=10`, `threshold=0.0005` | 검증 손실(`eval_loss`) 기반 최적 체크포인트 자동 채택 |

## 모델 실행 결과

### 기존 ESPnet 배포 모델
&nbsp;&nbsp;&nbsp;&nbsp;
<img src="https://github.com/dbstjd7084/119-Emergency-STT-Whisper-/blob/86418881368930d6e27f8b1bc3779ce9a42fcc49/images/espnet.png" alt="ESPnet"/>

- AI 허브 공식 단일 발화 기준 성능: CER 10 미만
- 실제 통화(`.wav`) 전체 추론 성능: **CER 59.48% / 통화당 평균 26.18초**

### Whisper-Large-v3-Turbo(0.8B params)
&nbsp;&nbsp;&nbsp;&nbsp;
<img src="https://github.com/dbstjd7084/119-Emergency-STT-Whisper-/blob/1c2bc67ee3af3dcf46973f12610f27946af323a8/images/whisper-large-v3-turbo.png" alt="Whisper-Large-v3-Turbo"/>

- 실제 통화(`.wav`) 전체 추론 성능: **CER 48.40% / 통화당 평균 3.79초**

## 실행 방법 (How to Run)

Windows 환경에서 Python 3.10 및 16GB VRAM GPU(`flash-attn` 미설치 환경, PyTorch `SDPA` 사용)를 기준으로 테스트했습니다.

### 1. 환경 설정 및 패키지 설치
먼저 저장소를 복제하고 루트 폴더로 이동한 뒤, 필수 의존성 패키지를 설치합니다.

1. 이 저장소를 복제합니다:
   ```bash
   git clone https://github.com/dbstjd7084/119-Emergency-STT-Whisper-.git
   ```
2. 디렉토리로 이동합니다:
   ```bash
   cd 119-Emergency-STT-Whisper-
   ```
3. 필수 패키지를 설치합니다:
   ```bash
   pip install -r requirements.txt
   ```

### 2. 모델 다운로드
[드라이브 경로](https://drive.google.com/file/d/1oTNxn8cR9LFOZEmn6hCfZg0epCMTulxy/view?usp=sharing, "모델 다운로드")에서 모델을 다운로드 후 루트 폴더에 압축을 풉니다.

ESPnet [(AI 허브 공식 배포 모델)](https://aihub.or.kr/aihubdata/data/view.do?pageIndex=1&currMenu=115&topMenu=100&srchOneDataTy=DATA004&srchOptnCnd=OPTNCND001&searchKeyword=&srchDetailCnd=DETAILCND001&srchOrder=ORDER001&srchPagePer=20&aihubDataSe=data&dataSetSn=71768, "AI 허브 이동")

Whisper-Large-v3-Turbo(0.8B params)

### 3. 웹 애플리케이션(Streamlit) 실행

패키지 설치가 완료되면, 아래 명령어를 입력하여 STT 모델 추론 데모 웹페이지를 실행합니다.

```bash
streamlit run app.py

```

* 명령어를 실행하면 기본 브라우저가 자동으로 열리며, **119 긴급신고 음성 자동 기록 시스템** 데모를 확인할 수 있습니다.
* `test_data` 폴더에 포함된 `.wav` 샘플 파일을 업로드하여 모델의 성능을 직접 테스트할 수 있습니다.
