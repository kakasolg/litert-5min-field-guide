# 🛠️ LiteRT Truth Probe (MVP)

권한 0개·오버레이 없이 실기기에서 **`CPU (4T)` → `GPU (Default/FP16)` → `GPU (FP32)` → `NPU (Explicit)`** 4단계(`.litertlm`은 `CPU` → `GPU` → `NPU` 3단계)를 순차 계측하고, **Silent Zero(`L2 < 1e-4`), `NaN/Inf`, Cosine 불일치(`< 0.99`), 속도 역전(`SLOWER_THAN_CPU`)**을 자동 판정하는 최소 진단 앱입니다.

### 판정 규칙

| Status | 뜻 |
| :--- | :--- |
| `BASE` | CPU 기준선이 정상(NaN 없음, L2 ≥ `1e-4`). 이 경우에만 뒤 단계를 기준선과 비교합니다 |
| `NAN_INF` / `SILENT_ZERO` | 출력에 NaN·Inf가 있거나 L2가 `1e-4` 미만 |
| `NO_BASELINE` | CPU 기준선이 실패했거나 비정상이라 비교할 수 없음 (예전 코드는 이때 `PASS`가 나올 수 있었음) |
| `COSINE_DRIFT` | CPU 대비 Cosine `< 0.99`, 또는 출력 크기가 CPU와 다름 |
| `CPU_FALLBACK_SUSPECTED` | NPU 요청이 끝났지만 출력이 CPU와 원소별 `1e-6` 이내로 같음. LiteRT API는 실제 실행 하드웨어를 알려 주지 않으므로 Logcat으로 확인하세요 |
| `SLOWER_THAN_CPU` / `PASS` | 정밀도는 정상이고 CPU보다 느림 / 빠름 |
| `INIT_FAILED` | 초기화나 실행 중 예외 (Note에 예외 클래스) |

* 정수 입력은 `[1, 500)` 토큰 ID로 채우고, 텐서 이름에 `mask`가 들어간 입력은 모두 `1`로 채웁니다. 변환기가 이름을 `serving_default_args_N`으로 바꾼 모델에서는 mask를 알아보지 못합니다.
* `PSS Δ`는 한 프로세스에서 단계를 차례로 돌며 잰 값입니다. 앞 단계가 메모리를 늦게 반납하면 음수가 나올 수 있어(Note에 표시) 단계 사이 메모리 비교용으로는 참고만 하세요.
* JSON 리포트에서 NaN·Inf 값은 `null`로 씁니다.

## 1분 실행 (모델 파일은 리포지토리에 포함되지 않습니다)

1. 테스트할 `.tflite` 또는 `.litertlm` 파일을 기기 `/data/local/tmp/`(또는 `app/src/main/assets/`)에 배치합니다:
   ```bash
   adb push your_model.tflite /data/local/tmp/model.tflite
   ```
2. 앱 빌드·설치 후 ADB 인텐트로 자동 프로브를 실행하고 Logcat(`TruthProbe`)에서 Markdown/JSON 리포트를 확인합니다:
   ```bash
   adb shell am start -n io.github.kakasolg.truthprobe/.MainActivity \
     --es model_path /data/local/tmp/model.tflite --ez auto_run true
   adb logcat -s TruthProbe
   ```

> 테스트 모델 다운로드/변환 및 Android Studio Gradle 빌드 세팅이 필요하다면 [AI 위임 프롬프트 모음](../ai-delegation/starter-prompts.md#6-truth-probe-테스트-모델-준비--adb-빌드-세팅)을 사용하세요.

## 📊 실측 리포트 비교 (`embeddinggemma-300M_seq256_mixed-precision.tflite`, LiteRT `2.3.2`)

> 아래 두 표는 지금 판정 규칙(`2e0c250`)으로 2026-11-27에 잰 값입니다. 각 단계는 워밍업 1회 뒤 5회를 재어 중앙값을 씁니다. 판정 규칙을 고치기 전 코드(`620a4cb`)로 잰 값과는 지연시간이 몇 % 안에서 같았고, 달라진 것은 `NPU (Explicit)` 행의 Status(`SLOWER_THAN_CPU` → `CPU_FALLBACK_SUSPECTED`)뿐입니다.

### 1) Google Pixel 10 Pro XL (Tensor G5 / PowerVR, Android 17 / API 37)

| Backend | Status | Init (ms) | p50 (ms) | L2 Norm | Cos vs CPU | PSS Δ (MB) | Note |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| CPU (4T) | **BASE** | 226.9 | **85.7** | 1.0000 | 1.0000 | 146.7 | |
| GPU (Default/FP16) | **SILENT_ZERO** | 1581.0 | 149.3 | **0.0000** | **0.0000** | 687.7 | 0.57x vs CPU |
| GPU (FP32 Enforced) | **SLOWER_THAN_CPU** | 1715.0 | **269.4** | 1.0000 | 0.9965 | 502.1 | **0.32x vs CPU** |
| NPU (Explicit) | **CPU_FALLBACK_SUSPECTED** | 296.6 | 173.3 | 1.0000 | 1.0000 | -589.1 | 0.49x vs CPU; output identical to CPU; PSS Δ<0 |

### 2) Galaxy Z Fold4 (`SM-F936U1`, Snapdragon 8+ Gen 1 / Adreno 730, Android 16 / API 36)

| Backend | Status | Init (ms) | p50 (ms) | L2 Norm | Cos vs CPU | PSS Δ (MB) | Note |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| CPU (4T) | **BASE** | 287.2 | **102.5** | 1.0000 | 1.0000 | 88.0 | |
| GPU (Default/FP16) | **NAN_INF** | 3262.9 | 80.8 | **-** | **-** | 911.6 | 1.27x vs CPU |
| GPU (FP32 Enforced) | **SLOWER_THAN_CPU** | 3336.8 | **132.8** | 1.0000 | 0.9965 | 1237.7 | **0.77x vs CPU** |
| NPU (Explicit) | **CPU_FALLBACK_SUSPECTED** | 269.1 | 226.5 | 1.0000 | 1.0000 | 58.0 | 0.45x vs CPU; output identical to CPU |

### 양대 칩셋 핵심 요약
* **GPU 침묵 실패 패턴 분기:** 기본 GPU(FP16)는 크래시 없이 PowerVR에서 **`SILENT_ZERO` (`L2 0.0000`)**, Adreno 730에서 **`NAN_INF` (`80.8 ms`로 빨라 보이지만 출력 전원 `NaN`)**으로 붕괴합니다.
* **GPU FP32 정밀도 복구 시 속도 역전 & 메모리 폭증:** `FP32` 강제 시 정밀도는 복구(`Cos 0.9965`)되지만 4스레드 CPU 대비 Pixel **`0.32x` (`269.4 ms`, +502.1 MB)**, Fold4 **`0.77x` (`132.8 ms`, +1,237.7 MB)**로 양쪽 모두 느려집니다.
* **NPU Explicit는 CPU 폴백으로 보임:** 양 기기 모두 예외 없이 끝났지만 출력이 CPU와 같아(`Cos 1.0000`, 원소별 차이 `1e-6` 이내) `CPU_FALLBACK_SUSPECTED`로 판정됐고, 더 느렸습니다(`173.3 ms` / `226.5 ms`, `0.45x~0.49x`). Fold4는 같은 실행의 Logcat에 `[npu_registry.cc:34] NPU accelerator could not be loaded and registered: kLiteRtStatusErrorNotFound.` 경고가 남아 폴백이 로그로도 확인됩니다. Pixel은 로그를 읽을 때 버퍼가 이미 밀려 해당 줄을 확인하지 못했습니다. 이 앱에는 Google Tensor용 NPU 런타임(`litert-npu-runtime-google-tensor`)만 들어 있어서, Fold4(Snapdragon)에서는 처음부터 NPU를 쓸 수 없는 구성입니다.
* Pixel NPU 행의 `PSS Δ -589.1`은 앞 GPU 단계가 메모리를 늦게 반납한 영향으로 보입니다(같은 프로세스에서 순차 측정).
* OpenCL GPU 타이밍은 `readFloat()` 동기화까지 포함해 계측합니다.
