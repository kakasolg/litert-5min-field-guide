# 🛠️ LiteRT Truth Probe (MVP)

권한 0개·오버레이 없이 실기기에서 **`CPU (4T)` → `GPU (Default/FP16)` → `GPU (FP32)` → `NPU (Explicit)`** 4단계를 순차 계측하고, **Silent Zero(`L2 < 1e-4`), `NaN/Inf`, Cosine 불일치(`< 0.99`), 속도 역전(`SLOWER_THAN_CPU`)**을 자동 판정하는 최소 진단 앱입니다.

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

### 1) Google Pixel 10 Pro XL (Tensor G5 / PowerVR, Android 17 / API 37)

| Backend | Status | Init (ms) | p50 (ms) | L2 Norm | Cos vs CPU | PSS Δ (MB) | Note |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| CPU (4T) | **BASE** | 289.9 | **89.2** | 1.0000 | 1.0000 | 148.6 | |
| GPU (Default/FP16) | **SILENT_ZERO** | 1528.4 | 147.0 | **0.0000** | **0.0000** | 687.6 | 0.61x vs CPU |
| GPU (FP32 Enforced) | **SLOWER_THAN_CPU** | 1773.2 | **267.0** | 1.0000 | 0.9965 | 500.3 | **0.33x vs CPU** |
| NPU (Explicit) | **SLOWER_THAN_CPU** | 237.8 | 172.9 | 1.0000 | 1.0000 | -590.6 | 0.52x vs CPU |

### 2) Galaxy Z Fold4 (`SM-F936U1`, Snapdragon 8+ Gen 1 / Adreno 730, Android 16 / API 36)

| Backend | Status | Init (ms) | p50 (ms) | L2 Norm | Cos vs CPU | PSS Δ (MB) | Note |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| CPU (4T) | **BASE** | 283.8 | **105.6** | 1.0000 | 1.0000 | 88.6 | |
| GPU (Default/FP16) | **NAN_INF** | 3764.4 | 82.5 | **-** | **-** | 910.4 | 1.28x vs CPU |
| GPU (FP32 Enforced) | **SLOWER_THAN_CPU** | 3356.0 | **133.6** | 1.0000 | 0.9965 | 1236.9 | **0.79x vs CPU** |
| NPU (Explicit) | **SLOWER_THAN_CPU** | 262.4 | 227.2 | 1.0000 | 1.0000 | 70.0 | 0.46x vs CPU |

### 양대 칩셋 핵심 요약
* **GPU 침묵 실패 패턴 분기:** 기본 GPU(FP16)는 크래시 없이 PowerVR에서 **`SILENT_ZERO` (`L2 0.0000`)**, Adreno 730에서 **`NAN_INF` (`82.5 ms`로 빨라 보이지만 출력 전원 `NaN`)**으로 붕괴합니다.
* **GPU FP32 정밀도 복구 시 속도 역전 & 메모리 폭증:** `FP32` 강제 시 정밀도는 복구(`Cos 0.9965`)되지만 4스레드 CPU 대비 Pixel **`0.33x` (`267.0 ms`, +500.3 MB)**, Fold4 **`0.79x` (`133.6 ms`, +1,236.9 MB)**로 양쪽 모두 느려집니다.
* **NPU Explicit 조용한 CPU 폴백:** 양 기기 모두 `kLiteRtStatusErrorNotFound` 경고 후 예외 없이 기본 XNNPACK CPU(`172.9 ms` / `227.2 ms`, `0.46x~0.52x`)로 조용히 폴백하며, OpenCL GPU 타이밍은 `readFloat()` 동기화까지 포함해 계측합니다.
