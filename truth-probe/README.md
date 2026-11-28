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

## 📊 실측 리포트 예시 (Pixel 10 Pro XL, Android 17 / API 37)

* **Model:** `embeddinggemma-300M_seq256_mixed-precision.tflite` (LiteRT `2.3.2` + `litert-gpu:2.3.2`)

| Backend | Status | Init (ms) | p50 (ms) | L2 Norm | Cos vs CPU | PSS Δ (MB) | Note |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| CPU (4T) | **BASE** | 289.9 | **89.2** | 1.0000 | 1.0000 | 148.6 | |
| GPU (Default/FP16) | **SILENT_ZERO** | 1528.4 | 147.0 | **0.0000** | **0.0000** | 687.6 | 0.61x vs CPU |
| GPU (FP32 Enforced) | **SLOWER_THAN_CPU** | 1773.2 | **267.0** | 1.0000 | 0.9965 | 500.3 | **0.33x vs CPU** |
| NPU (Explicit) | **SLOWER_THAN_CPU** | 237.8 | 172.9 | 1.0000 | 1.0000 | -590.6 | 0.52x vs CPU |

* **실측 포인트:**
  * `GPU (Default/FP16)`는 예외 없이 `L2 Norm 0.0000` (`SILENT_ZERO`)을 출력하며, `GPU (FP32 Enforced)`는 정밀도를 복구(`Cos 0.9965`)하지만 4스레드 CPU보다 3배 느립니다(`0.33x`).
  * `NPU (Explicit)`는 Logcat에 `NPU accelerator could not be loaded and registered: kLiteRtStatusErrorNotFound`가 찍히고도 예외 없이 기본 XNNPACK CPU로 조용히 폴백(`172.9 ms`)했습니다.
  * OpenCL GPU의 `model.run()`은 비동기 enqueue(~0.2 ms)만 수행하므로, `TruthProbeRunner.kt`는 `outputBuffers[0].readFloat()` 호스트 동기화까지 타이머 루프에 포함해 실제 지연시간을 계측합니다.
