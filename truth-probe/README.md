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
