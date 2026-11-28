# 🤖 AI 위임 프롬프트 모음 (Starter Prompts)

이 파일은 `README.md`에서 의도적으로 생략한 **설치법, Gradle/Xcode 세팅, 모델 변환, 기본 API 보일러플레이트**를 AI 코딩 에이전트에게 10초 만에 위임하기 위한 복붙용 프롬프트 모음입니다.

> **원칙:** 기초 코드는 AI에게 생성시키고, 사람은 **실기기에서 터지는 병목과 정밀도 검증([`README.md`](../README.md))**에만 집중합니다.

---

## 1. Android Gradle & LiteRT 2.x `CompiledModel` 기본 세팅

```text
Android Kotlin(Gradle Kotlin DSL) 프로젝트에 LiteRT 2.x (`com.google.ai.edge.litert:litert`) 의존성을 추가하고,
assets 또는 앱 내부 저장소의 `.tflite` 파일을 `CompiledModel.create()`로 로드해
`Accelerator.CPU` + `CompiledModel.CpuOptions(numThreads = 4)`로 실행하는 최소 보일러플레이트를 작성해 줘.
`TensorBuffer` 생성, int32 입력 쓰기, float32 출력 읽기, `AutoCloseable` 해제 코드까지 포함해 줘.
```

## 2. Pixel Tensor NPU (`litertlm-android`) 매니페스트 & 패키징 세팅

```text
Android Kotlin 프로젝트에서 `litertlm-android`의 `EmbeddingEngine`과
`com.google.ai.edge.litert:litert-npu-runtime-google-tensor` AAR을 사용해
Pixel Tensor NPU 백엔드(`Backend.NPU(nativeLibraryDir = applicationInfo.nativeLibraryDir)`)를 요청하려 해.
필요한 `app/build.gradle.kts` (`abiFilters`, `useLegacyPackaging = true`) 설정과
`AndroidManifest.xml`의 `uses-native-library` (`libedgetpu_client.google.so`, `libedgetpu_litert.so`, `libedgetpu_util.so`) 선언을 작성해 줘.
```

## 3. PyTorch 모델 → 고정 시퀀스 `.tflite` 변환 & 참조 `.npz` 추출

```text
Hugging Face 텍스트 임베딩 모델을 `litert-torch`(구 `ai-edge-torch`)로
입력 시퀀스 길이 64 고정(`.tflite`)으로 변환하는 Python 스크립트를 작성해 줘.
동시에 동일한 테스트 문장 8개에 대해 원본 PyTorch 모델의 입력 토큰(`inputs.npz`)과
출력 임베딩(`reference.npz`)을 저장해서, `litert-precision-guard`로 차등 검증할 수 있게 만들어 줘.
```

## 4. ML Kit GenAI Prompt API (`Generation.getClient`) 기본 세팅

```text
Android Kotlin 프로젝트에 `com.google.mlkit:genai-prompt` 의존성을 추가하고,
`Generation.getClient(generationConfig { modelConfig = modelConfig { ... } })`로 클라이언트를 생성한 뒤
`getBaseModelName()`으로 실제 해석된 온디바이스 Gemini Nano 모델 이름을 Logcat에 출력하는 최소 코드를 작성해 줘.
```

## 5. iOS SwiftPM (`LiteRT-Swift`) 패키지 추가 & 기본 추론 세팅

```text
iOS SwiftPM(`Package.swift`)에 공식 `https://github.com/google-ai-edge/LiteRT-Swift` (2.3.0 이상) 패키지를 추가하고,
`LiteRT` 모듈의 `CompiledModel`로 번들 내 `.tflite` 파일을 로드해 CPU/Metal에서 추론하는 최소 Swift 예제를 작성해 줘.
(주의: `google-ai-edge/LiteRT` 모노레포 대신 `LiteRT-Swift` 패키지를 사용할 것)
```

## 6. `truth-probe` 테스트 모델 준비 & ADB 빌드 세팅

```text
Hugging Face 또는 공개 저장소에서 테스트용 경량 `.tflite`(또는 `.litertlm`) 모델을 내려받아
Android 기기의 `/data/local/tmp/model.tflite`로 `adb push`하고,
`truth-probe/` Android 프로젝트를 Gradle로 빌드·설치한 뒤
`adb shell am start -n io.github.kakasolg.truthprobe/.MainActivity --es model_path /data/local/tmp/model.tflite --ez auto_run true`로
자동 실행하고 Logcat에서 결과를 수집하는 셸 커맨드 순서를 알려줘.
```

---

## 🔗 공식 문서 바로가기
* [Google AI Edge — LiteRT 공식 문서](https://ai.google.dev/edge/litert)
* [LiteRT-Swift 공식 패키지 (iOS)](https://github.com/google-ai-edge/LiteRT-Swift)
* [ML Kit GenAI Prompt API (Android)](https://developers.google.com/ml-kit/genai/prompt/android)
