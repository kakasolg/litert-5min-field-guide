# ⚡ LiteRT 5-Minute Field Guide

> **이 리포지토리에는 설치법, Gradle/Xcode 세팅, 모델 변환 명령어, 기본 API 문법이 없습니다.**  
> 요즘 AI에게 물어보면 10초 만에 나오는 기초 설명은 과감히 생략하고, **실제 기기에 올렸을 때만 터지는 현장 병목·침묵의 실패(Silent Failure)·아키텍처 선택 기준**만 5분 프레임으로 압축했습니다.  
> 기초 보일러플레이트가 필요하다면 [LiteRT 공식 문서](https://ai.google.dev/edge/litert) 또는 [AI 위임 프롬프트 모음](./ai-delegation/starter-prompts.md)을 먼저 사용하세요.

---

## LiteRT란? (딱 3줄)

**LiteRT**(구 TensorFlow Lite)는 클라우드 서버의 AI 모델을 스마트폰·엣지 기기 안에서 오프라인으로 실행하는 온디바이스 추론 엔진입니다.  
레스토랑 주방(클라우드 GPU)에서 요리해 배달받는 대신, **내 손안의 휴대용 버너(CPU/GPU/NPU)에 밀키트(`.tflite`/`.litertlm`)를 올려 즉석 조리하는 구조**입니다.  
네트워크 지연과 API 비용을 0으로 줄이는 대신, **기기마다 다른 화력(하드웨어)과 냄비 크기(메모리)를 직접 통제해야 하는 현장 싸움**이 시작됩니다.

---

## 🧭 1분 의사결정 치트시트 (Decision Matrix)

실기기에 모델을 올리기 전, 아래 4가지 질문에 먼저 답하세요.

| 현장 상황 / 증상 | 흔한 착각 (함정) | 실전 선택 기준 (Action) | 상세 프레임 |
| :--- | :--- | :--- | :---: |
| **가속기(Delegate) 선택** | "NPU/GPU 켜면 무조건 빠르다" | 요청 성공 ≠ NPU 실행. 자동 폴백을 끄고 실측한 뒤 모델별로 고정 | [Frame 01](#frame-01-하드웨어-경로-라우팅-npu를-요청했다고-npu에서-도는-게-아니다) |
| **텍스트 임베딩 지연 튜닝** | "`Interpreter`에 스레드 4개 주면 빠르겠지" | `CompiledModel` + `CpuOptions` 전환 & 시퀀스 길이 `64`/`256` 고정 | [Frame 02](#frame-02-고정-시퀀스--엔진-선택-스레드-4개-줬는데-왜-1코어만-돌지) |
| **양자화 모델 GPU 가속** | "크래시 안 나고 값 나왔으니 정상" | 기본 FP16 GPU는 `0벡터`/`NaN` 침묵 실패 발생. CI에서 CPU/원본과 차등 검증 | [Frame 03](#frame-03-침묵의-실패-방어-크래시-없이-0벡터와-nan을-뱉는-gpu) |
| **멀티 모델(Gemini Nano) 교차 호출** | "빠른 모델·고품질 모델 클라이언트 2개 띄워놓고 번갈아 쓰자" | 다른 베이스 모델을 번갈아 부르면 5~9배 느려진 조합이 있음(Pixel 10 Pro XL). 교차 지연을 실측하고, 느리면 모델별로 묶어 처리 | [Frame 04](#frame-04-멀티-모델-스위칭의-늪-클라이언트-2개-번갈아-부르니-59배-지연) |

---

## 🛠️ 실전 샘플: LiteRT 기기 진실 탐지기 ([`truth-probe/`](./truth-probe/))

* 새 기기나 새 LiteRT 버전에서 **"GPU에서 0벡터/NaN이 터지지 않는지, NPU 요청이 조용히 CPU로 빠진 것으로 보이지 않는지"**를 **권한 0개·오버레이 없이** 순차 계측하는 최소 진단 앱입니다. `.tflite`는 4단계(`CPU 4T` → `GPU Default` → `GPU FP32` → `NPU Explicit`), `.litertlm`은 3단계(`CPU` → `GPU` → `NPU Explicit`)입니다.
* 실제로 어느 하드웨어에서 돌았는지는 LiteRT API가 알려 주지 않습니다. 그래서 NPU 출력이 CPU 기준선과 소수점 반올림 수준까지 같으면 `CPU_FALLBACK_SUSPECTED`로 표시하고, 최종 확인은 Logcat에 맡깁니다.
* **실제 입력과 참조 출력:** 합성 입력 대신 실제 입력 `.npz`를 넣고, 원본 PyTorch 등에서 만든 참조 출력 `.npz`와 모든 백엔드(CPU 포함)를 비교할 수 있습니다. 형식은 [`litert-precision-guard`](https://github.com/kakasolg/litert-precision-guard)와 같고, 예시 입력·참조가 [`truth-probe/samples/`](./truth-probe/samples/embeddinggemma-seq256/)에 있습니다.
* **LLM:** `--es kind llm`으로 `.litertlm` LLM을 백엔드마다 그리디 생성해 내장 프롬프트의 답 검사와 TTFT·prefill·decode 속도를 비교합니다. Gemma 4 E2B의 GPU 전용 파일(`-gpu.litertlm`)은 LiteRT-LM `0.20.0`에서 Pixel 10·11 Pro XL(PowerVR)의 GPU에서 FP16·FP32 모두 예외 없이 깨진 글자를 냈고, 같은 파일을 돌린 Fold4(Adreno)와, 일반 파일을 돌린 두 Pixel은 4/4였습니다([재시험](./truth-probe/README.md#powervr에서--gpu-번들-재시험)). `0.18.0`에서는 일반 파일도 Pixel GPU 기본 활성화에서 소수 질문에 `11, 1 lottery, 13`이라고 틀렸습니다([결과](./truth-probe/README.md#llm-llm-모드)).
* **분류 모델:** `--es kind classifier`로 출력을 클래스 점수로 비교합니다(top-1 일치·top-5·KL, 정답 라벨이 있으면 정확도). MobileNet V2에서 Fold4 GPU는 CPU보다 약 3배 빠르고 1위도 같았지만, FP16 softmax 확률이 흔들렸습니다(KL 최대 0.31)([결과](./truth-probe/README.md#분류-모델-classifier-모드)).
* **NPU 전용 파일 검증:** CPU에서 못 도는 NPU용 파일은 같은 모델의 CPU용 파일을 기준선으로 지정해 비교합니다. Pixel 10 Pro XL에서 EmbeddingGemma 2의 Tensor G5 파일이 NPU에서 CPU 대비 약 3배 빠르고 Cos 0.9996으로 맞았습니다([결과](./truth-probe/README.md#실제-모델-embeddinggemma-2-440m-텍스트비전)).
* **실행 전 확인:** 실행 전에 시그니처·입출력 타입을 읽어, FLOAT32 출력이 없거나 `.npz` 키·크기가 모델과 맞지 않으면 이유를 보여 주고 실행하지 않습니다.
* [`TruthProbeRunner.kt`](./truth-probe/app/src/main/java/io/github/kakasolg/truthprobe/TruthProbeRunner.kt)가 `Init`, `p50`, `L2 Norm`, `Cosine vs CPU/Ref`, `PSS Δ`를 판정합니다. 앱 화면은 결과 카드·요약 배너로 보여 주고, Markdown 복사·JSON 공유, `report.md`/`report.json`/백엔드별 출력 `.npz` 저장, `adb shell am start ... --ez auto_run true` CLI 자동화를 지원합니다([사용법](./truth-probe/README.md)).
* **양대 칩셋 실측 요약** (`embeddinggemma-300M` seq256, LiteRT `2.3.2`):
  * **Pixel 10 Pro XL (Tensor G5 / PowerVR):** `CPU 4T` **85.7 ms** vs `GPU FP16` **SILENT_ZERO** (`L2 0.0000`) vs `GPU FP32` **269.4 ms** (`0.32x`)
  * **Galaxy Z Fold4 (Snapdragon 8+ Gen 1 / Adreno 730):** `CPU 4T` **102.5 ms** vs `GPU FP16` **NAN_INF** (`80.8 ms`, 출력 `NaN`) vs `GPU FP32` **132.8 ms** (`0.77x`, PSS `+1,237.7 MB`)
  * 두 기기 모두 `GPU FP32`에서 속도가 역전됩니다. `NPU Explicit`는 예외 없이 끝났지만 출력이 CPU와 같고(`Cos 1.0000`) 더 느려서 `CPU_FALLBACK_SUSPECTED`로 판정됐습니다. 두 기기 모두 Logcat의 `kLiteRtStatusErrorNotFound` 경고로 폴백이 확인됩니다(이 앱에는 Google Tensor용 NPU 런타임만 들어 있어 Fold4에서는 NPU를 쓸 수 없는 구성입니다) → [전체 비교표 보기](./truth-probe/README.md#-실측-리포트-비교-embeddinggemma-300m_seq256_mixed-precisiontflite-litert-232)
* 모델 파일은 포함하지 않습니다. `adb push your_model.tflite /data/local/tmp/model.tflite`로 넣고 바로 실행하세요([모델 준비 AI 위임 프롬프트](./ai-delegation/starter-prompts.md#6-truth-probe-테스트-모델-준비--adb-빌드-세팅)).

---

## Frame 01. 하드웨어 경로 라우팅: "NPU를 요청했다고 NPU에서 도는 게 아니다"

### 1) 기존 방식의 한계
많은 팀이 *"NPU → GPU → CPU 자동 폴백"*을 걸어두고 앱이 잘 돌면 NPU가 작동했다고 믿습니다. 하지만 LiteRT-LM의 공개 응답 API(`EmbeddingResponse`)는 **실제 연산이 어느 하드웨어에서 실행됐는지 반환하지 않습니다.** 자동 폴백 뒤에 숨은 초기화 실패 때문에 실제로는 CPU에서 돌고 있어도 알아채지 못합니다.

### 2) 멘탈 모델: 택배 "새벽배송 요청" 메모
주문서에 *"새벽배송 부탁합니다"*(`Backend.NPU`)라고 적고 자동 대체 옵션을 켜두면, 물류 센터에 새벽배송 기사(NPU 디스패치 라이브러리)가 없을 때 조용히 일반 택배(CPU)로 바뀝니다. **수령인은 박스가 도착했으니(예외 없음) 새벽배송으로 온 줄 착각**합니다.

### 3) 최소 실행 코드 (MVP: LiteRT-LM `EmbeddingEngine` 명시적 백엔드 요청)
*출처(요약해 옮김): [`kakasolg/pixel-litert-embedding-example` — `ProbeRunner.kt`](https://github.com/kakasolg/pixel-litert-embedding-example/blob/main/app/src/main/java/fyi/moko/litertembedprobe/ProbeRunner.kt)*

```kotlin
// 자동 폴백을 끄고 요청한 백엔드 그대로 초기화 실패 여부를 확인한다.
val requestedBackend = when (backend) {
    ProbeBackend.CPU -> Backend.CPU()
    ProbeBackend.NPU -> Backend.NPU(nativeLibraryDir = nativeLibraryDir)
}
val config = EmbeddingEngineConfig(
    modelPath = modelFile.absolutePath,
    backend = requestedBackend,
    visionBackend = requestedBackend,
    cacheDir = cacheDir.absolutePath,
    maxInputLength = 256,
)
val engine = EmbeddingEngine(config).apply { initialize() }
val textVec = engine.computeEmbedding(listOf(InputData.Text(sentText))).embedding
val imgVec  = engine.computeEmbedding(listOf(InputData.Image(imageBytes))).embedding
```

### 4) 실전 병목 & 함정 경고
* **확인된 패키징 조건:** Pixel Tensor NPU 요청은 `Backend.NPU(nativeLibraryDir = applicationInfo.nativeLibraryDir)` 전달, `abiFilters("arm64-v8a")`, `useLegacyPackaging = true`, 매니페스트의 `libedgetpu_*.so` (`uses-native-library`) 선언을 모두 맞춘 상태에서 확인했습니다(원본 저장소와 Google 공식 TPU 샘플의 공통 설정). 이 중 하나가 빠지면 어떻게 실패하는지는 확인하지 않았습니다.
* **요청 백엔드 ≠ 실제 실행 백엔드:** 프로브/진단 단계에서는 **절대 자동 CPU 재시도를 넣지 말고**, 실패 예외 클래스와 Logcat 마커를 분리 기록하세요.
* 🔬 **실기기 검증 리포지토리:** 👉 [`kakasolg/pixel-litert-embedding-example`](https://github.com/kakasolg/pixel-litert-embedding-example) *(Pixel 10 Pro XL Tensor G5, `embeddinggemma-2-text-vision-440m`: CPU 요청과 NPU 요청 모두 초기화·이미지/텍스트 임베딩·종료까지 완료. 실제 실행 하드웨어와 NPU에서 돈 연산 비율은 공개 API로 알 수 없어 미확인, 성능은 미측정)*

### 5) 탐색 유도 키워드 (AI 위임)
* **세팅 위임:** `"Android Kotlin litertlm-android Gradle setup and uses-native-library manifest for Google Tensor NPU"`
* **심화 키워드:** `LiteRT-LM EmbeddingEngine vs LlmInference`, `Google Tensor NPU dispatch AAR`, `Android useLegacyPackaging nativeLibraryDir`

---

## Frame 02. 고정 시퀀스 & 엔진 선택: "스레드 4개 줬는데 왜 1코어만 돌지?"

### 1) 기존 방식의 한계
임베딩 모델(`.tflite`)을 기본 긴 컨텍스트(예: 2048 토큰) 그대로 올리거나 고전 `Interpreter` API에 `setNumThreads(4)`를 주고 끝내는 경우가 많습니다. 실기기 측정 결과(LiteRT 2.1.x, Galaxy Z Fold4), Android `Interpreter` 바인딩은 **스레드를 4개로 설정해도 실제로는 코어 1개(평균 0.92코어)만 쓰는 병목**이 있었습니다. 또 입력 길이가 고정이라 짧은 문장도 매번 고정 길이 전체를 계산하므로, 길이를 크게 잡을수록 지연이 그만큼 늘어납니다(Pixel 11 Pro XL, 1스레드 `Interpreter`: seq64 약 30 ms, seq256 약 148 ms).

### 2) 멘탈 모델: 1인용 김밥에 대형 뷔페 접시 쓰기
짧은 영수증 텍스트(40토큰)를 2048토큰짜리 입력 틀에 넣는 것은 **김밥 한 줄을 20인용 뷔페 접시에 담아 설거지하는 것**과 같습니다. 접시 크기를 `64`/`256` 토큰으로 딱 맞게 줄이고, 설거지 인원도 실제로 4명이 같이 붙는 주방(`CompiledModel` + `CpuOptions`)으로 바꿔야 합니다.

### 3) 최소 실행 코드 (MVP: `Interpreter` 시그니처 확인 후 `CompiledModel` CPU 4스레드 전환)
*출처: [`kakasolg/embeddinggemma-litert-short-seq` — `EmbeddingGemmaEmbedder.kt`](https://github.com/kakasolg/embeddinggemma-litert-short-seq/blob/main/android/app/src/main/java/io/github/kakasolg/phototextsearch/EmbeddingGemmaEmbedder.kt)*

```kotlin
// 1) 시그니처 검사용 Interpreter를 반드시 먼저 닫는다 (동시 로드 시 PSS +366MB 스파이크 방지)
itp.close()

// 2) LiteRT 2.x CompiledModel + CpuOptions로 실제 멀티스레드 CPU 가속 활성화
val compiled = CompiledModel.create(
    modelFile.absolutePath,
    CompiledModel.Options(Accelerator.CPU).apply {
        cpuOptions = CompiledModel.CpuOptions(numThreads, null, null)
    },
)
val inputBuffers = compiled.createInputBuffers()
val outputBuffers = compiled.createOutputBuffers()
```

### 4) 실전 병목 & 함정 경고
* **고전 `Interpreter`의 1코어 함정:** `CompiledModel` + `CpuOptions(4)`로 전환하면 사실상 같은 벡터(최대 차이 `3e-8`)를 내면서 **Pixel 11 Pro XL·Fold4에서 1.3배 이상, Fold4에서는 약 1.8배 더 빨랐습니다.**
* **동시 로드 메모리 스파이크:** 시그니처 확인용 `Interpreter`를 닫지 않고 `CompiledModel`을 생성하면 직후 PSS 메모리가 `+242MB` 대신 **`+366MB`**까지 올랐습니다(Fold4).
* **체크포인트별 텐서 이름 뭉개짐:** 변환기(`litert-torch`)가 입력 텐서 이름을 `serving_default_args_0`처럼 덮어쓰는 경우가 흔하므로, 하드코딩 대신 첫 실행 시 텐서 시그니처를 읽어 매핑하세요.
* 🔬 **실기기 벤치마크 리포지토리:** 👉 [`kakasolg/embeddinggemma-litert-short-seq`](https://github.com/kakasolg/embeddinggemma-litert-short-seq) *(64/256 고정 토큰 빌드. Pixel 11 Pro XL 1스레드 `Interpreter` 첫 실행 기준 seq64 약 30 ms/text·seq256 약 148 ms/text, 원본 대비 평균 코사인 유사도 0.9985)*

### 5) 탐색 유도 키워드 (AI 위임)
* **세팅 위임:** `"Android Kotlin LiteRT 2.x CompiledModel TensorBuffer read write int32 float32 boilerplate"`
* **심화 키워드:** `LiteRT Interpreter vs CompiledModel XNNPACK threading`, `EmbeddingGemma fixed sequence length export`, `litert-torch serving_default_args`

---

## Frame 03. 침묵의 실패 방어: "크래시 없이 0벡터와 NaN을 뱉는 GPU"

### 1) 기존 방식의 한계
양자화(INT8/Mixed) `.tflite` 모델에 GPU Delegate를 붙였을 때 앱이 안 죽고 `[1, 768]` 배열이 반환되면 통과로 간주합니다. 하지만 현장에서는 **예외가 단 하나도 발생하지 않으면서 출력 전체가 `0.0`이거나 `NaN`으로 오염되는 Silent Failure**가 GPU 벤더별로 다르게 터집니다.

### 2) 멘탈 모델: 영수증 잉크가 다 떨어진 카드 단말기
단말기가 "결제 완료!" 소리를 내며 종이(출력 텐서)를 뽑아줬는데, **정작 종이를 보니 백지(`0.0000`)이거나 깨진 문자(`NaN`)**인 상황입니다. 에러 코드가 없으므로 검색 품질이 0%로 떨어질 때까지 아무도 모릅니다.

### 3) 최소 실행 코드 (MVP: CPU vs GPU vs GPU-FP32 및 원본 참조 차등 검증)
*출처: [`kakasolg/litert-precision-guard` — `verifier.py` / CLI](https://github.com/kakasolg/litert-precision-guard/blob/main/litert_precision_guard/verifier.py)*

```bash
# 1) CPU(XNNPACK) 기준선 vs 기본 GPU(FP16/Mixed) vs FP32 강제 GPU 자동 대조
litert-precision-guard path/to/model.tflite

# 2) CPU 자체 변환 오류까지 잡기 위해 원본 PyTorch 출력(.npz)과 차등 검증
litert-precision-guard model.tflite --inputs inputs.npz --reference reference.npz
```

```python
# Python API로 CI 게이트 구성 시 (verifier.py 실제 정의)
DEFAULT_BACKENDS = [
    BackendConfig(name="cpu",      accelerator="cpu", enforce_f32=False, description="CPU Baseline (XNNPACK)"),
    BackendConfig(name="gpu",      accelerator="gpu", enforce_f32=False, description="GPU Default (FP16 / Mixed)"),
    BackendConfig(name="gpu-fp32", accelerator="gpu", enforce_f32=True,  description="GPU FP32 Enforced"),
]
# Silent Zero (norm < 1e-4), NaN/Inf, REFERENCE_MISMATCH(cosine < 0.99) 자동 탐지
report = verify_output_files("reference.npz", "device_outputs.npz", min_cosine_similarity=0.99)
```

### 4) 실전 병목 & 함정 경고
* **GPU 벤더별 침묵 실패 실측:** EmbeddingGemma 양자화 모델에 기본 GPU Delegate를 쓰면 **PowerVR(Tensor G5)은 `norm 0.0000` (전원 0벡터)**, **Adreno 730(Snapdragon 8+ Gen 1)은 `23,040 / 23,040` 전원 `NaN`**을 예외 없이 출력합니다.
* **FP32 강제 시 속도 역전의 함정:** FP32를 강제하면 정밀도는 복구되지만(CPU 대비 Cosine: 원본 저장소 PowerVR `0.9991`·Adreno `0.9988~0.9993`, truth-probe 합성 입력 `0.9965`), 4스레드 `CompiledModel` CPU와 비교하면 **PowerVR·Adreno 양쪽 모두 GPU FP32가 오히려 더 느렸습니다**(truth-probe: Pixel 10 Pro XL `0.32x`, Fold4 `0.77x` / 원본 저장소 Fold4 `0.73~0.80x`). 느린 1스레드 `Interpreter`를 기준선으로 삼으면 GPU가 빠르다는 착시에 빠집니다. 실제로 원본 저장소는 처음에 Adreno GPU FP32가 `1.53x` 빠르다고 적었다가, 4스레드 CPU로 다시 재고 정정했습니다.
* 🔬 **자동 검증 도구 리포지토리:** 👉 [`kakasolg/litert-precision-guard`](https://github.com/kakasolg/litert-precision-guard) *(양자화 모델 GPU Delegate의 Zero-vector / NaN / Reference mismatch 자동 탐지 CLI & Python 도구)*

### 5) 탐색 유도 키워드 (AI 위임)
* **세팅 위임:** `"Save PyTorch model inputs and outputs as numpy .npz for LiteRT differential testing"`
* **심화 키워드:** `LiteRT GPU Delegate FP16 overflow Gemma activations`, `enforce_f32 GPU vs XNNPACK 4 threads`, `silent zero vector quantized delegate`

---

## Frame 04. 멀티 모델 스위칭의 늪: "클라이언트 2개 번갈아 부르니 5~9배 지연"

### 1) 기존 방식의 한계
온디바이스 생성형 AI(ML Kit GenAI / AICore Gemini Nano)를 쓸 때 *"가벼운 작업은 `FAST`, 무거운 작업은 `FULL`"* 전략으로 두 개의 `GenerativeModel` 클라이언트를 띄워두고 번갈아 호출합니다. 클라이언트를 미리 생성해 뒀으니 빠를 것 같지만, 재현된 조합(Pixel 10 Pro XL, `PREVIEW+FAST` ↔ `STABLE+FULL`)에서는 **호출당 지연시간이 ~1초에서 5~9초로 늘었습니다.**

### 2) 멘탈 모델: 주방 화구가 1개뿐인 식당
손님이 *"짜장면(`nano-v4-fast`) 하나, 스테이크(`nano-v3`) 하나, 다시 짜장면 하나"*를 번갈아 주문합니다. 주방에 화구(AICore 상주 메모리 슬롯)가 1개뿐이라 **매 주문마다 중식 웍을 치우고 프라이팬을 새로 달구는 시간(모델 언로드 + 리로드)**이 요리 시간의 5~9배를 잡아먹습니다.

### 3) 최소 실행 코드 (MVP: 서로 다른 베이스 모델로 해석되는 듀얼 클라이언트 재현)
*출처: [`kakasolg/mlkit-genai-model-switch-slowdown` — `MainActivity.kt`](https://github.com/kakasolg/mlkit-genai-model-switch-slowdown/blob/master/app/src/main/java/dev/kakasolg/aicoredualclientrepro/MainActivity.kt)*

```kotlin
private fun client(stage: Int, pref: Int): GenerativeModel =
    Generation.getClient(
        generationConfig {
            modelConfig = modelConfig {
                releaseStage = stage
                preference = pref
            }
        },
    )

// ⚠️ 함정 트리거: getBaseModelName()이 다른 두 모델을 번갈아 호출하면 매 호출마다 리로드 발생
val fastClient = client(ModelReleaseStage.PREVIEW, ModelPreference.FAST) // 예: nano-v4-fast
val fullClient = client(ModelReleaseStage.STABLE,  ModelPreference.FULL) // 예: nano-v3
// Pixel 10 Pro XL, A -> B -> A -> B 교차 호출: 단일 클라이언트 p50 991ms -> 교차 호출 4,967~8,867ms (5~9x 지연)
// (10회 반복 중 7회째에 할당량 오류로 중단된 실행의 완료 호출 13건 기준)
```

### 4) 실전 병목 & 함정 경고
* **트리거는 클라이언트 개수가 아니다:** 같은 베이스 모델을 가리키는 클라이언트 2개(~1007ms)나 샘플링 파라미터(`temperature`, `maxOutputTokens`)만 다른 호출(~994ms)은 느려지지 않습니다. 느려진 것은 **`getBaseModelName()`이 서로 다른 두 모델(`nano-v4-fast` ↔ `nano-v3`)을 번갈아 부른 조합**이었습니다.
* **베이스 모델이 다르다고 항상 느린 것도 아니다:** Pixel 11 Pro XL에서 `nano-v4-fast` ↔ `nano-v4-full`을 번갈아 부른 경우는 p50 333ms로 정상이었습니다. 원본 저장소는 AICore가 모델을 하나만 올려 두고, 모델 세대나 릴리스 트랙이 다를 때 다시 올리는 것으로 추정하지만 원인은 확인되지 않았습니다.
* **아키텍처 해결책:** 파이프라인에서 두 모델이 모두 필요하면 먼저 두 클라이언트의 `getBaseModelName()`과 교차 호출 지연을 실측하세요. 느려지는 조합이라면 **건별로 교차 호출(`A→B→A→B`)하지 말고, `A` 작업을 모두 처리한 뒤 `B`로 전환(`A→A→A → B→B→B`)**하세요.
* 🔬 **실기기 재현 리포지토리:** 👉 [`kakasolg/mlkit-genai-model-switch-slowdown`](https://github.com/kakasolg/mlkit-genai-model-switch-slowdown) *(Pixel 10 Pro XL에서 지연 재현, Pixel 11 Pro XL에서는 다른 모델 조합이 정상임을 확인한 대조 재현 앱)*

### 5) 탐색 유도 키워드 (AI 위임)
* **세팅 위임:** `"Android Kotlin ML Kit GenAI Prompt API Generation.getClient and getBaseModelName check"`
* **심화 키워드:** `Android AICore Gemini Nano resident model eviction`, `ML Kit GenAI ModelReleaseStage ModelPreference`, `on-device LLM pipeline batching`

---

## 🍎 Bonus: iOS (SwiftPM / XCFramework) 빌드 함정 (3줄 요약)

1. 업스트림 모노레포(`google-ai-edge/LiteRT`)를 SwiftPM 의존성으로 직접 추가하면, iOS와 무관한 Android/데스크톱 바이너리(`.so`, `.dylib`)의 Git LFS 체크아웃 때문에 **`error: Git LFS is not installed`** 또는 로컬 미러 체크아웃 실패([`LiteRT#8521`](https://github.com/google-ai-edge/LiteRT/issues/8521))가 발생합니다.
2. 과거에는 LFS를 제거한 포크([`kakasolg/LiteRT`](https://github.com/kakasolg/LiteRT))로 우회해야 했으나, 이제는 공식 경량 패키지인 **[`google-ai-edge/LiteRT-Swift`](https://github.com/google-ai-edge/LiteRT-Swift)** (`from: "2.3.0"`)를 사용하면 XCFramework 릴리스 에셋만 깔끔하게 내려받습니다.
3. Apple Core AI / Metal FP16 경로에서도 Gemma 3 계열 활성화 오버플로우로 인한 `NaN` 임베딩 이슈가 보고되므로, iOS 역시 배포 전 [Frame 03](#frame-03-침묵의-실패-방어-크래시-없이-0벡터와-nan을-뱉는-gpu)의 `--outputs` 참조 비교로 출력 무결성을 검증하세요.

---

## 라이선스

- **코드:** `truth-probe/`의 소스 코드와 프로젝트 파일은 [MIT License](./LICENSE)입니다. 단 Gradle wrapper(`truth-probe/gradlew`, `truth-probe/gradle/wrapper/`)는 Gradle의 Apache License 2.0을 따릅니다.
- **문서:** Markdown 파일(`README.md`, `ai-delegation/starter-prompts.md`, `truth-probe/README.md`)은 [CC BY 4.0](./LICENSE-docs)입니다.

이 저장소는 개인 프로젝트이며 Google과 관련이 없고 Google의 검토나 승인을 받지 않았습니다. LiteRT, Gemma, Gemini, Pixel, Android는 Google LLC의 상표입니다.
