# 🛠️ LiteRT Truth Probe

권한 0개·오버레이 없이 실기기에서 **`CPU (4T)` → `GPU (Default/FP16)` → `GPU (FP32)` → `NPU (Explicit)`** 4단계(`.litertlm`은 `CPU` → `GPU` → `NPU` 3단계)를 순차 계측하고, **Silent Zero(`L2 < 1e-4`), `NaN/Inf`, Cosine 불일치(`< 0.99`), 참조 출력 불일치, 속도 역전(`SLOWER_THAN_CPU`)**을 자동 판정하는 진단 앱입니다.

| 실행 결과 요약 | 결과 카드 |
| :---: | :---: |
| <img src="docs/screenshot-summary.png" width="300" alt="한 백엔드가 오류 없이 틀린 출력을 냈다는 요약과 CPU·GPU 결과 카드"> | <img src="docs/screenshot-results.png" width="300" alt="GPU FP32와 NPU 결과 카드, 내보내기 버튼과 저장 폴더"> |

<sub>Pixel 10 Pro XL, `embeddinggemma-300M_seq256_mixed-precision.tflite`, 실제 입력 8개와 참조 출력(`samples/embeddinggemma-seq256/`).</sub>

## 1분 실행 (모델 파일은 리포지토리에 포함되지 않습니다)

1. 테스트할 `.tflite` 또는 `.litertlm` 파일을 기기에 넣습니다. 앱의 **Browse** 버튼으로 기기 안 파일을 골라도 됩니다(앱 캐시로 복사, 저장소 권한 불필요).
   ```bash
   adb push your_model.tflite /data/local/tmp/model.tflite
   ```
2. 앱에서 **Check model** → **Run probe**를 누르거나, ADB 인텐트로 자동 실행합니다:
   ```bash
   adb shell am start -n io.github.kakasolg.truthprobe/.MainActivity \
     --es model_path /data/local/tmp/model.tflite --ez auto_run true
   adb logcat -s TruthProbe
   ```
3. Logcat에 `RUN DIR: <폴더>`가 먼저 찍히고, 끝나면 Markdown 표, `JSON: {...}`, `SAVED: <폴더>`가 찍힙니다. 저장 폴더에는 `report.md`, `report.json`, 백엔드별 출력 `outputs_<backend>.npz`(LLM은 `.txt`), 단계별 시각을 남기는 `progress.log`가 있습니다. 보고서는 백엔드가 하나 끝날 때마다 *Partial report*로 먼저 저장되므로, 중간에 멈추거나 죽어도 그때까지의 결과가 남습니다:
   ```bash
   adb pull /sdcard/Android/data/io.github.kakasolg.truthprobe/files/runs/
   ```

| 인텐트 extra | 뜻 |
| :--- | :--- |
| `--es model_path` | 모델 경로 (`.tflite` / `.litertlm`) |
| `--es inputs_npz` | 실제 입력 `.npz` (생략하면 합성 입력) |
| `--es reference_npz` | 참조 출력 `.npz` (`inputs_npz`가 있어야 함) |
| `--ei threads` / `--ei runs` | CPU 스레드 수(기본 4) / p50을 잴 반복 횟수(기본 5) |
| `--es kind llm` | `.litertlm` LLM을 그리디로 생성해 답 검사·속도를 비교 (아래 참고) |
| `--es kind classifier` | `.tflite` 출력을 클래스 점수로 비교 (top-1·top-5·KL. 아래 참고). 기본은 `embedding` |
| `--es baseline_model` | CPU 단계만 이 파일로 돌림 (NPU 전용 모델 파일을 검증할 때. 아래 참고) |
| `--es text` | `.litertlm` 임베딩 모델이 임베딩할 문장, LLM 모드에서는 내장 프롬프트 대신 쓸 프롬프트 |
| `--es stages` | 돌릴 백엔드 (`gpu_default,gpu_fp32,npu` 중 쉼표로. CPU는 항상 포함) |
| `--ei warmup` | 워밍업 횟수 (기본 1, 0~5) |
| `--ez fresh_cache true` | `.litertlm`: 백엔드의 컴파일 캐시를 지우고 시작 |
| `--es gpu_ir_model` | LLM 모드: `ExperimentalFlags.gpuUseIrModel`을 `on` / `off` / `default`(기본)로 |
| `--ez benchmark false` | LLM 모드: LiteRT-LM 벤치마크 정보를 끔 (속도는 비고 벽시계 시간만 저장) |
| `--ei init_timeout_s` / `--ei first_token_timeout_s` / `--ei generation_timeout_s` | LLM 모드 제한 시간: 엔진 생성(기본 300초) / 첫 토큰(60초) / 그 밖의 각 단계(180초) |
| `--ez auto_run true` | 바로 실행 |

`kind`, `stages`, `gpu_ir_model`의 값이 틀리면 기본값으로 대신하지 않고 인텐트를 거부합니다. 실행 중에 온 설정 인텐트도 무시합니다.

> 테스트 모델 다운로드/변환 및 Android Studio Gradle 빌드 세팅이 필요하다면 [AI 위임 프롬프트 모음](../ai-delegation/starter-prompts.md#6-truth-probe-테스트-모델-준비--adb-빌드-세팅)을 사용하세요.

## 단위 테스트

판정 규칙(`Verdict.kt`), `.npz` 읽기·쓰기(`Npz.kt`), 리포트 형식(`Report.kt`)은 기기 없이 JVM에서 테스트합니다.

```bash
./gradlew testDebugUnitTest
```

* `NpzTest`: numpy가 쓴 픽스처([`make_fixtures.py`](./app/src/test/resources/npz/make_fixtures.py))로 int8~64·uint·bool·float16/32/64·스칼라·압축·`.npy` 2.0 형식을 읽고, Fortran 순서·빅엔디언·문자열·배열 없는 파일은 거부하는지, 쓰기→읽기 왕복과 `samples/`의 예시 파일을 확인합니다.
* `LlmVerdictTest`: Fold4에서 실제로 나온 Gemma 4 답(표현은 다르지만 맞는 답)이 통과하는지, 틀린 답·반복 출력(Pixel에서 실제로 본 번갈아 반복 포함)은 잡는지, CPU도 틀린 문제는 백엔드 탓으로 돌리지 않되 통과시키지도 않는지, 속도를 못 쟀으면 `PASS`가 아닌지 확인합니다.
* `WatchdogTest`: 돌아오지 않는 호출이 단계 이름과 함께 보고되는지, 정리 단계에서 멈추면 결과를 남기는지, 늦게 깨어난 작업 스레드가 다음 단계로 가지 않는지 확인합니다.
* `RetestSupportTest`: 틀린 인텐트 값 거부, 모델·런타임·백엔드·IrModel별 캐시 폴더 분리, 부분 보고서와 `progress.log` 저장을 확인합니다.
* `ClassifierVerdictTest`: 분류 모드의 판정을 고정합니다. 1위가 바뀌면 코사인이 높아도 `TOP1_FLIP`, 동점은 뒤집힘으로 보지 않고, 합이 0.98로 줄어든 fp16 확률은 다시 softmax하지 않고 정규화합니다(Fold4에서 실제로 본 경우).
* `VerdictTest`: 상태마다 어떤 출력에서 그 판정이 나오는지 고정합니다. 예를 들어 CPU도 0이면 `SILENT_ZERO`가 아니고, NPU 출력이 CPU와 반올림 수준까지 같을 때만 `CPU_FALLBACK_SUSPECTED`, GPU는 같아도 폴백으로 보지 않습니다.
* `ReportTest`: NaN이 JSON에서 `null`이 되는지, 따옴표·줄바꿈·제어 문자가 이스케이프되는지, 오류 메시지의 `|`나 줄바꿈이 Markdown 표를 깨지 않는지 확인합니다.

## 실제 입력과 참조 출력 (`.npz`)

합성 입력은 "수치가 깨졌는가"만 봅니다. 실제 문장에서 결과가 맞는지 보려면 실제 입력과, 믿을 수 있는 곳에서 만든 참조 출력을 넣으세요. 형식은 [`litert-precision-guard`](https://github.com/kakasolg/litert-precision-guard)의 `--inputs` / `--reference`와 같습니다.

* **키:** 입력 `.npz`의 키는 시그니처 입력 이름, 참조 `.npz`의 키는 시그니처 출력 이름입니다(텐서 이름도 됩니다). 양쪽에 배열이 하나씩뿐이면 이름이 달라도 됩니다.
* **여러 샘플:** 맨 앞에 샘플 축을 붙이면 됩니다. 입력이 `[1, 256]`이면 `[8, 256]` 또는 `[8, 1, 256]`으로 8개 샘플을 돌리고, 참조도 `[8, 768]`처럼 샘플 수를 맞춥니다. Cosine은 샘플마다 재고 가장 나쁜 값을 표시합니다.
* **dtype:** 정수 입력에는 정수 배열(int32/int64 등은 변환), 실수 입력에는 실수 배열을 넣습니다. 지원: `int8~64`, `uint8~64`, `bool`, `float16/32/64`, C 순서·리틀엔디언.
* **참조 비교:** CPU를 포함한 모든 백엔드를 참조와 비교합니다(`Cos vs Ref`). CPU부터 참조와 다르면 `REFERENCE_MISMATCH`이고, 이때는 변환이나 모델 자체가 틀렸을 가능성이 큽니다.
* **예시:** [`samples/embeddinggemma-seq256/`](./samples/embeddinggemma-seq256/)에 한국어·영어 문장 8개의 입력과 참조가 있습니다. 참조는 같은 `.tflite`를 데스크톱 LiteRT CPU로 돌린 값이라 기기별 오류는 잡지만 변환 오류는 못 잡습니다. 변환까지 확인하려면 원본 PyTorch 출력을 쓰세요. [`make_npz.py`](./samples/embeddinggemma-seq256/make_npz.py)로 다시 만들 수 있습니다.
  ```bash
  adb push samples/embeddinggemma-seq256/inputs.npz /data/local/tmp/tp_inputs.npz
  adb push samples/embeddinggemma-seq256/reference.npz /data/local/tmp/tp_reference.npz
  adb shell am start -n io.github.kakasolg.truthprobe/.MainActivity \
    --es model_path /data/local/tmp/embeddinggemma-300M_seq256_mixed-precision.tflite \
    --es inputs_npz /data/local/tmp/tp_inputs.npz --es reference_npz /data/local/tmp/tp_reference.npz \
    --ez auto_run true
  ```
* **기기 출력 재검증:** 저장된 `outputs_<backend>.npz`는 호스트에서 `litert-precision-guard --outputs outputs_gpu_fp32_enforced.npz --reference reference.npz`로 다시 볼 수 있습니다.

## 실행 전 확인 (Model check)

실행 전에 모델을 열어 아래를 확인하고, 문제가 있으면 실행하지 않습니다.

* **출력 타입:** FLOAT32 출력과, scale·zero-point가 있는 INT8/UINT8(양자화) 출력을 비교합니다. 양자화 출력은 `scale × (q − zero_point)`로 실수로 되돌린 뒤 비교하고, 양자화 정보가 없는 정수 출력은 "skipped"로 표시합니다. 비교할 출력이 하나도 없으면 실행을 막습니다.
* **입력 타입:** `FLOAT32`, `INT32`, `INT64`, `INT8`, `UINT8`, `BOOL`만 채울 수 있습니다.
* **`.npz` 맞춤:** 키가 없거나, 원소 수가 입력 크기의 배수가 아니거나, 샘플 수가 입력마다 다르거나, 참조 크기가 출력×샘플 수와 다르면 실행 전에 알려 줍니다.
* **시그니처:** 첫 시그니처를 쓰고, 입력·출력 버퍼를 이름으로 묶어 텐서 순서가 달라도 섞이지 않습니다. 시그니처가 없는 모델은 순서대로 묶고 경고합니다.
* 모델 크기와 SHA-256 앞 12자리를 리포트에 남깁니다.

## 분류 모델 (Classifier 모드)

분류 모델은 출력 벡터가 거의 같아도 1위 클래스가 바뀔 수 있어서, 코사인 대신 클래스 기준으로 비교합니다. 화면의 *Output type*에서 **Classifier**를 고르거나 `--es kind classifier`를 줍니다.

* 첫 번째 비교 출력을 클래스 점수로 봅니다. CPU 출력이 이미 확률(음수 없음, 합 1)이면 확률로, 아니면 logits로 보고 softmax합니다. 이 판단은 CPU 출력으로 **한 번만** 하고 모든 백엔드에 똑같이 적용합니다.
* 지표: **Top-1 vs CPU**(1위가 같은 샘플 비율, 동점은 같은 것으로), **Top-5 overlap**, **max KL**(CPU‖백엔드, 샘플 중 최대). 1위가 하나라도 바뀌면 `TOP1_FLIP`입니다.
* 참조 `.npz`: 실수 배열이면 참조 점수로 보고 1위 일치율(**Top-1 vs Ref**)을, 샘플마다 정수 하나인 배열이면 정답 라벨로 보고 **Accuracy**를 냅니다.
* 1000/1001개 클래스 출력인데 Embedding 모드로 돌리면 Classifier 모드를 권하는 안내가 나옵니다.

**기기 확인 (2026-11-28):** LiteRT 저장소의 테스트 모델 두 개에 같은 저장소의 테스트 이미지 6장을 넣고, 데스크톱 LiteRT CPU 점수를 참조로 썼습니다. 입력은 [`samples/mobilenet-v2/make_npz.py`](./samples/mobilenet-v2/make_npz.py)로 만듭니다(이미지는 재배포하지 않으므로 `.npz`는 저장소에 없습니다).

| 모델 · 기기 | GPU 기본(FP16) | GPU FP32 | NPU |
| :--- | :--- | :--- | :--- |
| TF `mobilenet_v2_1.0_224` (확률 출력) · Pixel 10 Pro XL | `SLOWER_THAN_CPU` 0.49~0.60x, top-1 100%, KL 0.001 | `SLOWER_THAN_CPU`, KL 0 | `CPU_FALLBACK_SUSPECTED` |
| 같은 모델 · Galaxy Z Fold4 | **`PASS` 3.1x**, top-1 100%, **KL 0.31**, 확률 합 0.982 | `PASS` 1.8x, KL 0 | `CPU_FALLBACK_SUSPECTED` |
| torchvision `mobilenet_v2` (logits 출력) · Pixel 10 Pro XL | `SLOWER_THAN_CPU` 0.54x, top-1 100% | `SLOWER_THAN_CPU` 0.83x | `CPU_FALLBACK_SUSPECTED` |
| 같은 모델 · Galaxy Z Fold4 | **`PASS` 3.1x**, top-1 100%, KL 0.0003 | `PASS` 1.9x | `CPU_FALLBACK_SUSPECTED` |

* **CNN에서는 Adreno GPU가 이깁니다:** EmbeddingGemma와 달리 MobileNet V2는 Fold4 GPU가 CPU보다 약 3배 빨랐고 1위도 모두 같았습니다. Pixel(PowerVR)에서는 GPU가 CPU보다 느렸습니다.
* **1위는 같아도 확률은 흔들립니다:** Fold4 GPU FP16에서 TF 모델의 softmax 출력 합이 0.982~0.999로 줄었고(작은 확률이 0으로 떨어짐), 정규화한 뒤에도 KL이 최대 0.31이었습니다. 1위만 쓰면 문제없지만, 확률값을 임계값으로 쓰는 앱이라면 차이가 납니다. logits를 내는 torchvision 모델에서는 이런 차이가 없었습니다(KL 0.0003).
* 처음 구현은 확률·logits 판단을 백엔드마다 따로 해서, 합이 0.982인 GPU 출력에 softmax를 한 번 더 걸어 KL을 4.8로 부풀렸습니다. 지금은 CPU 출력으로 한 번만 판단하며, 이 경우를 단위 테스트로 고정했습니다.
* 정답 라벨 경로도 확인했습니다. 라벨이 분명한 2장(Grace Hopper → military uniform, Welsh springer spaniel)에서 TF 모델은 모든 백엔드에서 Accuracy 50%였습니다(스패니얼을 Brittany spaniel로 분류).
* 양자화(INT8/UINT8) 출력의 실수 복원은 단위 테스트로만 확인했고, 양자화 분류 모델로 기기에서 돌려 보지는 않았습니다.

## LLM (LLM 모드)

`.litertlm` LLM을 LiteRT-LM `Engine`으로 백엔드마다 그리디 생성(top-k 1, temperature 0, 프롬프트당 최대 64토큰)하고, 답이 맞는지와 속도를 비교합니다. 화면의 *Model type*에서 **LLM (greedy)**를 고르거나 `--es kind llm`을 줍니다.

```bash
adb shell am start -n io.github.kakasolg.truthprobe/.MainActivity \
  --es model_path /data/local/tmp/gemma-4-E2B-it.litertlm --es kind llm --ez auto_run true
```

* **단계:** CPU → GPU(기본 활성화 타입) → GPU(FP32 활성화, `EngineConfig.activationDataType`) → NPU. 백엔드마다 엔진을 새로 만들고, 프롬프트마다 새 대화를 엽니다. 컴파일 캐시는 런타임 버전·모델 SHA-256·백엔드(·IrModel 설정)별 폴더를 씁니다.
* **멈춤 감시:** 모델 호출은 별도 스레드에서 돌고, 단계(엔진 생성, 대화 생성, 첫 토큰, 생성, 닫기)마다 제한 시간이 있습니다. 넘기면 `TIMED_OUT`으로 기록하고 끝난 프롬프트를 남긴 뒤, 남은 백엔드는 `SKIPPED`로 둡니다. 멈춘 네이티브 호출은 중단할 수 없으므로 다음 실행 전에 앱을 강제 종료해야 합니다(`adb shell am force-stop io.github.kakasolg.truthprobe`). 감시는 LLM 모드에만 있습니다.
* **내장 프롬프트 4개와 답 검사:** 하늘이 파란 이유(→ "scatter" 언급), 한국의 수도(→ "서울" 포함), 10보다 큰 소수 3개(→ 수가 정확히 세 개이고, 서로 다르며, 모두 10보다 큰 소수), 배터리가 떨어지는 폰 한 문장(→ battery·charge·power 언급). CPU는 맞혔는데 다른 백엔드가 틀리면 `WRONG_ANSWER`, CPU도 같이 틀리면 `WRONG_LIKE_CPU`입니다. 답 검사는 생각 채널 같은 다른 채널을 뺀 답 본문만 봅니다. `--es text`로 프롬프트를 주면 검사 없이 출력과 속도만 비교합니다.
* **속도:** LiteRT-LM 벤치마크 정보(`ExperimentalFlags.enableBenchmark`)의 첫 토큰까지 시간(TTFT), prefill·decode tok/s를 프롬프트별 중앙값으로 냅니다. `ms/token` 열은 decode 속도 중앙값의 역수입니다. CPU 대비 5% 안쪽의 차이는 느림으로 치지 않고, 속도 값이 없으면 `SPEED_UNKNOWN`입니다. 콜백 수로 속도를 추정하지 않으며, 첫 콜백과 완료까지의 벽시계 시간은 `outputs_<backend>.txt`에 따로 남깁니다. Init에는 LiteRT-LM의 컴파일 캐시가 반영돼 첫 실행이 더 깁니다(Fold4 GPU 11.3 s → 다음 실행 3.5 s).
* **텍스트 비교는 참고용:** CPU와 같은 앞부분 조각 수(*Same chunks*)와 공통 접두 비율(*Text match*)도 보여 주지만 판정에는 쓰지 않습니다. 아래 결과처럼 FP32 활성화에서도 4~7번째 조각에서 표현이 갈라지는 것이 정상이었기 때문입니다. 처음에는 "앞 16조각이 CPU와 같아야 한다"는 기준을 두었다가, 실측에서 맞는 답까지 실패로 잡혀 답 검사로 바꿨습니다.
* 각 백엔드의 프롬프트·답·조각 경계·속도는 `outputs_<backend>.txt`로 저장됩니다.
* 실행 중에는 화면을 켜 둡니다. 화면이 잠긴 Pixel에서는 실행이 10분 넘게 진행되지 않았습니다.

**기기 확인 (2026-11-28, LiteRT-LM `0.18.0`, `gemma-4-E2B-it.litertlm` 2.6 GB, 프롬프트 4개):** 아래 표는 이전 판정 규칙으로 잰 것입니다(지금 빌드는 `0.20.0`이고, 이 표는 다시 재지 않았습니다. 지금 규칙이면 1.00x·0.95x 행은 속도 때문에 느림으로 표시하지 않습니다).

| 백엔드 | Pixel 10 Pro XL | Galaxy Z Fold4 |
| :--- | :--- | :--- |
| CPU | `BASE` · TTFT 367 ms · prefill 68 · decode **23.7** tok/s | `BASE` · TTFT 489 ms · prefill 50 · decode **25.7** tok/s |
| GPU (기본 활성화) | **`WRONG_ANSWER`** · 답 3/4 · prefill 143 · decode 15.9 (0.67x) | `SLOWER_THAN_CPU` · 답 4/4 · TTFT 149 ms · prefill **204** · decode 25.6 (1.00x) |
| GPU (FP32 활성화) | `SLOWER_THAN_CPU` · 답 4/4 · prefill 123 · decode 13.9 (0.59x) | `SLOWER_THAN_CPU` · 답 4/4 · prefill 174 · decode 24.6 (0.95x) |
| NPU (Explicit) | `SLOWER_THAN_CPU` · 답 4/4 · CPU와 같은 텍스트 · decode 17.4 (0.73x) | `SLOWER_THAN_CPU` · 답 4/4 · CPU와 같은 텍스트 · decode 12.9 (0.50x) |

* **Pixel GPU의 조용한 오답:** 기본 활성화 GPU가 "10보다 큰 소수 3개"에 `11, 1 lottery, 13`이라고 답했고, 다시 돌려도 `11, 1 lottery, 1 lottery`로 틀렸습니다. 예외는 없었고 나머지 세 답은 정상이었습니다. 같은 GPU에서 FP32 활성화로 바꾸면 `11, 13, 17`로 맞았습니다. EmbeddingGemma `.tflite`의 FP16 0벡터와 같은 패턴(기본 정밀도에서만 조용히 틀림)이 LLM에서도 나타난 것입니다. 원인 연산은 확인하지 않았습니다. `0.19.1`과 `0.20.0`으로 같은 파일을 다시 돌렸을 때는 Pixel GPU 기본 활성화도 4/4였습니다. GPU 전용 파일의 결과는 [아래 재시험](#powervr에서--gpu-번들-재시험)에 있습니다.
* **GPU가 이기는 곳은 prefill:** 두 기기 모두 GPU가 첫 토큰까지 더 빠르고 prefill이 2~4배 빨랐지만, decode(토큰 생성)는 Pixel에서 CPU보다 느렸고 Fold4에서는 같았습니다. 긴 입력을 요약하는 앱이면 GPU, 짧은 입력에 긴 답이면 CPU가 나을 수 있습니다.
* **NPU:** 두 기기 모두 예외 없이 끝났고 CPU와 같은 텍스트를 더 느리게 냈습니다. Tensor G5용으로 컴파일된 Gemma 4 파일을 쓰지 않았으므로 NPU에서 돈 것은 아닐 가능성이 크지만, 이번 로그로는 확인하지 못했습니다.
* 프롬프트 4개, 프롬프트당 최대 64토큰의 짧은 측정입니다. 발열 관리는 하지 않았습니다.

### PowerVR에서 `-gpu` 번들 재시험

GPU 전용 파일 `gemma-4-E2B-it-gpu.litertlm`(2,340,870,772 bytes, SHA-256 `d3cfec6ae2e0…`)은 PowerVR GPU 두 세대에서 **예외 없이 깨진 글자**를 냈습니다. LiteRT-LM `0.20.0`, 2026-11-28, `litert-community/gemma-4-E2B-it-litert-lm` 리비전 `2e12bfd`. 같은 내용을 [google-ai-edge/LiteRT-LM#3879에 댓글](https://github.com/google-ai-edge/LiteRT-LM/issues/3879#issuecomment-7245843398)로 보고했습니다.

| | Pixel 10 Pro XL | Pixel 11 Pro XL | Galaxy Z Fold4 (대조) |
| :--- | :--- | :--- | :--- |
| 칩 · GPU | Tensor G5 · PowerVR D-Series DXT-48-1536 | Tensor G6 · PowerVR C-Series CXTP-48-1536 | Snapdragon 8+ Gen 1 · Adreno 730 |
| GPU 드라이버 | `25.3@6908880` (GLES 문자열) | `26.1@6967606` (Vulkan `driverInfo`) | 기록 안 함 |
| OS | Android 17 `CP3A.261005.005` | Android 17 `CP4A.261105.040.D1` | Android 16 |
| `-gpu` 파일 · 기본(FP16) | **`DEGENERATE_OUTPUT` 0/4** | **`DEGENERATE_OUTPUT` 0/4** | 답 4/4 |
| `-gpu` 파일 · FP32 | **`DEGENERATE_OUTPUT` 0/4** | **`DEGENERATE_OUTPUT` 0/4** | 답 4/4 |
| 일반 파일 · GPU 기본·FP32 (대조) | 답 4/4 · 4/4 | 답 4/4 · 4/4 | GPU 기본 4/4 (IrModel 켬·벤치마크 끔), FP32는 안 돌림 |

* **`-gpu` 파일은 CPU 기준선이 없습니다.** `Backend.CPU()`는 `tf_lite_prefill_decode not found in the model`로 초기화에 실패합니다. 그래서 정상인 Fold4도 상태는 `NO_BASELINE`이고, 답 검사로 판단합니다. 네이티브 로그상 실행기는 `LlmGpuArtisanExecutor`(`GPU_ARTISAN`)입니다.
* **FP16 출력은 두 Pixel에서 글자까지 같았습니다**(G5 10회, G6 5회가 모두 하나의 출력). G5에서 `0.19.1`로 받은 출력과도 같습니다. 예: 소수 질문에 ` черный Nagataहेर HungaryЦенаURU …`.
* **FP32도 우회책이 아닙니다.** 기기마다 매번 같은 깨진 출력이 나왔지만(G5 8회, G6 2회), 두 기기의 출력은 서로 달랐습니다.
* **`gpuUseIrModel` 켬**(G5, 두 정밀도): 출력이 끈 것과 같았습니다. 이 실행기가 값을 읽는지는 로그에서 확인하지 못했습니다.

**FP32 멈춤은 실행 순서에 따라 생겼습니다** (`-gpu` 파일, 한 앱 프로세스):

| 순서 | Pixel 10 Pro XL | Pixel 11 Pro XL |
| :--- | :--- | :--- |
| 기본 엔진을 닫고 **바로**(약 0.3~0.4초 뒤) FP32 엔진 | **3/3 `TIMED_OUT`** | **3/3 `TIMED_OUT`** |
| 같은 순서, 약 4.5~7초 뒤 (별도 실행) | 2/2 완료 (깨진 출력) | 1/1 완료 (깨진 출력) |
| 새 프로세스에서 FP32 엔진 먼저 | 5/5 완료 (깨진 출력) | 1/1 완료 (깨진 출력) |

* 멈춘 실행은 `initialize()`까지 끝난 뒤 워밍업의 첫 토큰이 30초 안에 오지 않았습니다. G5의 3회 중 1회는 벤치마크를 끈 상태였습니다. Fold4는 같은 순서를 한 번 돌려 멈추지 않았습니다.
* **원인은 분리하지 못했습니다.** 간격이 긴 실행은 앱을 한 번 더 실행한 것이라, 간격 말고도 그 사이에 (실패하는) CPU 엔진 생성이 한 번 더 있습니다. 처음에는 "FP32에서 멈춘다"고 봤지만, FP32만 돌리면 멈추지 않았습니다.
* **조건:** 실행마다 컴파일 캐시를 비웠고, 첫 토큰 제한 30초·그 밖의 단계 60초, 워밍업 0~1회였습니다. 시험 뒤 두 Pixel 모두 발열 상태가 1이어서 이번 속도 수치는 싣지 않습니다.
* **지금의 우회책:** PowerVR 기기에서는 일반 파일 `gemma-4-E2B-it.litertlm`을 씁니다.

한 실행 안의 순서는 이렇게 다시 돌립니다 (각 조합 전에 `am force-stop`):

```bash
adb shell am start -n io.github.kakasolg.truthprobe/.MainActivity \
  --es model_path /data/local/tmp/gemma-4-E2B-it-gpu.litertlm --es kind llm \
  --es stages gpu_default,gpu_fp32 --ez fresh_cache true \
  --ei first_token_timeout_s 30 --ei generation_timeout_s 60 --ez auto_run true
```

"별도 실행"은 같은 명령을 `stages gpu_default`로 돌려 `SAVED:`가 찍힌 뒤, 앱을 끄지 않고 `stages`만 `gpu_fp32`로 바꿔 다시 보낸 것입니다.

## NPU 전용 모델 파일 검증 (CPU 기준선 모델)

Tensor G5용 `.litertlm`처럼 NPU용으로 미리 컴파일된 파일은 CPU에서 돌지 않아서, 같은 파일로는 CPU 기준선을 만들 수 없습니다(`NO_BASELINE`). 이때 같은 모델의 CPU용 파일을 기준선으로 지정하세요.

```bash
adb shell am start -n io.github.kakasolg.truthprobe/.MainActivity \
  --es model_path /data/local/tmp/embeddinggemma-2-text-vision-440m_Google_Tensor_G5.litertlm \
  --es baseline_model /data/local/tmp/embeddinggemma-2-text-vision-440m.litertlm \
  --ez auto_run true
```

* CPU 단계 이름에 `· baseline file`이 붙고, 리포트에 기준선 파일 이름과 SHA-256이 남습니다.
* 기준선은 모델과 형식이 같아야 합니다(`.tflite`끼리, `.litertlm`끼리). `.tflite`는 입력 이름·타입·모양과 FLOAT32 출력 이름·모양까지 같아야 하며, 다르면 이유를 보여 주고 실행하지 않습니다.
* 두 파일이 다르게 변환·양자화됐을 수 있으므로, 기준선과의 Cosine은 "같은 파일 CPU 대비"보다 조금 낮을 수 있습니다.

## 판정 규칙

| Status | 뜻 |
| :--- | :--- |
| `BASE` | CPU 기준선이 정상(NaN 없음, L2 ≥ `1e-4`). 이 경우에만 뒤 단계를 기준선과 비교합니다 |
| `NAN_INF` / `SILENT_ZERO` | 출력에 NaN·Inf가 있거나, CPU 출력은 0이 아닌데 L2가 `1e-4` 미만 |
| `NO_BASELINE` | CPU 기준선이 실패했거나 비정상이라 비교할 수 없음 |
| `COSINE_DRIFT` | CPU 대비 Cosine `< 0.99`, 또는 출력 크기가 CPU와 다름 |
| `REFERENCE_MISMATCH` | 참조 `.npz` 대비 Cosine `< 0.99`, 분류 모드에서는 참조 점수와 1위가 다름 (CPU 포함) |
| `WRONG_ANSWER` | LLM 모드: 내장 프롬프트의 답 검사가 CPU는 통과했는데 이 백엔드는 실패 |
| `DEGENERATE_OUTPUT` | LLM 모드: 빈 출력, 같은 조각 8번 이상 반복, 연속 24조각이 6종류 이하(번갈아 반복), 깨진 문자(U+FFFD) |
| `WRONG_LIKE_CPU` | LLM 모드: 답 검사가 CPU와 이 백엔드에서 같이 실패 (백엔드 탓은 아니지만 통과도 아님) |
| `SPEED_UNKNOWN` | LLM 모드: 답은 괜찮지만 decode 속도 값이 없어 비교하지 못함 |
| `TOP1_FLIP` | 분류 모드: 어느 샘플에서든 1위 클래스가 CPU와 다름 (동점은 제외) |
| `CPU_FALLBACK_SUSPECTED` | NPU 요청이 끝났지만 출력이 CPU와 원소별 `1e-6` 이내로 같음. LiteRT API는 실제 실행 하드웨어를 알려 주지 않으므로 Logcat으로 확인하세요 |
| `SLOWER_THAN_CPU` / `PASS` | 정밀도는 정상이고 CPU보다 느림 / 빠름 |
| `INIT_FAILED` | 백엔드를 만드는 중 예외 (Note에 예외 클래스와 메시지) |
| `RUN_FAILED` | 백엔드는 만들어졌지만 모델 실행 중 예외 |
| `TIMED_OUT` | LLM 모드: 어느 단계가 제한 시간 안에 끝나지 않음 |
| `SKIPPED` | 앞 백엔드가 멈춰서 이 프로세스에서는 돌리지 않음 |

* 합성 입력: 정수 입력은 `[1, 500)` 토큰 ID로 채우고, 이름에 `mask`가 들어간 입력은 모두 `1`로 채웁니다. 변환기가 이름을 `serving_default_args_N`으로 바꾼 모델에서는 mask를 알아보지 못하니 실제 입력 `.npz`를 쓰세요.
* `PSS Δ`는 한 프로세스에서 단계를 차례로 돌며 잰 값입니다. 앞 단계가 메모리를 늦게 반납하면 음수가 나올 수 있어(Note에 표시) 단계 사이 메모리 비교용으로는 참고만 하세요.
* JSON 리포트에서 NaN·Inf 값은 `null`로 씁니다.

## `.litertlm` 경로 (LiteRT-LM `EmbeddingEngine`)

`.litertlm` 모델은 LiteRT-LM이 토크나이저까지 들고 있어서, `.npz` 대신 문장(`--es text` 또는 화면의 *Probe text*)을 넣으면 `CPU` → `GPU` → `NPU (Explicit)` 순서로 임베딩합니다.

* `maxInputLength`를 고정하지 않고 모델 시그니처에서 고르게 둡니다. 예전처럼 256으로 고정하면 가장 긴 시그니처가 128인 모델에서 `Requested target capacity (256) exceeds maximum available signature length (128)`로 초기화가 실패합니다.
* **기기 확인 (2026-11-28):** 실제 임베딩 모델은 없어서 LiteRT-LM 저장소의 테스트 모델 `runtime/testdata/test_embedding.litertlm`(2.1 MB)로 경로만 확인했습니다. 이 모델은 어휘가 아주 작아 업스트림 테스트도 `'s` 같은 짧은 입력을 씁니다. 기본 영어 문장을 넣으면 세 백엔드 모두 `RUN_FAILED`(`embedding_lookup_text.cc:76 Failed to invoke the compiled model`)가 납니다.

| 입력 문장 `'s` | Pixel 10 Pro XL | Galaxy Z Fold4 |
| :--- | :---: | :---: |
| CPU (EmbeddingEngine) | `BASE` | `BASE` |
| GPU (EmbeddingEngine) | `SLOWER_THAN_CPU` (Cos 1.0000) | `SLOWER_THAN_CPU` (Cos 1.0000) |
| NPU (Explicit) | `CPU_FALLBACK_SUSPECTED` | `CPU_FALLBACK_SUSPECTED` |

  두 기기 모두 NPU 단계에서 `kLiteRtStatusErrorNotFound` 경고가 남았습니다. 테스트 모델이라 지연시간(1 ms 미만)과 품질은 의미가 없고, 경로가 끝까지 도는지만 본 결과입니다. 

### 실제 모델: EmbeddingGemma 2 (440M, 텍스트·비전)

[`litert-community/embeddinggemma-2-text-vision-440m-litert-lm`](https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm)의 고정 리비전 `e301f74`에서 받은 두 파일로 돌렸습니다(SHA-256은 [`pixel-litert-embedding-example`의 재현 문서](https://github.com/kakasolg/pixel-litert-embedding-example/blob/main/docs/reproduce.md) 값과 일치). 입력은 기본 영어 문장 한 개, 2026-11-28.

| 파일 · 기기 | CPU | GPU | NPU (Explicit) |
| :--- | :--- | :--- | :--- |
| CPU용 파일 · Pixel 10 Pro XL | `BASE` 62.6 ms | `SLOWER_THAN_CPU` 112.2 ms, Cos 0.9979 | `INIT_FAILED` (비전 인코더에 delegate 적용 실패) |
| CPU용 파일 · Galaxy Z Fold4 | `BASE` 58.6 ms | `PASS` 57.9 ms, Cos 0.9975 | `RUN_FAILED` |
| Tensor G5용 파일 · Pixel 10 Pro XL | `RUN_FAILED` (`DISPATCH_OP`를 CPU가 못 돌림) | `INIT_FAILED` | `NO_BASELINE` **20.8 ms**, L2 1.0000 |
| Tensor G5용 파일 + 기준선 CPU용 파일 · Pixel 10 Pro XL | `BASE` 57.7 ms (CPU용 파일) | `INIT_FAILED` | **`PASS` 19.6 ms, Cos 0.9996, 2.95x** |

* **GPU는 정상:** EmbeddingGemma 300M `.tflite`와 달리, 이 `.litertlm` 모델은 PowerVR·Adreno 모두 GPU 출력이 CPU와 맞았습니다(Cos 0.9975~0.9979). Pixel에서는 CPU보다 느렸고, Fold4에서는 거의 같았습니다.
* **NPU는 전용 파일에서만 돕니다:** CPU용 파일로 NPU를 요청하면 조용히 폴백하지 않고 예외가 납니다. Tensor G5용 파일은 반대로 NPU에서만 돌아서, 같은 파일로는 CPU 기준선이 없어 `NO_BASELINE`이 됩니다. (위 표와 이 설명은 LiteRT-LM `0.18.0` 기준입니다. `0.20.0`으로 Pixel 10 Pro XL에서 CPU용 파일을 한 번 다시 돌리자 NPU 단계가 예외 대신 CPU와 같은 출력을 내 `CPU_FALLBACK_SUSPECTED`가 됐습니다.)
* **기준선 모델로 해결:** `--es baseline_model`(화면의 *CPU baseline model*)에 CPU용 파일을 주면 CPU 단계만 그 파일로 돌리고, GPU·NPU는 G5 파일로 돌려 자동 비교합니다. 그러면 G5 파일의 NPU 벡터가 CPU용 파일의 CPU 벡터와 **Cos 0.9996**(최대 원소 차이 0.0037, 저장된 `outputs_*.npz`로 따로 계산해도 같음)으로 `PASS`가 됩니다. 비트 단위로 같지 않으니 CPU 폴백이 아니라 다른 연산 경로(NPU로 추정)에서 나온 값이고, CPU보다 약 3배 빨랐습니다(20.8 ms vs 62.6 ms). 실제 실행 하드웨어는 API로 확인되지 않습니다.
* **로그:** G5 파일의 NPU 단계에서 `libedgetpu_client: Compile failed, error code 16, message: Current application should not be allowed to access EdgeTPU.`가 남았지만 텍스트 임베딩은 끝까지 나왔습니다. 모델의 어느 부분 컴파일이 실패한 것인지는 확인하지 못했습니다.
* 지연시간은 문장 한 개, 5회 중앙값입니다. 실제 문장 여러 개로 잰 값이 아닙니다.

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
* **NPU Explicit는 CPU 폴백으로 보임:** 양 기기 모두 예외 없이 끝났지만 출력이 CPU와 같아(`Cos 1.0000`, 원소별 차이 `1e-6` 이내) `CPU_FALLBACK_SUSPECTED`로 판정됐고, 더 느렸습니다(`173.3 ms` / `226.5 ms`, `0.45x~0.49x`). 두 기기 모두 Logcat에 `[npu_registry.cc:34] NPU accelerator could not be loaded and registered: kLiteRtStatusErrorNotFound.` 경고가 남아 폴백이 로그로도 확인됩니다(Fold4는 표의 실행에서, Pixel은 2026-11-28 재실행에서 확인). 이 앱에는 Google Tensor용 NPU 런타임(`litert-npu-runtime-google-tensor`)만 들어 있어서, Fold4(Snapdragon)에서는 처음부터 NPU를 쓸 수 없는 구성입니다.
* **실제 입력으로 다시 재면:** [`samples/embeddinggemma-seq256/`](./samples/embeddinggemma-seq256/)의 문장 8개와 참조로 두 기기에서 돌려도 판정은 같습니다. 다만 GPU FP32의 CPU 대비 Cosine이 합성 입력의 `0.9965`가 아니라 `0.9988`로 나옵니다(참조 대비 `0.9990`, 두 기기 같음). 원본 저장소가 실제 입력으로 잰 `0.9988~0.9993`과 맞습니다. 기기 CPU 출력도 데스크톱 CPU 참조와 `0.9986`으로 일치했습니다(2026-11-28).
* Pixel NPU 행의 `PSS Δ -589.1`은 앞 GPU 단계가 메모리를 늦게 반납한 영향으로 보입니다(같은 프로세스에서 순차 측정).
* OpenCL GPU 타이밍은 `readFloat()` 동기화까지 포함해 계측합니다.
