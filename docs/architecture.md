# 시스템 아키텍처

[← README](../README.md) · [F5 Softmax 필터](f5-softmax-filter.md) · [벤치마크](benchmarks.md)

곁말은 **네트워크 없이 엣지 기기 한 대에서** `무선 카메라 입력 → 한국어 OCR(검출·인식) → 한→영 번역(NMT) → 화면 자막 + 영어 음성`을 처리하는 온디바이스 파이프라인입니다. 최종 타깃은 **Jetson Orin Nano Super (8GB, CUDA)**, 입력은 **ESP32-CAM (OV2640) Wi-Fi MJPEG**, 출력은 데스크톱 GUI와 eSpeak NG 음성입니다.

---

## 1. 전체 데이터 흐름

```mermaid
flowchart LR
    CAM["ESP32-CAM (OV2640)<br/>SVGA 800×600 JPEG<br/>CAMERA_GRAB_LATEST"]
    subgraph ORIN["Jetson Orin Nano Super (JetPack 6.2.1, 15W)"]
        direction LR
        STREAM["app/stream.py<br/>MJPEG 파서 (Content-Length)"]
        GUI["app/live_gui.py<br/>최신 프레임 1장 / 번역 주기"]
        PRE["prepare_input_image<br/>긴 변 1280px"]
        DET["PP-OCRv6 tiny det<br/>ONNX Runtime GPU · FP32"]
        REC["korean PP-OCRv5 mobile rec<br/>동일 폭(rec_w) 배치 16 · FP32"]
        F5["F5 디코더 (ctc.py)<br/>영문 배제 + Softmax ≥ 0.65"]
        MT["OPUS-MT tc-big ko→en (211M)<br/>PyTorch CUDA · FP16 · beam 2"]
        UI["CustomTkinter UI<br/>원문 / 영어 번역"]
        TTS["eSpeak NG (en-us)<br/>chime → 낭독"]
    end
    SPK["USB · HDMI · Bluetooth A2DP 스피커"]

    CAM -->|"Wi-Fi :81/stream<br/>multipart/x-mixed-replace"| STREAM
    STREAM --> GUI --> PRE --> DET --> REC --> F5
    F5 -->|"한글 텍스트"| MT
    F5 -.->|"한글 없음 → 번역 스킵 (0.0 ms)"| UI
    MT -->|"영어 문장"| UI
    MT --> TTS --> SPK
```

| 계층 | 위치 | 역할 |
| :--- | :--- | :--- |
| **무선 입력** | [`firmware/GyeotmalCamera/`](../firmware/README.md) | AI Thinker ESP32-CAM. `SETUP`(공유기 `STA`) / `DIRECT`(자체 핫스팟 `SoftAP: Gyeotmal-CAM`, `192.168.4.1`) 이중 모드, NVS(`Preferences`) 영속화, 포트 `81` `GET /stream` |
| **데스크톱 앱** | [`app/`](../app) | `stream.py`(MJPEG 수신·재연결), `live_gui.py`(스케줄링·음성), `reader_ui.py`(CustomTkinter UI), `inference.py`(파이프라인 어댑터), `paths.py`(저장소/릴리스 경로 해석), `signs.py`(같은 표지판 판정) |
| **추론 엔진** | [`pipeline/jetson_nano/`](../pipeline/jetson_nano) | `client.py`(전처리·`process_frame`), `ocr.py`(ONNX 검출·배치 인식), `ctc.py`(CTC + `F5`), `translator.py`(PyTorch FP16 / CT2 INT8), `hud.py`(OpenCV AR HUD), `doctor.py`(보드 점검), `benchmark_orin.py`(실측) |
| **번역 백엔드** | [`pipeline/server/translation.py`](../pipeline/server/translation.py) | Hugging Face `transformers` 로더, OPUS-MT `source.spm` 인코더 매핑 보정, CUDA 동기화 계측 |
| **배포** | [`scripts/`](../scripts) | `install.sh`(JetPack 6 설치·데스크톱 등록), `build_release.py`(평면 `orin-reader/` 아카이브), `download_models.py`(가중치 준비) |

---

## 2. 하드웨어 3단 피벗과 최종 타깃

| 단계 | 기간 | 구조 / 런타임 | 전환 이유 · 결과 |
| :--- | :---: | :--- | :--- |
| 1차 | `11.05` | `Magic Leap One` (Unity 2020.3) + PC `FastAPI` | 기기 EOL·구형 Lumin SDK/인증서 미확보로 실기기 검증 불가 → 즉시 전환 |
| 2차 | `11.05` | `Jetson Nano` (ONNX CPU OCR) ↔ 노트북 번역 서버 | 이미지 대신 텍스트 JSON만 전송(`POST /v1/translate-text`), 회귀 테스트 **`25 passed`**. 외부 노트북 의존 잔존 |
| 3차 | `11.07~09` | **`Jetson Nano P3450 (4GB)` 완전 단독** | Docker 내 **`ONNX Runtime CPU` + `CTranslate2 INT8 (~207 MiB)`**, 초기 `34초 → 정상 5장 평균 3.82초` |
| **최종** | `11.18~19` | **`Jetson Orin Nano Super (8GB)` CUDA** | 이중 GPU 런타임 + 동일 폭 배치 OCR + `F5`, `board6` **`6,097.12 → 593.82 ms (10.27배)`** |
| 확장 | `11.19` | `iPad 6세대 (A10 Fusion, 2GB RAM)` Flutter + Objective-C++ | P3450 자산(`ONNX 14.5 MB + CT2 INT8 204.8 MB ≈ 220 MB`) 재사용, `Apple Accelerate(BLAS) + RUY INT8` 정적 빌드 — 프로토타입(실기기 지연 실측 대기) |

- **P3450이 CPU INT8이었던 이유:** `JetPack 4.6 / Python 3.6 / CUDA 10.2 / Cortex-A57 (ARMv8.0)` 조합에서 PyTorch GPU 구동이 불가하고 하드웨어 FP16을 지원하지 않습니다(`float16 compute type not supported`). 4GB 통합 메모리 예산은 OS `~750 MB` + `OnnxOCR` `~180 MB` + `CT2 INT8` `~300 MB` + 버퍼 `~300 MB` ≈ **`1.5~2.0 GB`**였습니다.
- **Orin Nano 현장 트러블슈팅:** QSPI UEFI 펌웨어가 이미 `36.4.4 (JetPack 6.2.1)`여서 하위 `R35` SD 부팅이 거부되었고, `R35` 컨테이너는 호스트(`R36.4.4 / CUDA 12.6`)와 `GLIBCXX_3.4.29` 불일치로 CUDA가 단절되었습니다. → JetPack 6.2.1 + 호스트 가상환경(`pipeline/.venv_orin`, `torch==2.8.0`, `onnxruntime-gpu==1.23.0`) 직접 구동으로 해결했습니다([`run_orin.sh setup`](../pipeline/jetson_nano/run_orin.sh)).
- **전력 모드:** 휴대형 엣지 설득력과 발열 억제를 위해 `25W` 대신 **`15W` + `sudo jetson_clocks`**를 실험 기준으로 고정했습니다.

---

## 3. 이중 GPU 런타임

| 단계 | 런타임 | 이유 |
| :--- | :--- | :--- |
| **OCR** | `ONNX Runtime GPU` (`CUDAExecutionProvider`) | P3450·iPad와 공용하는 경량 ONNX 가중치와 `F5` 커스텀 디코더의 플랫폼 간 일관성 유지 |
| **번역** | `PyTorch 2.8.0 CUDA` (`torch.float16`) | Autoregressive Seq2Seq에서 Ampere Tensor Core·KV-cache·`beam_size=2` 제어를 직접 활용 |

`app/inference.py`는 두 런타임 모두 CUDA로 올라왔는지 확인하고, OCR 세션이 `CUDAExecutionProvider`가 아니면 즉시 오류를 냅니다(조용한 CPU 폴백 방지). CPU 미리보기(`--device cpu`)에서는 OCR·번역 모두 FP32로 동작합니다.

## 4. 혼합 정밀도: OCR FP32 + 번역 FP16

| 구성 요소 | 정밀도 | 근거 (Orin Nano 실측) |
| :--- | :---: | :--- |
| OPUS-MT 번역기 (211.2M) | **FP16** | Peak CUDA VRAM **`842.65 → 425.26 MiB (-49.53%)`**, 동일 OCR 입력 번역 **`37/37건` 100% 일치**, `board6` 번역 평균 `332.97 → 294.54 ms` |
| ONNX OCR (`~11 MB`) | **FP32** | 소형 배치(`1~3개`)에서는 `SimplifiedLayerNormFusion` 비활성화와 `FP32 ↔ FP16` `Cast` 오버헤드 때문에 FP16이 **`25~37 ms` 더 느림** |

따라서 배포 기본값은 `ocr_filter="f5", precision="fp32", batch_size=16`(OCR) + `precision="fp16", beam_size=2`(번역)입니다([`app/inference.py`](../app/inference.py)).

## 5. 동일 폭(`rec_w`) 배치 인식과 전처리

- **긴 변 `1280px` 사전 축소** (`prepare_input_image`): 4K 원본에서 박스마다 `cv2.warpPerspective(INTER_CUBIC)`를 돌리는 CPU 폭주와 HUD의 `~108 MB` 픽셀 복사를 제거합니다. 검출기 입력은 내부적으로 `det_max_side=960`, 32의 배수로 맞춥니다.
- **동일 목표 폭 그룹 배치 (`batch_size=16`)**: 폭이 다른 크롭(`320` vs `810`)을 한 배치로 제로 패딩하면 Softmax 확률이 미세하게 흔들립니다. `rec_w`가 같은 크롭끼리만 묶어 **단일 추론과 100.00% 동일한 출력(`diffs: []`)**을 보장합니다.
- **세로쓰기 자동 회전**: 크롭의 `H/W ≥ 1.5`이면 `90°` 회전 후 인식합니다.

## 6. 무선 I/O와 데스크톱 앱 동작

### ESP32-CAM 스트리밍 계약
- PSRAM이 있으면 `SVGA 800×600` (`fb_count=2`, **`CAMERA_GRAB_LATEST`**, JPEG 품질 12), 없으면 `QVGA 320×240`.
- `GET :81/stream` → `multipart/x-mixed-replace; boundary=gyeotmal-frame`, 파트마다 **`Content-Length`**, `Cache-Control: no-store`. 한 번에 한 클라이언트.
- 앱의 `camera_url()`은 `192.168.4.1`처럼 IP만 입력해도 `http://192.168.4.1:81/stream`으로 정규화하고, 자격 증명·공백·`http(s)` 외 스킴은 거부합니다.

### 앱 스케줄링 (`app/live_gui.py`)
- **최신 프레임 정책:** 영상은 연속 표시하되 **번역 주기**(`1.5 / 3 / 5 / 10초`, 기본 `5초`)마다 최신 프레임 한 장만 분석하고, 분석 중 도착한 프레임은 쌓지 않습니다.
- **Cold-Start 은닉:** Orin 실측에서 첫 프레임 CUDA 컨텍스트·JIT 초기화가 `1~4초`(`demo.jpg` 첫 실행 `3,217.05 ms` → 예열 후 `287.28 ms`) 걸렸습니다. 앱은 기동 직후 백그라운드에서 모델을 로드하고 동봉 샘플을 **카메라 해상도(800×600)로 1회 번역**해 cuDNN 커널을 미리 튜닝합니다. 사용자가 그 사이 프레임을 보내면 그때만 "모델을 준비하고 있어요"를 표시합니다.
- **같은 표지판 중복 낭독 방지 (`app/signs.py`):** 영어 번역이 같거나, 영숫자만 남긴 원문의 `SequenceMatcher` 유사도가 `0.9` 이상이면 같은 표지판으로 봅니다. 단, **숫자열이 다르면 무조건 다른 표지판**입니다(`1번 출구` ≠ `2번 출구`).
- **읽기 모드:** `바로 전환`(새 표지판이 나오면 낭독을 끊고 넘어감, 기본) / `끝까지 듣기`(낭독이 끝난 뒤 그 시점의 화면을 번역). 새 표지판마다 0.5초 chime 후 eSpeak NG(`en-us`, 155 wpm)로 읽습니다.
- **출력 장치:** `pactl list sinks`로 USB/HDMI/블루투스 출력을 나열하고 `PULSE_SINK`로 chime과 음성을 같은 장치에 보냅니다. JetPack 6에서 기본 차단된 블루투스 오디오(`A2DP`)를 해제해 무선 스피커·노트북 수신도 검증했습니다.
- **재연결:** Wi-Fi가 끊기면 미리보기·결과·낭독을 비우고 같은 주소로 `1.5초` 간격 재연결합니다. 카메라 주소·읽기 모드·출력 장치는 `~/.config/orin-reader/`에 저장됩니다.

---

## 7. 저장소 레이아웃과 릴리스 레이아웃

| 항목 | 소스 저장소 | 릴리스 `orin-reader.tar.gz` |
| :--- | :--- | :--- |
| 앱 진입점 | `app/live_gui.py` (`python app/live_gui.py` 또는 `python -m app.live_gui`) | `orin-reader/live_gui.py` |
| 자산 | `assets/` | `orin-reader/assets/` |
| 파이프라인 | `pipeline/` (`--pipeline` 기본값) | `orin-reader/pipeline/` (모델 포함) |
| 모델 | `pipeline/models/` (git 제외, `scripts/download_models.py`) | `orin-reader/pipeline/models/` |
| 설치 | `bash scripts/install.sh` | `bash install.sh` |

`app/paths.py`는 앱 폴더 자신에 `assets/`가 있으면 평면 릴리스로, 없으면 상위 폴더를 저장소 루트로 판단합니다. `scripts/build_release.py`는 이 저장소의 코드·자산·펌웨어와 외부 모델 폴더(`--models-dir`, 또는 기존 `Edge_OCR_Translation` 경로)를 묶어 같은 평면 레이아웃을 생성합니다.
