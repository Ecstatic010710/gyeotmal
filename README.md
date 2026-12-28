<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo/gyeotmal_logo_dark_transparent.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo/gyeotmal_logo_transparent.png">
  <img alt="곁말 Gyeotmal" src="assets/logo/gyeotmal_logo_transparent.png" width="340">
</picture>

### 카메라에 비친 한국어를 네트워크 없이 읽고, 영어로 보여주고, 들려주는 온디바이스 OCR·번역 리더

**한국어** | [English](README.en.md)

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![Jetson Orin Nano Super](https://img.shields.io/badge/Jetson-Orin%20Nano%20Super-76B900?logo=nvidia&logoColor=white)
![CUDA FP16](https://img.shields.io/badge/CUDA-FP16-76B900?logo=nvidia&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-GPU-005CED?logo=onnx&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)
![ESP32-CAM](https://img.shields.io/badge/ESP32--CAM-MJPEG-E7352C?logo=espressif&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

<img src="docs/images/ui-final.png" alt="곁말 데스크톱 앱 — ESP32-CAM 영상의 '학교 교문 앞 주차금지'를 0.56초에 영어로 번역" width="860">

</div>

**곁말**은 ESP32-CAM이 Wi-Fi로 보내는 영상을 **Jetson Orin Nano Super**에서 받아, 화면 속 한국어를 **OCR → 한→영 번역 → 화면 자막 + 영어 음성**으로 바꾸는 완전 오프라인 엣지 AI 제품입니다. 2~8GB 메모리의 엣지 기기에서 준실시간으로 동작하도록 모델 선정부터 디코딩 알고리즘, GPU 정밀도, 무선 입·출력까지 직접 설계·검증했습니다.

## 핵심 지표

| 영역 | 결과 | 비교 기준 |
| :--- | :--- | :--- |
| **E2E 지연시간** | **`10.27배`** 단축 — `board6` 평균 **`6,097.12 → 593.82 ms`**, 중앙값 **`498.42 ms`** | Jetson Nano P3450 `CPU INT8` → Orin Nano `CUDA FP16 + F5` |
| **최악 사례** | `sample1` **`17.48s → 0.74s` (`23.61배`)** — 디코더 반복 루프 해소 | 동일 이미지, 예열 후 |
| **GPU 메모리** | Peak VRAM **`842.65 → 425.26 MiB` (`-49.53%`)**, 번역 **`37/37` (100%)** 무손실 일치 | OPUS-MT `FP32 → FP16` |
| **F5 Softmax 필터** | 한·영 혼용 **`chrF++ 23.92 → 54.11 (+126%)`**, 순수 영문 번역 스킵 **`100% (5/5, 0.0 ms)`** | 재학습 없음, `F1` 기본 필터 대비 |
| **독립 GT 검증 (87장)** | OCR **`Char F1 90.65%`** · **`Core Phrase Acc 85.63%`** · 의미 전달률 **`80.46% (70/87)`** | `.jpg` 87장 직접 시각 판독 |

## 아키텍처

```mermaid
flowchart LR
    CAM["ESP32-CAM<br/>OV2640 · SVGA MJPEG"] -->|"Wi-Fi :81/stream"| APP["곁말 데스크톱 앱<br/>최신 프레임 1장 · 번역 주기"]
    APP --> PRE["전처리<br/>긴 변 1280px"]
    PRE --> DET["PP-OCRv6 tiny 검출<br/>ONNX Runtime GPU · FP32"]
    DET --> REC["Korean PP-OCRv5 인식<br/>동일 폭 배치 16 · FP32"]
    REC --> F5["F5 디코더<br/>영문 배제 + Softmax ≥ 0.65"]
    F5 -->|"한글 있음"| MT["OPUS-MT ko→en (211M)<br/>PyTorch CUDA · FP16 · beam 2"]
    F5 -.->|"한글 없음 · 0.0 ms 스킵"| UI
    MT --> UI["화면 자막<br/>원문 + 영어 번역"]
    MT --> TTS["eSpeak NG 음성<br/>USB · HDMI · Bluetooth"]
```

자세한 구조는 [docs/architecture.md](docs/architecture.md)를 참고하세요.

## 핵심 엔지니어링

1. **3단 하드웨어 피벗과 이중 GPU 런타임** — `Magic Leap One` → `Jetson Nano P3450 (CPU INT8)` → `Jetson Orin Nano Super`. OCR은 `ONNX Runtime GPU`, 번역은 `PyTorch CUDA FP16`으로 나누고, 소형 배치 OCR은 `FP16 Cast` 오버헤드로 더 느리다는 실측에 따라 **`OCR FP32 + 번역 FP16` 혼합 정밀도**를 채택했습니다. → [architecture.md](docs/architecture.md)
2. **F5 Softmax 필터 (재학습 없음)** — `K-STR` 120씬 `2,423` 토큰의 Softmax 분포를 분석해, **비재정규화 Softmax**에서 영문 클래스를 배제하고 `0.65` 임계값을 적용했습니다. 확률 `0.5`를 넘는 클래스는 유일한 1등이므로 영문 클래스가 거부 버퍼 역할을 합니다. → [f5-softmax-filter.md](docs/f5-softmax-filter.md)
3. **자동 지표 착시를 배제한 검증** — K-STR 100장 스케일링(`800회`), T4 `FP32/FP16/FP8` 정밀도 실측, 87장 직접 판독 독립 GT와 비-A 52건 6단계 오류 분해로 다음 과제를 도출했습니다. → [benchmarks.md](docs/benchmarks.md)

| | Before — Jetson Nano P3450 (`CPU INT8`) | After — Orin Nano Super (`CUDA FP16 + F5`) |
| :---: | :---: | :---: |
| **`sample1`** | <img src="docs/images/hud_sample1_before_p3450.jpg" width="360" alt="P3450 sample1"><br/>`"No-Dos"` 21회 반복 · **`17,479 ms`** | <img src="docs/images/hud_sample1_after_orin_f5.jpg" width="360" alt="Orin sample1"><br/>반복 루프 해소 · 벤치마크 `740 ms` (HUD 단일 실행 `856 ms`; OCR 오탈자는 남음 → `F5+`) |
| **`sample5`** | <img src="docs/images/hud_sample5_before_p3450.jpg" width="360" alt="P3450 sample5"><br/>`"How much is the US dollar worth?"` 환각 | <img src="docs/images/hud_sample5_after_orin_f5.jpg" width="360" alt="Orin sample5"><br/>영문 배제 → `"How big is Americano?"` · `637 ms` |

## 빠른 시작

### 1. Jetson Orin Nano에 설치 (릴리스 `v1.0.0`)

JetPack 6.x(L4T R36.4.4, CUDA 12.6) 기준입니다. [릴리스 v1.0.0](https://github.com/Ecstatic010710/gyeotmal/releases/tag/v1.0.0)의 `orin-reader.tar.gz`(약 382 MiB)에는 GUI·추론 코드·OCR/번역 가중치·샘플 사진·카메라 펌웨어 소스가 모두 들어 있습니다.

```bash
cd ~
gh release download v1.0.0 -R Ecstatic010710/gyeotmal -p orin-reader.tar.gz   # 또는 릴리스 페이지에서 다운로드
tar -xzf orin-reader.tar.gz
cd orin-reader
bash install.sh                                  # GPU 가상환경(pipeline/.venv_orin) 자동 구성
# 기존 GPU 가상환경을 재사용하려면: bash install.sh /path/to/.venv_orin/bin/python
```

최초 설치에는 인터넷과 sudo 권한이 필요합니다. 설치 후 Ubuntu 앱 목록에서 **곁말 → 샘플로 확인**을 누르면 카메라 없이 모델과 음성 경로를 점검할 수 있습니다. 압축을 푼 폴더는 같은 위치에 두세요.

### 2. ESP32-CAM 카메라 준비

AI Thinker ESP32-CAM (OV2640, 4 MB 플래시) 기준입니다. 자세한 절차는 [firmware/README.md](firmware/README.md)를 참고하세요.

- **빌드된 이미지:** 릴리스의 `gyeotmal-esp32cam.zip` → `python -m esptool --chip esp32 --port <PORT> write_flash 0x0 gyeotmal-camera.factory.bin`
- **소스 빌드:** Arduino IDE(Arduino-ESP32 `2.0.17`, 보드 **AI Thinker ESP32-CAM**)로 `firmware/GyeotmalCamera/GyeotmalCamera.ino` 업로드, 또는 `cd firmware && pio run -t upload`
- **Wi-Fi 설정:** 시리얼 모니터 `115200 baud / Newline`에서
  - `DIRECT` → 핫스팟 비밀번호 입력 → Orin을 **Gyeotmal-CAM**에 접속 → 앱에 **`192.168.4.1`** 입력
  - `SETUP` → 2.4 GHz 공유기 SSID·비밀번호 입력 → 보드가 출력한 `http://<IP>:81/stream`을 앱에 입력

### 3. 소스에서 실행 (데스크톱 CPU 미리보기)

```bash
git clone https://github.com/Ecstatic010710/gyeotmal.git && cd gyeotmal
python3 -m venv .venv && source .venv/bin/activate
pip install -r pipeline/jetson_nano/requirements-orin.txt torch onnxruntime "Pillow>=9.1" customtkinter==5.2.2 pyyaml
python scripts/download_models.py               # OCR ONNX + OPUS-MT → pipeline/models/ (git 제외)
python -m app.live_gui --device cpu             # 또는: python app/live_gui.py --device cpu
```

- 고정 버전(`numpy==1.24.4`, `transformers==4.40.2`) 때문에 Python `3.8~3.11`을 권장합니다.
- `--pipeline /custom/path`로 다른 모델·파이프라인 폴더를 지정할 수 있습니다(기본값 `pipeline/`).
- 테스트: `python3 -m unittest discover -s tests -p "test_core.py" -v` (표준 라이브러리만 필요) · `python -m unittest tests.test_reader -v` (GUI 회귀, 디스플레이·Pillow·CustomTkinter 필요)
- 릴리스 재생성: `python scripts/build_release.py --models-dir pipeline/models` → `dist/orin-reader.tar.gz`

### 4. 문제 해결

| 증상 | 확인할 곳 |
| :--- | :--- |
| `재연결 대기`가 계속됨 | 카메라 전원·시리얼에 출력된 IP·LAN의 기기 간 통신 허용 여부, 포트 `81`과 `/stream` 경로. 스트림은 한 번에 한 클라이언트만 받으므로 브라우저 탭을 닫으세요. |
| 영상은 보이나 분석 실패 | 오류 메시지를 확인하고 **샘플로 확인**으로 모델을 점검합니다. `OCR CUDA 초기화 실패`라면 GPU Python 경로로 `install.sh`를 다시 실행합니다. |
| 원문·번역은 보이나 무음 | **자동 읽기** 스위치, **스피커** 메뉴의 장치(`연결 안 됨` 표시)와 볼륨. `pactl list short sinks`, `espeak-ng -v en-us "Speaker test"`로 점검합니다. |
| 한글이 네모로 보임 | `sudo apt-get install fonts-noto-cjk` 후 앱을 다시 엽니다. |
| `모델이 없습니다` (소스 설치) | `python scripts/download_models.py`로 `pipeline/models/`를 준비하거나 릴리스 아카이브를 사용합니다. |
| 첫 번역이 느림 | 첫 실행의 CUDA 초기화(`1~4초`)입니다. 앱은 기동 직후 백그라운드에서 예열하므로 잠시 후 정상 속도(`0.4~0.6초`)가 됩니다. |

## 저장소 구조

```text
gyeotmal/
├── app/                  # 데스크톱 GUI (live_gui, reader_ui, stream, inference, paths, signs)
├── pipeline/
│   ├── jetson_nano/      # OCR(ocr.py, ctc.py=F5) · 번역(translator.py) · HUD · 진단 · 벤치마크 · run_orin.sh
│   └── server/           # OPUS-MT 번역 엔진 (transformers, FP16/FP32)
├── firmware/             # ESP32-CAM MJPEG 펌웨어 (Arduino IDE / PlatformIO)
├── scripts/              # install.sh · build_release.py · download_models.py
├── assets/               # Pretendard 글꼴, 로고·아이콘, 알림음
├── tests/                # test_core.py (표준 라이브러리) · test_reader.py (GUI 회귀)
└── docs/                 # architecture · f5-softmax-filter · benchmarks · images
```

## 하드웨어 여정

| 단계 | 플랫폼 | 런타임 | 결과 |
| :--- | :--- | :--- | :--- |
| 1 | Jetson Nano P3450 (4GB, JetPack 4.6) | Docker · `ONNX Runtime CPU` + `CTranslate2 INT8` | 완전 단독 구동, 초기 `34초 → 정상 5장 평균 3.82초`. 자간·한영 혼용·반복 루프 병목 발견 |
| 2 | **Jetson Orin Nano Super (8GB, JetPack 6.2.1, 15W)** | `ONNX Runtime GPU` + `PyTorch 2.8 CUDA FP16` | **최종 제품.** `board6` `593.82 ms`, Peak VRAM `425.26 MiB`, ESP32-CAM 무선 입력 + 음성 출력 |
| 3 | iPad 6세대 (A10 Fusion, 2GB RAM) | Flutter + Objective-C++ · `Accelerate + RUY INT8` | 동일 경량 가중치(`~220 MB`) 재사용 올인원 프로토타입 (실기기 지연 실측 대기) |

## 다음 엔지니어링 로드맵

87장 오류 분해(비-A `52건`)에서 도출한 우선순위입니다. 상세: [benchmarks.md](docs/benchmarks.md#6-차기-엔지니어링-로드맵)

1. **`F5+`** — 한글과 같은 박스에 결합된 영문 고유명사 보존 (`ocr_recognition_error` `30.8%`)
2. **줄·위계 단위 분리 배치 번역** — 제목·본문·출판사 블록 분리 (`mt_truncation` `23.1%` + `mt_repetition_or_merge` `13.5%`)
3. **멀티스케일 검출 폴백** — `boxes == 0`일 때만 `320px` 재검출 (`ocr_detection_miss` `9.6%`)
4. **Soft/Hard Timeout** — `repetition_penalty 1.15~1.2`, `no_repeat_ngram_size=3`, `max_time 1.0~1.5s`
5. **상주 데몬 Warm-up · TensorRT** — Cold-Start(`1~4초`) 제거

## 라이선스

곁말의 소스 코드는 [MIT License](LICENSE)를 따릅니다. Pretendard 글꼴(OFL-1.1), PP-OCR 모델(Apache-2.0), OPUS-MT(CC-BY-4.0), CustomTkinter(MIT), eSpeak NG(GPL-3.0, 외부 프로그램), arduino-esp32(LGPL-2.1) 등 서드파티 구성 요소의 고지는 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)에 정리했습니다.
