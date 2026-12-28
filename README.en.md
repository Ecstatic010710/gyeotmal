<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo/gyeotmal_logo_dark_transparent.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo/gyeotmal_logo_transparent.png">
  <img alt="곁말 Gyeotmal" src="assets/logo/gyeotmal_logo_transparent.png" width="340">
</picture>

### An on-device OCR & translation reader that reads Korean in the camera view, then shows and speaks it in English — no network required

[한국어](README.md) | **English**

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![Jetson Orin Nano Super](https://img.shields.io/badge/Jetson-Orin%20Nano%20Super-76B900?logo=nvidia&logoColor=white)
![CUDA FP16](https://img.shields.io/badge/CUDA-FP16-76B900?logo=nvidia&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-GPU-005CED?logo=onnx&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)
![ESP32-CAM](https://img.shields.io/badge/ESP32--CAM-MJPEG-E7352C?logo=espressif&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

<img src="docs/images/ui-final.png" alt="Gyeotmal desktop app translating the ESP32-CAM view '학교 교문 앞 주차금지' into English in 0.56 s" width="860">

</div>

**Gyeotmal (곁말)** receives the Wi-Fi video stream of an ESP32-CAM on a **Jetson Orin Nano Super** and turns the Korean text in view into **OCR → Korean-to-English translation → on-screen captions + English speech**, fully offline. Everything from model selection and the decoding algorithm to GPU precision and wireless I/O was designed and verified to run near real time on edge devices with 2–8 GB of memory.

## Key Metrics

| Area | Result | Baseline |
| :--- | :--- | :--- |
| **End-to-end latency** | **`10.27x`** faster — `board6` mean **`6,097.12 → 593.82 ms`**, median **`498.42 ms`** | Jetson Nano P3450 `CPU INT8` → Orin Nano `CUDA FP16 + F5` |
| **Worst case** | `sample1` **`17.48s → 0.74s` (`23.61x`)** — decoder repetition loop eliminated | Same image, after warm-up |
| **GPU memory** | Peak VRAM **`842.65 → 425.26 MiB` (`-49.53%`)**, translations **`37/37` (100%)** identical | OPUS-MT `FP32 → FP16` |
| **F5 Softmax filter** | Mixed Korean–English signs **`chrF++ 23.92 → 54.11 (+126%)`**, pure-English signs skipped **`100% (5/5, 0.0 ms)`** | No retraining; vs. the `F1` baseline filter |
| **Independent GT (87 images)** | OCR **`Char F1 90.65%`** · **`Core Phrase Acc 85.63%`** · meaning delivered **`80.46% (70/87)`** | 87 `.jpg` images labeled by direct visual inspection |

## Architecture

```mermaid
flowchart LR
    CAM["ESP32-CAM<br/>OV2640 · SVGA MJPEG"] -->|"Wi-Fi :81/stream"| APP["Gyeotmal desktop app<br/>latest frame · translation cycle"]
    APP --> PRE["Preprocess<br/>long side 1280 px"]
    PRE --> DET["PP-OCRv6 tiny detector<br/>ONNX Runtime GPU · FP32"]
    DET --> REC["Korean PP-OCRv5 recognizer<br/>same-width batch 16 · FP32"]
    REC --> F5["F5 decoder<br/>drop Latin + Softmax ≥ 0.65"]
    F5 -->|"Hangul found"| MT["OPUS-MT ko→en (211M)<br/>PyTorch CUDA · FP16 · beam 2"]
    F5 -.->|"no Hangul · 0.0 ms skip"| UI
    MT --> UI["On-screen captions<br/>source + English"]
    MT --> TTS["eSpeak NG speech<br/>USB · HDMI · Bluetooth"]
```

See [docs/architecture.md](docs/architecture.md) (Korean) for the full design.

## Core Engineering Highlights

1. **Three-stage hardware pivot and a dual GPU runtime** — `Magic Leap One` → `Jetson Nano P3450 (CPU INT8)` → `Jetson Orin Nano Super`. OCR runs on `ONNX Runtime GPU`, translation on `PyTorch CUDA FP16`; because small-batch OCR measured slower in FP16 (`Cast` overhead), the product uses **mixed precision: OCR FP32 + translation FP16**. → [architecture.md](docs/architecture.md)
2. **F5 Softmax filter (no retraining)** — after analyzing the Softmax distribution of `2,423` tokens across `120` K-STR scenes, Latin classes are excluded on the **unnormalized Softmax** and a `0.65` threshold is applied. Any class above `0.5` is the unique arg-max, so the English classes act as a reject buffer. → [f5-softmax-filter.md](docs/f5-softmax-filter.md)
3. **Validation without metric illusions** — K-STR 100-image scaling (`800` runs), T4 `FP32/FP16/FP8` precision study, an independent ground truth for 87 visually inspected images, and a 6-stage breakdown of the 52 non-A errors that drives the roadmap. → [benchmarks.md](docs/benchmarks.md)

| | Before — Jetson Nano P3450 (`CPU INT8`) | After — Orin Nano Super (`CUDA FP16 + F5`) |
| :---: | :---: | :---: |
| **`sample1`** | <img src="docs/images/hud_sample1_before_p3450.jpg" width="360" alt="P3450 sample1"><br/>`"No-Dos"` repeated 21× · **`17,479 ms`** | <img src="docs/images/hud_sample1_after_orin_f5.jpg" width="360" alt="Orin sample1"><br/>Loop eliminated · benchmark `740 ms` (this HUD run `856 ms`; an OCR typo remains → `F5+`) |
| **`sample5`** | <img src="docs/images/hud_sample5_before_p3450.jpg" width="360" alt="P3450 sample5"><br/>Hallucinated `"How much is the US dollar worth?"` | <img src="docs/images/hud_sample5_after_orin_f5.jpg" width="360" alt="Orin sample5"><br/>Latin dropped → `"How big is Americano?"` · `637 ms` |

## Quick Start

### 1. Install on Jetson Orin Nano (release `v1.0.0`)

Targets JetPack 6.x (L4T R36.4.4, CUDA 12.6). `orin-reader.tar.gz` (about 382 MiB) from [release v1.0.0](https://github.com/Ecstatic010710/gyeotmal/releases/tag/v1.0.0) contains the GUI, inference code, OCR/translation weights, a sample photo and the camera firmware sources.

```bash
cd ~
gh release download v1.0.0 -R Ecstatic010710/gyeotmal -p orin-reader.tar.gz   # or download it from the release page
tar -xzf orin-reader.tar.gz
cd orin-reader
bash install.sh                                  # creates the GPU venv (pipeline/.venv_orin)
# To reuse an existing GPU venv: bash install.sh /path/to/.venv_orin/bin/python
```

The first install needs internet access and sudo. Afterwards open **곁말 → 샘플로 확인 (Try sample)** from the Ubuntu app list to check the models and the audio path without a camera. Keep the extracted folder where it is.

### 2. Prepare the ESP32-CAM

For the AI Thinker ESP32-CAM (OV2640, 4 MB flash). See [firmware/README.md](firmware/README.md) (Korean) for details.

- **Prebuilt image:** `gyeotmal-esp32cam.zip` from the release → `python -m esptool --chip esp32 --port <PORT> write_flash 0x0 gyeotmal-camera.factory.bin`
- **From source:** upload `firmware/GyeotmalCamera/GyeotmalCamera.ino` with Arduino IDE (Arduino-ESP32 `2.0.17`, board **AI Thinker ESP32-CAM**), or `cd firmware && pio run -t upload`
- **Wi-Fi setup** in the serial monitor (`115200 baud / Newline`):
  - `DIRECT` → choose a hotspot password → join **Gyeotmal-CAM** from the Orin → enter **`192.168.4.1`** in the app
  - `SETUP` → enter a 2.4 GHz router SSID and password → enter the printed `http://<IP>:81/stream` in the app

### 3. Run from source (desktop CPU preview)

```bash
git clone https://github.com/Ecstatic010710/gyeotmal.git && cd gyeotmal
python3 -m venv .venv && source .venv/bin/activate
pip install -r pipeline/jetson_nano/requirements-orin.txt torch onnxruntime "Pillow>=9.1" customtkinter==5.2.2 pyyaml
python scripts/download_models.py               # OCR ONNX + OPUS-MT → pipeline/models/ (not in git)
python -m app.live_gui --device cpu             # or: python app/live_gui.py --device cpu
```

- Python `3.8–3.11` is recommended because of the pinned versions (`numpy==1.24.4`, `transformers==4.40.2`).
- Use `--pipeline /custom/path` for another model/pipeline folder (default: `pipeline/`).
- Tests: `python3 -m unittest discover -s tests -p "test_core.py" -v` (standard library only) · `python -m unittest tests.test_reader -v` (GUI regression; needs a display, Pillow and CustomTkinter)
- Rebuild the release: `python scripts/build_release.py --models-dir pipeline/models` → `dist/orin-reader.tar.gz`

### 4. Troubleshooting

| Symptom | What to check |
| :--- | :--- |
| Stuck on `재연결 대기` (waiting to reconnect) | Camera power, the IP printed on serial, client isolation on the LAN, port `81` and the `/stream` path. The stream serves one client at a time, so close any browser tab. |
| Video shows but analysis fails | Read the error, then use **샘플로 확인** to test the models. On `OCR CUDA 초기화 실패` (CUDA init failure), rerun `install.sh` with the GPU Python path. |
| Text and translation show but no sound | The auto-read switch, the device in the **스피커** (speaker) menu (`연결 안 됨` = disconnected) and volume. Check with `pactl list short sinks` and `espeak-ng -v en-us "Speaker test"`. |
| Hangul renders as boxes | `sudo apt-get install fonts-noto-cjk`, then reopen the app. |
| `모델이 없습니다` (models missing, source install) | Run `python scripts/download_models.py` to fill `pipeline/models/`, or use the release archive. |
| First translation is slow | CUDA initialization on first run (`1–4 s`). The app warms up in the background right after launch, then settles at `0.4–0.6 s`. |

## Repository Structure

```text
gyeotmal/
├── app/                  # Desktop GUI (live_gui, reader_ui, stream, inference, paths, signs)
├── pipeline/
│   ├── jetson_nano/      # OCR (ocr.py, ctc.py = F5) · translation (translator.py) · HUD · doctor · benchmark · run_orin.sh
│   └── server/           # OPUS-MT translation engine (transformers, FP16/FP32)
├── firmware/             # ESP32-CAM MJPEG firmware (Arduino IDE / PlatformIO)
├── scripts/              # install.sh · build_release.py · download_models.py
├── assets/               # Pretendard fonts, logo and icons, chime
├── tests/                # test_core.py (stdlib only) · test_reader.py (GUI regression)
└── docs/                 # architecture · f5-softmax-filter · benchmarks · images
```

## Hardware Journey

| Stage | Platform | Runtime | Outcome |
| :--- | :--- | :--- | :--- |
| 1 | Jetson Nano P3450 (4GB, JetPack 4.6) | Docker · `ONNX Runtime CPU` + `CTranslate2 INT8` | Fully standalone; initial `34 s → 3.82 s` average on 5 normal images. Exposed spacing, mixed-language and repetition-loop bottlenecks |
| 2 | **Jetson Orin Nano Super (8GB, JetPack 6.2.1, 15W)** | `ONNX Runtime GPU` + `PyTorch 2.8 CUDA FP16` | **Final product.** `board6` `593.82 ms`, peak VRAM `425.26 MiB`, ESP32-CAM wireless input + speech output |
| 3 | iPad 6th gen (A10 Fusion, 2GB RAM) | Flutter + Objective-C++ · `Accelerate + RUY INT8` | All-in-one prototype reusing the same lightweight weights (`~220 MB`); on-device latency measurement pending |

## Next Engineering Roadmap

Priorities derived from the 87-image error breakdown (`52` non-A cases). Details: [benchmarks.md](docs/benchmarks.md#6-차기-엔지니어링-로드맵)

1. **`F5+`** — keep English proper nouns that share a box with Hangul (`ocr_recognition_error` `30.8%`)
2. **Per-line / per-hierarchy batched translation** — translate title, body and publisher blocks separately (`mt_truncation` `23.1%` + `mt_repetition_or_merge` `13.5%`)
3. **Multi-scale detection fallback** — re-detect at `320 px` only when `boxes == 0` (`ocr_detection_miss` `9.6%`)
4. **Soft/Hard timeout guard** — `repetition_penalty 1.15–1.2`, `no_repeat_ngram_size=3`, `max_time 1.0–1.5 s`
5. **Resident daemon warm-up · TensorRT** — remove the cold start (`1–4 s`)

## License

Gyeotmal's source code is released under the [MIT License](LICENSE). Notices for third-party components — Pretendard font (OFL-1.1), PP-OCR models (Apache-2.0), OPUS-MT (CC-BY-4.0), CustomTkinter (MIT), eSpeak NG (GPL-3.0, external program), arduino-esp32 (LGPL-2.1) and others — are collected in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
