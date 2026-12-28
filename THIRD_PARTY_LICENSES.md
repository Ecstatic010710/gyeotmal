# Third-Party Licenses

곁말 (Gyeotmal)'s own source code is released under the [MIT License](LICENSE). The project
also bundles, downloads, links or invokes the third-party components below. Each stays under
its own license; this file is a summary, and the upstream license text is authoritative.

## 1. Bundled in this repository

| Component | Where | License | Copyright / Source |
| :--- | :--- | :--- | :--- |
| **Pretendard** font (Regular, Bold) | `assets/fonts/Pretendard-*.otf` | [SIL Open Font License 1.1](assets/fonts/Pretendard-LICENSE.txt) | © 2021 Kil Hyung-jin, Reserved Font Name "Pretendard" — <https://github.com/orioncactus/pretendard> |

The OFL-1.1 text ships next to the fonts in [`assets/fonts/Pretendard-LICENSE.txt`](assets/fonts/Pretendard-LICENSE.txt)
and is copied into the user's font folder by `scripts/install.sh`. The fonts may be bundled
with software but may not be sold by themselves.

## 2. Model weights (not in git; downloaded by `scripts/download_models.py`, bundled in the release archive)

| Model | Used as | License | Source |
| :--- | :--- | :--- | :--- |
| **PP-OCRv6_tiny_det** (ONNX) | Text detector `nano_ocr/detector.onnx` | Apache License 2.0 | PaddlePaddle / PaddleOCR — <https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx> |
| **korean_PP-OCRv5_mobile_rec** (ONNX) | Korean recognizer `nano_ocr/recognizer.onnx` | Apache License 2.0 | PaddlePaddle / PaddleOCR — <https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx> |
| **OPUS-MT `opus-mt-tc-big-ko-en`** | Korean → English translator | Creative Commons Attribution 4.0 (CC-BY-4.0) | Language Technology Research Group, University of Helsinki (Tatoeba-Challenge / OPUS-MT) — <https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-ko-en> |

Attribution for OPUS-MT (CC-BY-4.0): *Tiedemann, J. & Thottingal, S. (2020). "OPUS-MT — Building
open translation services for the World." Proceedings of EAMT 2020.* The weights are used
unmodified at inference time (FP16 cast on CUDA, FP32 on CPU).

## 3. Python runtime dependencies (installed with pip, not redistributed in git)

| Package | License | Role |
| :--- | :--- | :--- |
| **CustomTkinter** 5.2.2 | MIT (© Tom Schimansky) | Desktop UI widgets (`app/reader_ui.py`) |
| Pillow | MIT-CMU (HPND) | Frame decoding and preview |
| PyTorch | BSD-3-Clause | OPUS-MT inference (CUDA FP16) |
| ONNX Runtime / onnxruntime-gpu | MIT | OCR inference |
| Hugging Face Transformers, huggingface_hub, tokenizers, safetensors | Apache-2.0 | Translator loading and offline cache |
| sentencepiece | Apache-2.0 | OPUS-MT tokenization |
| OpenCV (`opencv-python-headless`) | Apache-2.0 | Image pre/post-processing, HUD |
| NumPy | BSD-3-Clause | Tensor handling |
| pyclipper | MIT (wraps Clipper, BSL-1.0) | DB text-box unclipping |
| PyYAML | MIT | Reading Paddle `inference.yml` in `scripts/download_models.py` |
| sacrebleu | Apache-2.0 | chrF++ in `pipeline/jetson_nano/benchmark_orin.py` |

See `pipeline/jetson_nano/requirements-orin.txt` for pinned versions on JetPack.

## 4. External programs (invoked as separate processes, not linked or redistributed)

| Program | License | How it is used |
| :--- | :--- | :--- |
| **eSpeak NG** | GNU GPL v3.0 or later | English text-to-speech. Installed by the system package manager (`apt-get install espeak-ng`) and run as a subprocess (`espeak-ng -v en-us …`). 곁말 does not include, link to or modify eSpeak NG. — <https://github.com/espeak-ng/espeak-ng> |
| PulseAudio / PipeWire utilities (`paplay`, `pactl`), ALSA `aplay` | LGPL-2.1+ / GPL-2.0+ | Chime playback and output-device listing via subprocess |

## 5. ESP32-CAM firmware (`firmware/`)

| Component | License | Notes |
| :--- | :--- | :--- |
| **Arduino core for ESP32** (`arduino-esp32`) | GNU LGPL v2.1 | The sketch is compiled and statically linked against this core. The firmware sources in `firmware/` are provided in full, so the prebuilt `gyeotmal-camera.factory.bin` can be rebuilt and relinked with a modified core (Arduino IDE or `pio run`). — <https://github.com/espressif/arduino-esp32> |
| esp32-camera driver (`esp_camera.h`) | Apache-2.0 | Shipped with arduino-esp32 — <https://github.com/espressif/esp32-camera> |
| ESP-IDF components (`esp_http_server`, Wi-Fi, NVS) | Apache-2.0 | Shipped with arduino-esp32 (the `Preferences` wrapper itself is part of arduino-esp32) — <https://github.com/espressif/esp-idf> |

The AI Thinker ESP32-CAM pin assignment follows Espressif's public `CameraWebServer` example
(`camera_pins.h`).
