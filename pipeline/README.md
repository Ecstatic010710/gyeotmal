# pipeline — integrated inference engine

The on-device engine behind 곁말. `app/inference.py` adds this folder to `sys.path` and calls
`jetson_nano.client.prepare_input_image`, `jetson_nano.ocr.OnnxOCR`, `jetson_nano.client.process_frame`
and `jetson_nano.translator.create_translator`.

| Module | Role |
| :--- | :--- |
| `jetson_nano/client.py` | Long-side 1280 px resize, `process_frame` (OCR → translation), CLI (`--image`, `--camera`, `--text`, `--hud`) |
| `jetson_nano/ocr.py` | PP-OCRv6 tiny DB detector + Korean PP-OCRv5 recognizer on ONNX Runtime (CPU/CUDA), same-width (`rec_w`) batches of 16, vertical-text rotation |
| `jetson_nano/ctc.py` | Pure-Python greedy CTC collapse and the **F5** filter (drop Latin, original Softmax ≥ float32 0.65) |
| `jetson_nano/translator.py` | OPUS-MT ko→en: PyTorch CUDA FP16 / CPU FP32 (`TorchTranslator`) or CTranslate2 INT8 for the P3450 (`LocalTranslator`) |
| `server/translation.py` | `transformers` loader with the OPUS-MT `source.spm` encoder fix and CUDA-synchronized timing |
| `jetson_nano/hud.py` | OpenCV AR HUD subtitle rendering used for the benchmark images |
| `jetson_nano/doctor.py` | Read-only board check (P3450 / Orin Nano, L4T, CUDA FP16 matmul) |
| `jetson_nano/benchmark_orin.py` | Warm, uncached FP32 vs FP16 benchmark (needs the external benchmark data set) |
| `jetson_nano/run_orin.sh` | `setup` (JetPack 6 host venv `.venv_orin`), `doctor`, `image`, `camera`, `text`, `benchmark` |

Model weights live in `pipeline/models/` (git-ignored). Create them with
`python scripts/download_models.py`, or use the release archive which bundles them.

```bash
cd pipeline
bash jetson_nano/run_orin.sh setup                 # once, on JetPack 6
bash jetson_nano/run_orin.sh image jetson_nano/samples/demo.jpg
bash jetson_nano/run_orin.sh text "학교 교문 앞 주차금지"
```
