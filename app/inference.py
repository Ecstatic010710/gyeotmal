"""Adapter for the integrated inference engine in ``pipeline/`` (jetson_nano + server)."""

import os
from pathlib import Path
import sys


class Pipeline:
    def __init__(self, root, device):
        root = Path(root).resolve()
        if not (root / "jetson_nano/client.py").is_file():
            raise FileNotFoundError(f"Orin 파이프라인을 찾을 수 없습니다: {root}")
        sys.path.insert(0, str(root))
        os.environ["HF_HOME"] = str(root / "models/huggingface")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from jetson_nano.client import prepare_input_image, process_frame
        from jetson_nano.ocr import OnnxOCR
        from jetson_nano.translator import create_translator

        self.prepare = prepare_input_image
        self.process = process_frame
        self.config = dict(mode="standalone", model="opus", device=device,
                           precision="fp16" if device == "cuda" else "fp32", beam_size=2)
        self.ocr = OnnxOCR(root / "models/nano_ocr", threads=4, ocr_filter="f5",
                           device=device, precision="fp32", batch_size=16)
        if device == "cuda" and any(session.get_providers()[0] != "CUDAExecutionProvider"
                                    for session in (self.ocr.detector, self.ocr.recognizer)):
            raise RuntimeError("OCR CUDA 초기화 실패. Orin의 ONNX Runtime GPU 환경을 확인하세요.")
        self.translator = create_translator(self.config)

    def run(self, rgb):
        import cv2
        import numpy as np

        image = self.prepare(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
        result = self.process(image, self.ocr, self.config, translator=self.translator)
        return (result["ocr"]["source_text"], (result["translation"] or {}).get("translated_text", ""),
                result["edge_total_ms"])
