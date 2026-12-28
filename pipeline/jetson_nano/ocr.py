"""PP-OCRv6 detection + Korean PP-OCRv5 recognition, ONNX CPU/CUDA (FP32/FP16) with batched recognition.

Pre/postprocessing follows the downloaded Paddle inference.yml contracts.
No Paddle, PyTorch, translation weights, or network requests are used here.
"""

from collections import defaultdict
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper

from .ctc import F5_THRESHOLD, decode_tokens


def order_quad(points):
    points = np.asarray(points, dtype=np.float32)
    total, diff = points.sum(axis=1), np.diff(points, axis=1).ravel()
    return np.array([points[total.argmin()], points[diff.argmin()],
                     points[total.argmax()], points[diff.argmax()]], dtype=np.float32)


def ctc_decode(probabilities, characters, ocr_filter="baseline"):
    """Greedy CTC decode of one ``[T, classes]`` Softmax matrix; see ``ctc.decode_tokens``."""
    if probabilities.ndim != 2 or probabilities.shape[1] != len(characters):
        raise ValueError("Recognizer class count does not match profile.json character dictionary")
    indices = probabilities.argmax(axis=1)
    scores = probabilities[np.arange(len(indices)), indices]
    return decode_tokens(indices, scores, characters, ocr_filter)


class OnnxOCR:
    def __init__(self, model_dir, threads=2, det_max_side=960, max_blocks=32, ocr_filter="baseline",
                 device="cpu", precision="fp32", batch_size=16):
        if ocr_filter not in ("baseline", "f5"):
            raise ValueError("ocr_filter must be baseline or f5")
        if precision not in ("int8", "fp16", "fp32"):
            raise ValueError("precision must be int8, fp16 or fp32")
        self.ocr_filter = ocr_filter
        self.device = device or "cpu"
        self.batch_size = max(1, min(int(batch_size), 64))
        model_dir = Path(model_dir)
        self.profile = json.loads((model_dir / "profile.json").read_text(encoding="utf-8"))
        self.det_max_side = max(128, min(int(det_max_side), 1280))
        self.max_blocks = max(1, min(int(max_blocks), 128))
        use_fp16 = (
            precision == "fp16"
            and (model_dir / "detector_fp16.onnx").is_file()
            and (model_dir / "recognizer_fp16.onnx").is_file()
        )
        self.precision = "fp16" if use_fp16 else "fp32"
        det_file = "detector_fp16.onnx" if use_fp16 else "detector.onnx"
        rec_file = "recognizer_fp16.onnx" if use_fp16 else "recognizer.onnx"
        available = ort.get_available_providers()
        if str(self.device).startswith("cuda") and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = max(1, min(int(threads), 4))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        disabled = ["SimplifiedLayerNormFusion"] if use_fp16 else None
        self.detector = ort.InferenceSession(
            str(model_dir / det_file), options, providers=providers, disabled_optimizers=disabled
        )
        self.recognizer = ort.InferenceSession(
            str(model_dir / rec_file), options, providers=providers, disabled_optimizers=disabled
        )
        self.provider = self.detector.get_providers()[0]
        self.det_input = self.detector.get_inputs()[0].name
        self.rec_input = self.recognizer.get_inputs()[0].name

    def _detect(self, image):
        height, width = image.shape[:2]
        scale = min(1.0, self.det_max_side / float(max(height, width)))
        resized_h = max(32, int(round(height * scale / 32)) * 32)
        resized_w = max(32, int(round(width * scale / 32)) * 32)
        resized = cv2.resize(image, (resized_w, resized_h)).astype(np.float32) / 255.0
        resized = (resized - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None])
        prediction = self.detector.run(None, {self.det_input: tensor})[0]
        if prediction.ndim != 4 or prediction.shape[1] != 1:
            raise ValueError("Expected PP-OCRv6 DB probability map [1,1,H,W]")
        probability = prediction[0, 0]
        bitmap = (probability > self.profile["det_thresh"]).astype(np.uint8) * 255
        contours = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
        map_h, map_w = probability.shape
        boxes = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:1000]:
            rectangle = cv2.minAreaRect(contour)
            if min(rectangle[1]) < 3:
                continue
            box = cv2.boxPoints(rectangle)
            left, top = np.floor(box.min(axis=0)).astype(int)
            right, bottom = np.ceil(box.max(axis=0)).astype(int)
            left, top = max(0, left), max(0, top)
            right, bottom = min(map_w - 1, right), min(map_h - 1, bottom)
            if right <= left or bottom <= top:
                continue
            mask = np.zeros((bottom - top + 1, right - left + 1), np.uint8)
            cv2.fillPoly(mask, [(box - [left, top]).astype(np.int32)], 1)
            score = cv2.mean(probability[top:bottom + 1, left:right + 1], mask)[0]
            if score < self.profile["box_thresh"]:
                continue
            perimeter = cv2.arcLength(box.astype(np.float32), True)
            if perimeter <= 0:
                continue
            distance = cv2.contourArea(box) * self.profile["unclip_ratio"] / perimeter
            offset = pyclipper.PyclipperOffset()
            offset.AddPath(np.rint(box * 1024).astype(np.int64).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            expanded = offset.Execute(distance * 1024)
            if len(expanded) != 1:
                continue
            expanded = np.asarray(expanded[0], dtype=np.float32) / 1024
            box = order_quad(cv2.boxPoints(cv2.minAreaRect(expanded)))
            box[:, 0] = np.clip(box[:, 0] * width / map_w, 0, width - 1)
            box[:, 1] = np.clip(box[:, 1] * height / map_h, 0, height - 1)
            boxes.append(box)
            if len(boxes) >= self.max_blocks:
                break
        boxes.sort(key=lambda box: (float(box[:, 1].min()), float(box[:, 0].min())))
        return boxes

    def _prepare_crop(self, image, box):
        top_left, top_right, bottom_right, bottom_left = box
        width = max(1, int(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))))
        height = max(1, int(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))))
        target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
        crop = cv2.warpPerspective(
            image, cv2.getPerspectiveTransform(box, target), (width, height),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        if height / float(width) >= 1.5:
            crop = np.rot90(crop)
        rec_h = self.profile["rec_height"]
        rec_w = min(
            self.profile["rec_max_width"],
            max(self.profile["rec_min_width"], int(math.ceil(rec_h * crop.shape[1] / crop.shape[0]))),
        )
        resized_w = min(rec_w, int(math.ceil(rec_h * crop.shape[1] / crop.shape[0])))
        resized = cv2.resize(crop, (max(1, resized_w), rec_h)).astype(np.float32)
        normalized = resized.transpose(2, 0, 1) / 127.5 - 1.0
        padded = np.zeros((3, rec_h, rec_w), dtype=np.float32)
        padded[:, :, :resized_w] = normalized
        return rec_w, padded

    def _recognize(self, image, box):
        _, padded = self._prepare_crop(image, box)
        output = self.recognizer.run(None, {self.rec_input: padded[None]})[0]
        return ctc_decode(output[0], self.profile["characters"], self.ocr_filter)

    def _recognize_batch(self, image, boxes):
        if not boxes:
            return [], 0
        groups = defaultdict(list)
        for idx, box in enumerate(boxes):
            rec_w, padded = self._prepare_crop(image, box)
            groups[rec_w].append((idx, padded))
        results = [("", 0.0)] * len(boxes)
        num_batches = 0
        for items in groups.values():
            for start in range(0, len(items), self.batch_size):
                chunk = items[start : start + self.batch_size]
                batch_tensor = np.ascontiguousarray(np.stack([item[1] for item in chunk], axis=0))
                outputs = self.recognizer.run(None, {self.rec_input: batch_tensor})[0]
                num_batches += 1
                for (idx, _), probs in zip(chunk, outputs):
                    results[idx] = ctc_decode(probs, self.profile["characters"], self.ocr_filter)
        return results, num_batches

    def run(self, image):
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a non-empty BGR image")
        started = time.perf_counter()
        boxes = self._detect(image)
        decoded_boxes, num_batches = self._recognize_batch(image, boxes)
        blocks = []
        min_conf = F5_THRESHOLD if self.ocr_filter == "f5" else 0.5
        for box, (text, confidence) in zip(boxes, decoded_boxes):
            if text.strip() and confidence >= min_conf:
                blocks.append({"text": text, "confidence": confidence, "polygon": box.tolist()})
        return {
            "source_text": " ".join(block["text"] for block in blocks),
            "blocks": blocks,
            "ocr_ms": round((time.perf_counter() - started) * 1000, 2),
            "detector": self.profile["detector"],
            "recognizer": self.profile["recognizer"],
            "provider": self.provider,
            "precision": self.precision,
            "batch_size": self.batch_size,
            "rec_batches": num_batches,
            "filter": self.ocr_filter,
        }
