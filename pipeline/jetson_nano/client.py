"""Jetson Nano P3450 client: standalone on-device OCR + OPUS-MT translation + AR HUD subtitles.

Also preserves split-mode (`--mode split`) HTTP transport for backward compatibility.
"""

import argparse
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from .translator import create_translator


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    model_dir = Path(config.get("model_dir", "../models/nano_ocr"))
    config["model_dir"] = str(model_dir if model_dir.is_absolute() else path.parent / model_dir)
    trans_dir = Path(config.get("translation_model_dir", "../models/nano_translation"))
    config["translation_model_dir"] = str(trans_dir if trans_dir.is_absolute() else path.parent / trans_dir)
    config.setdefault("mode", "standalone")
    config.setdefault("beam_size", 2)
    config.setdefault("max_image_side", 1280)
    return config


def prepare_input_image(image, max_side=1280):
    """Downscale high-resolution phone photos before OCR/HUD while keeping smaller images intact."""
    if image is None or image.ndim != 3:
        raise ValueError("Expected a valid 3-channel BGR image")
    max_side = int(max_side or 0)
    if max_side <= 0:
        return image
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image
    import cv2

    scale = max_side / float(longest)
    new_w = max(32, int(round(width * scale)))
    new_h = max(32, int(round(height * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def post_translation(text, config):
    if not text.strip() or len(text) > 2000:
        raise ValueError("Recognized text must be non-empty and at most 2000 characters")
    base = config["laptop_url"].rstrip("/")
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Set laptop_url to the laptop's private IP, e.g. http://192.168.0.10:8000")
    token = config.get("api_token", "")
    if not token or token == "REPLACE_WITH_SHARED_TOKEN":
        raise ValueError("Set the same API token on the laptop and in client.local.json")
    # Deliberately no image/base64/polygon data: translation is the laptop's only task.
    payload = {"text": text, "source_language": "ko", "target_language": "en"}
    request = urllib.request.Request(
        base + "/v1/translate-text",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-API-Token": token},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=float(config.get("http_timeout_seconds", 90))) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError("Laptop HTTP {}: {}".format(error.code, detail)) from None
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError("Laptop unavailable: {}".format(error)) from None
    if not isinstance(result.get("translated_text"), str) or not result["translated_text"].strip():
        raise RuntimeError("Laptop returned no translation")
    result["round_trip_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return result


def process_frame(image, ocr, config, ocr_only=False, translator=None):
    started = time.perf_counter()
    recognized = ocr.run(image)
    mode = "standalone" if (translator is not None or config.get("mode") == "standalone") else "split"
    result = {"role": "nano_glasses", "mode": mode, "ocr": recognized, "translation": None}
    if recognized["source_text"].strip() and not ocr_only:
        if translator is not None:
            result["translation"] = translator.translate(recognized["source_text"])
        elif mode == "standalone":
            local_translator = create_translator(config)
            result["translation"] = local_translator.translate(recognized["source_text"])
        else:
            result["translation"] = post_translation(recognized["source_text"], config)
        result["status"] = "ok"
    else:
        result["status"] = "ocr_only" if ocr_only else "no_text"
    result["edge_total_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return result


def emit(result, output):
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text, flush=True)
    if output:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("client.local.json"))
    parser.add_argument("--mode", choices=("standalone", "split"), help="Override execution mode (default: standalone)")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--image", type=Path)
    sources.add_argument("--camera", type=int, help="USB V4L2 camera index on Nano")
    sources.add_argument("--text", help="Translate Korean text without OCR/camera")
    parser.add_argument("--ocr-only", action="store_true", help="Verify Nano OCR without translation")
    parser.add_argument("--hud", action="store_true", help="Display OpenCV AR HUD subtitle window")
    parser.add_argument("--hud-output", type=Path, help="Save rendered AR HUD subtitle frame to image file")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0"))
    parser.add_argument("--precision", choices=("int8", "fp16", "fp32"))
    parser.add_argument("--repetition-penalty", type=float)
    parser.add_argument("--ocr-filter", choices=("baseline", "f5"))
    parser.add_argument("--ocr-batch-size", type=int)
    args = parser.parse_args()

    config_path = args.config if args.config.exists() else Path(__file__).with_name("client.example.json")
    config = load_config(config_path)
    if args.mode:
        config["mode"] = args.mode
    for key in ("device", "precision", "repetition_penalty", "ocr_filter", "ocr_batch_size"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.text is not None and args.ocr_only:
        parser.error("--text and --ocr-only cannot be combined")
    if config["mode"] == "split" and any(getattr(args, key) is not None for key in
                                         ("device", "precision", "repetition_penalty")):
        parser.error("Local translation options require --mode standalone")

    translator = None
    if not args.ocr_only and config.get("mode") == "standalone":
        translator = create_translator(config)

    if args.text is not None:
        if config.get("mode") == "standalone":
            emit(translator.translate(args.text), args.output)
        else:
            emit(post_translation(args.text, config), args.output)
        return

    import cv2
    from .hud import render_hud, save_hud_image, show_hud_window
    from .ocr import OnnxOCR

    ocr_device = config.get("device", "cuda" if config.get("precision") == "fp16" else "cpu")
    ocr_precision = config.get("precision", "fp16" if str(ocr_device).startswith("cuda") else "fp32")
    ocr = OnnxOCR(
        config["model_dir"],
        threads=config.get("threads", 4),
        det_max_side=config.get("det_max_side", 960),
        max_blocks=config.get("max_blocks", 32),
        ocr_filter=config.get("ocr_filter", "f5" if str(ocr_device).startswith("cuda") else "baseline"),
        device=ocr_device,
        precision=ocr_precision,
        batch_size=config.get("ocr_batch_size", 16),
    )

    if args.image:
        if args.image.is_dir():
            image_paths = sorted(
                p for p in args.image.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            )
            if not image_paths:
                raise ValueError("No images found in directory: {}".format(args.image))
            out_dir = args.hud_output.parent if args.hud_output else (args.output.parent if args.output else Path("logs"))
            out_dir.mkdir(parents=True, exist_ok=True)
            batch_results = []
            for img_path in image_paths:
                image = cv2.imread(str(img_path))
                if image is None:
                    continue
                image = prepare_input_image(image, max_side=config.get("max_image_side", 1280))
                result = process_frame(image, ocr, config, args.ocr_only, translator=translator)
                result["image_name"] = img_path.name
                if args.hud or args.hud_output:
                    hud_frame = render_hud(image, result)
                    per_hud = save_hud_image(hud_frame, out_dir / "{}_hud.jpg".format(img_path.stem))
                    result["hud_output"] = str(per_hud)
                    if args.hud_output:
                        save_hud_image(hud_frame, args.hud_output)
                    if args.hud:
                        show_hud_window(hud_frame, wait_ms=0)
                emit(result, out_dir / "{}.json".format(img_path.stem))
                batch_results.append(result)
            if args.hud:
                cv2.destroyAllWindows()
            if args.output:
                emit({"batch_count": len(batch_results), "results": batch_results}, args.output)
            return

        image = cv2.imread(str(args.image))
        if image is None:
            raise ValueError("Cannot read image: {}".format(args.image))
        image = prepare_input_image(image, max_side=config.get("max_image_side", 1280))
        result = process_frame(image, ocr, config, args.ocr_only, translator=translator)
        if args.hud or args.hud_output:
            hud_frame = render_hud(image, result)
            if args.hud_output:
                saved = save_hud_image(hud_frame, args.hud_output)
                result["hud_output"] = str(saved)
            if args.hud:
                show_hud_window(hud_frame, wait_ms=0)
                cv2.destroyAllWindows()
        emit(result, args.output)
        return

    camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open USB camera /dev/video{}".format(args.camera))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, int(config.get("camera_width", 1280)))
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, int(config.get("camera_height", 720)))
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera frame read failed")
            try:
                result = process_frame(frame, ocr, config, args.ocr_only, translator=translator)
            except (RuntimeError, ValueError) as error:
                result = {
                    "role": "nano_glasses",
                    "mode": config.get("mode", "standalone"),
                    "status": "error",
                    "error": str(error),
                    "translation": None,
                }
            if args.hud or args.hud_output:
                hud_frame = render_hud(frame, result)
                if args.hud_output:
                    saved = save_hud_image(hud_frame, args.hud_output)
                    result["hud_output"] = str(saved)
                if args.hud and show_hud_window(hud_frame, wait_ms=1):
                    emit(result, args.output)
                    break
            emit(result, args.output)
            time.sleep(max(0.25, float(config.get("capture_interval_seconds", 2))))
    finally:
        camera.release()
        if args.hud:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError, KeyError) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        raise SystemExit(1)
