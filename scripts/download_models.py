"""Download the exact model weights 곁말 runs on into ``pipeline/models/`` (kept out of git).

* OCR (ONNX, official PaddlePaddle exports on Hugging Face)
    - detector  : ``PaddlePaddle/PP-OCRv6_tiny_det_onnx``          -> nano_ocr/detector.onnx
    - recognizer: ``PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx`` -> nano_ocr/recognizer.onnx
    - ``profile.json`` (thresholds + character dictionary) and ``manifest.json`` (SHA-256)
* Translation: ``Helsinki-NLP/opus-mt-tc-big-ko-en`` into a Hugging Face cache at
  ``huggingface/`` so the app can run with ``HF_HUB_OFFLINE=1``.

Requires network access once, plus ``pip install huggingface_hub pyyaml``.

    python scripts/download_models.py                      # -> pipeline/models
    python scripts/download_models.py --models-dir /data/models --skip-translation
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = REPO / "pipeline" / "models"
OPUS = "Helsinki-NLP/opus-mt-tc-big-ko-en"
OCR_MODELS = (
    ("detector", "PP-OCRv6_{detector}_det"),
    ("recognizer", "korean_PP-OCRv5_mobile_rec"),
)
OPUS_PATTERNS = [
    "config.json", "generation_config.json", "*.safetensors", "*.safetensors.index.json",
    "*.spm", "*token*.json", "vocab.json",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_ocr(output, detector):
    from huggingface_hub import HfApi, hf_hub_download
    import yaml

    output.mkdir(parents=True, exist_ok=True)
    manifest = {"format": "onnx", "models": {}}
    configs = {}
    for role, template in OCR_MODELS:
        name = template.format(detector=detector)
        repo = "PaddlePaddle/" + name + "_onnx"
        revision = HfApi().model_info(repo).sha
        files = {}
        for filename, output_name in (("inference.onnx", role + ".onnx"), ("inference.yml", role + ".yml")):
            cached = hf_hub_download(repo, filename, revision=revision)
            target = output / output_name
            shutil.copyfile(cached, target)
            files[output_name] = {"sha256": sha256(target), "bytes": target.stat().st_size}
            if filename.endswith(".yml"):
                configs[role] = yaml.safe_load(target.read_text(encoding="utf-8"))
        manifest["models"][role] = {"name": name, "repo": repo, "revision": revision, "files": files}
        print("OCR model ready: " + name, flush=True)
    post = configs["detector"]["PostProcess"]
    characters = configs["recognizer"]["PostProcess"]["character_dict"]
    profile = {
        "detector": manifest["models"]["detector"]["name"],
        "recognizer": manifest["models"]["recognizer"]["name"],
        "det_thresh": post["thresh"], "box_thresh": post["box_thresh"], "unclip_ratio": post["unclip_ratio"],
        # Index 0 is the CTC blank; the trailing " " is the recognizer's space class.
        "characters": [""] + characters + [" "],
        "rec_height": 48, "rec_min_width": 320, "rec_max_width": 1280,
    }
    for name, value in (("profile.json", profile), ("manifest.json", manifest)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_translation(model):
    from huggingface_hub import snapshot_download

    path = snapshot_download(model, allow_patterns=OPUS_PATTERNS)
    print("Translation cache ready: " + str(path), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS,
                        help="destination folder (default: %(default)s)")
    parser.add_argument("--detector", choices=("tiny", "small"), default="tiny",
                        help="PP-OCRv6 detector size; the shipped app and all benchmarks use tiny")
    parser.add_argument("--translation-model", default=OPUS)
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--skip-translation", action="store_true")
    args = parser.parse_args(argv)
    models = args.models_dir.resolve()
    # Must be set before huggingface_hub is imported.
    os.environ["HF_HOME"] = str(models / "huggingface")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if not args.skip_ocr:
        prepare_ocr(models / "nano_ocr", args.detector)
    if not args.skip_translation:
        prepare_translation(args.translation_model)
    print("Models: " + str(models))


if __name__ == "__main__":
    main()
