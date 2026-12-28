"""Assemble the relocatable Orin release archive ``orin-reader.tar.gz``.

Code, assets and firmware come from THIS repository; model weights come from a models
folder kept outside git (``pipeline/models`` by default, see ``scripts/download_models.py``).

The archive keeps the flat layout of the published v1.0.0 release::

    orin-reader/
      live_gui.py reader_ui.py stream.py inference.py paths.py signs.py install.sh
      README.md README.en.md LICENSE THIRD_PARTY_LICENSES.md
      assets/   firmware/   pipeline/{jetson_nano,server,models}/

Examples::

    python scripts/build_release.py                              # models in pipeline/models
    python scripts/build_release.py --models-dir /data/models
    python scripts/build_release.py /path/to/Edge_OCR_Translation # legacy: uses <dir>/models
"""

import argparse
import io
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile

REPO = Path(__file__).resolve().parent.parent
PREFIX = "orin-reader/"
OPUS_CACHE = "huggingface/hub/models--Helsinki-NLP--opus-mt-tc-big-ko-en/"

APP_FILES = ("live_gui.py", "reader_ui.py", "stream.py", "inference.py", "paths.py", "signs.py")
DOC_FILES = ("README.md", "README.en.md", "LICENSE", "THIRD_PARTY_LICENSES.md")
ASSET_FILES = (
    "fonts/Pretendard-Regular.otf", "fonts/Pretendard-Bold.otf", "fonts/Pretendard-LICENSE.txt",
    "sounds/chime.wav", "logo/gyeotmal_logo_transparent.png", "logo/gyeotmal_icon.png",
    "logo/gyeotmal_icon.ico",
)
FIRMWARE_FILES = (
    "README.md", "platformio.ini", "GyeotmalCamera/GyeotmalCamera.ino",
    "GyeotmalCamera/camera_stream.cpp", "GyeotmalCamera/camera_stream.h",
    "GyeotmalCamera/wifi_setup.cpp", "GyeotmalCamera/wifi_setup.h",
)
PIPELINE_FILES = tuple("jetson_nano/" + name for name in (
    "__init__.py", "client.py", "ctc.py", "ocr.py", "translator.py", "doctor.py", "hud.py",
    "client.example.json", "requirements-orin.txt", "run_orin.sh", "samples/demo.jpg",
)) + ("server/__init__.py", "server/translation.py")
OPUS_FILES = (
    "config.json", "generation_config.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.json", "source.spm", "target.spm", "model.safetensors",
)


def collect(models):
    """Return ``[(source path, archive name)]`` for every file in the release."""
    files = [(REPO / "app" / name, name) for name in APP_FILES]
    files.append((REPO / "scripts" / "install.sh", "install.sh"))
    files += [(REPO / name, name) for name in DOC_FILES]
    files += [(REPO / "assets" / name, "assets/" + name) for name in ASSET_FILES]
    files += [(REPO / "firmware" / name, "firmware/" + name) for name in FIRMWARE_FILES]
    files += [(REPO / "pipeline" / name, "pipeline/" + name) for name in PIPELINE_FILES]
    files += [(models / "nano_ocr" / name, "pipeline/models/nano_ocr/" + name)
              for name in ("detector.onnx", "recognizer.onnx", "profile.json")]
    ref = OPUS_CACHE + "refs/main"
    if not (models / ref).is_file():
        raise FileNotFoundError(f"{models / ref} (run scripts/download_models.py first)")
    revision = (models / ref).read_text().strip()
    files.append((models / ref, "pipeline/models/" + ref))
    files += [(models / OPUS_CACHE / "snapshots" / revision / name,
               f"pipeline/models/{OPUS_CACHE}snapshots/{revision}/{name}") for name in OPUS_FILES]
    missing = [str(path) for path, _ in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing release inputs:\n  " + "\n  ".join(missing))
    return files, revision


def anonymize(member, mode=0o644):
    """Drop local owner names/ids and normalize permissions in archive headers."""
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    member.mode = mode
    return member


def build(models, output):
    files, revision = collect(models)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        temp = Path(temporary.name)
    try:
        with tarfile.open(temp, "w:gz", compresslevel=1, dereference=True) as archive:
            for path, relative in files:
                if relative.endswith(".sh"):
                    # Source checkouts on Windows may use CRLF; scripts must stay executable.
                    data = path.read_bytes().replace(b"\r\n", b"\n")
                    member = anonymize(tarfile.TarInfo(PREFIX + relative), 0o755)
                    member.size, member.mtime = len(data), int(path.stat().st_mtime)
                    archive.addfile(member, io.BytesIO(data))
                else:
                    archive.add(path, PREFIX + relative, recursive=False, filter=anonymize)
        temp.replace(output)
    finally:
        if temp.exists():
            temp.unlink()
    print(f"{output} ({output.stat().st_size / 2**20:.1f} MiB), OPUS-MT {revision}")


def resolve_models(args, parser):
    if args.models_dir and args.legacy_pipeline:
        parser.error("use either --models-dir or the legacy positional path, not both")
    if args.legacy_pipeline:
        legacy = args.legacy_pipeline.resolve()
        return legacy / "models" if (legacy / "models").is_dir() else legacy
    return (args.models_dir or REPO / "pipeline" / "models").resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "legacy_pipeline", nargs="?", type=Path, metavar="EDGE_OCR_TRANSLATION",
        help="legacy: experiment folder whose models/ subfolder holds the weights",
    )
    parser.add_argument(
        "--models-dir", type=Path,
        help="folder with nano_ocr/ and huggingface/ (default: pipeline/models)",
    )
    parser.add_argument("--output", type=Path, default=REPO / "dist" / "orin-reader.tar.gz")
    args = parser.parse_args(argv)
    build(resolve_models(args, parser), args.output.resolve())


if __name__ == "__main__":
    main()
