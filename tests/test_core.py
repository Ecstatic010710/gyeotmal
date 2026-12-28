"""Core unit tests that need only the Python standard library (3.8+).

No Pillow, CustomTkinter, NumPy, ONNX Runtime, PyTorch, models or GPU are required::

    python3 -m unittest discover -s tests -p "test_core.py" -v
"""

import ast
import email.message
import importlib.util
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pipeline"))

from app import paths, signs, stream  # noqa: E402
from jetson_nano import ctc  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CameraUrlTest(unittest.TestCase):
    def test_bare_ip_gets_default_port_and_stream_path(self):
        self.assertEqual(stream.camera_url("192.168.4.1"), "http://192.168.4.1:81/stream")
        self.assertEqual(stream.camera_url("  192.168.4.1 \n"), "http://192.168.4.1:81/stream")
        self.assertEqual(stream.camera_url("http://cam.local/"), "http://cam.local:81/stream")

    def test_explicit_port_or_path_is_kept(self):
        self.assertEqual(stream.camera_url("192.168.0.7:81"), "http://192.168.0.7:81/stream")
        self.assertEqual(stream.camera_url("10.0.0.5:8080"), "http://10.0.0.5:8080/stream")
        self.assertEqual(
            stream.camera_url("https://10.0.0.5/video/"), "https://10.0.0.5/video"
        )
        self.assertEqual(
            stream.camera_url("http://10.0.0.5:9000/live?fps=10"), "http://10.0.0.5:9000/live?fps=10"
        )

    def test_invalid_addresses_are_rejected(self):
        for address in (
            "", "   ", "ftp://192.168.4.1", "rtsp://cam/stream", "http://",
            "192.168.4.1 /stream", "http://cam\t.local", "user:secret@192.168.4.1",
            "http://admin@192.168.4.1:81/stream", "192.168.4.1:99999", "192.168.4.1:port",
        ):
            with self.subTest(address=address), self.assertRaises(ValueError):
                stream.camera_url(address)


class FakeResponse(io.BytesIO):
    def __init__(self, body, content_type):
        super().__init__(body)
        self.headers = email.message.Message()
        self.headers["Content-Type"] = content_type


def part(payload, boundary=b"gyeotmal-frame"):
    return (b"--" + boundary + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
            + str(len(payload)).encode() + b"\r\n\r\n" + payload + b"\r\n")


class MjpegParserTest(unittest.TestCase):
    """read_frames() against the firmware's multipart contract (camera_stream.cpp)."""

    content_type = "multipart/x-mixed-replace; boundary=gyeotmal-frame"

    def frames(self, body, content_type=None, limit=10):
        response = FakeResponse(body, content_type or self.content_type)
        out = []
        with patch.object(stream, "decode_jpeg", side_effect=lambda data: data):
            for frame in stream.read_frames(response, threading.Event()):
                out.append(frame)
                if len(out) >= limit:
                    break
        return out

    def test_content_length_framed_parts(self):
        body = part(b"\xff\xd8one\xff\xd9") + part(b"\xff\xd8two\xff\xd9") + b"--gyeotmal-frame--\r\n"
        with self.assertRaises(EOFError):
            self.frames(body)
        self.assertEqual(self.frames(body, limit=2), [b"\xff\xd8one\xff\xd9", b"\xff\xd8two\xff\xd9"])

    def test_wrong_content_type_or_boundary(self):
        with self.assertRaises(ValueError):
            self.frames(part(b"x"), content_type="image/jpeg")
        with self.assertRaises(ValueError):
            self.frames(part(b"x", boundary=b"other"))

    def test_truncated_frame(self):
        body = b"--gyeotmal-frame\r\nContent-Length: 50\r\n\r\nshort"
        with self.assertRaises(EOFError):
            self.frames(body)

    def test_stream_module_does_not_import_pillow(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                "import stream, signs, paths; print('PIL' in sys.modules)")
        result = subprocess.run(
            [sys.executable, "-c", code, str(REPO / "app")],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=True,
        )
        self.assertEqual(result.stdout.strip(), "False")


class SameSignTest(unittest.TestCase):
    same = staticmethod(signs.same_sign)

    def test_identical_english_is_the_same_sign(self):
        self.assertTrue(self.same(("주차금지", "No parking"), ("주차 금지!", "No parking")))
        self.assertTrue(self.same(("", ""), ("", "")))

    def test_korean_whitespace_jitter_is_tolerated(self):
        self.assertTrue(self.same(("주차 금지", "No parking"), ("주차금지", "Parking banned")))
        self.assertTrue(self.same(
            ("학교 교문 앞 주차금지", "No parking"), ("학교교문 앞 주차금지", "No parking here")
        ))

    def test_digits_must_match_exactly(self):
        self.assertFalse(self.same(("시청역 지하철 1번 출구 방향", "a"), ("시청역 지하철 2번 출구 방향", "b")))
        self.assertFalse(self.same(("1번 출구", "Exit 1"), ("2번 출구", "Exit 2")))
        self.assertFalse(self.same(("1,000원", "a"), ("10,000원", "b")))

    def test_different_meaning_is_a_new_sign(self):
        self.assertFalse(self.same(("학교 교문 앞 주차금지", "a"), ("학교 교문 앞 주차가능", "b")))
        self.assertFalse(self.same(("잔디 보호", "Keep off the grass"), ("물놀이 금지", "No swimming")))


class F5DecodeTest(unittest.TestCase):
    chars = ["", "잔", "디", "보", "호", " ", "O", "K", "1", "ㅇ"]
    BLANK, JAN, DI, BO, HO, SPACE, O, K, ONE, IEUNG = range(10)

    def decode(self, steps, ocr_filter):
        indices = [index for index, _ in steps]
        scores = [score for _, score in steps]
        return ctc.decode_tokens(indices, scores, self.chars, ocr_filter)

    def test_threshold_is_float32_rounded_0_65(self):
        self.assertAlmostEqual(ctc.F5_THRESHOLD, 0.65, places=7)
        self.assertLess(ctc.F5_THRESHOLD, 0.65)  # float32(0.65) = 0.64999997615814...

    def test_ctc_collapses_repeats_and_blanks(self):
        steps = [(self.JAN, 0.99), (self.JAN, 0.98), (self.BLANK, 0.9), (self.JAN, 0.97), (self.DI, 0.9)]
        text, confidence = self.decode(steps, "baseline")
        self.assertEqual(text, "잔잔디")
        self.assertAlmostEqual(confidence, (0.99 + 0.97 + 0.9) / 3)

    def test_low_confidence_spurious_space_is_removed(self):
        # '잔디보 호' with a 0.577 space (P3450 sample1) -> '잔디보호' under F5.
        steps = [(self.JAN, 0.99), (self.DI, 0.98), (self.BO, 0.97), (self.SPACE, 0.577), (self.HO, 0.96)]
        self.assertEqual(self.decode(steps, "baseline")[0], "잔디보 호")
        text, confidence = self.decode(steps, "f5")
        self.assertEqual(text, "잔디보호")
        self.assertAlmostEqual(confidence, (0.99 + 0.98 + 0.97 + 0.96) / 4)

    def test_confident_space_is_kept_but_not_scored(self):
        steps = [(self.JAN, 0.99), (self.DI, 0.99), (self.SPACE, 0.936), (self.BO, 0.90), (self.HO, 0.90)]
        text, confidence = self.decode(steps, "f5")
        self.assertEqual(text, "잔디 보호")
        self.assertAlmostEqual(confidence, (0.99 + 0.99 + 0.90 + 0.90) / 4)

    def test_latin_letters_are_dropped_from_mixed_boxes(self):
        steps = [(self.O, 0.99), (self.K, 0.99), (self.SPACE, 0.9), (self.JAN, 0.95), (self.DI, 0.93)]
        self.assertEqual(self.decode(steps, "f5")[0], "잔디")

    def test_pure_english_box_is_rejected(self):
        # English classes absorb the probability, so nothing Hangul survives: no hallucinated 'ㅇ'.
        steps = [(self.O, 0.99), (self.K, 0.98), (self.IEUNG, 0.005), (self.ONE, 0.97)]
        self.assertEqual(self.decode(steps, "f5"), ("", 0.0))
        self.assertEqual(self.decode(steps, "baseline")[0], "OKㅇ1")

    def test_low_probability_hangul_is_filtered(self):
        steps = [(self.JAN, 0.99), (self.DI, 0.64), (self.BO, 0.66)]
        self.assertEqual(self.decode(steps, "f5")[0], "잔보")

    def test_unknown_filter_is_rejected(self):
        with self.assertRaises(ValueError):
            ctc.decode_tokens([1], [0.9], self.chars, "f4")


class PathResolutionTest(unittest.TestCase):
    def test_source_checkout_root(self):
        self.assertEqual(paths.REPO_ROOT, REPO)
        self.assertEqual(paths.DEFAULT_PIPELINE, REPO / "pipeline")
        self.assertTrue((paths.LOGO_DIR / "gyeotmal_logo_transparent.png").is_file())
        self.assertTrue(paths.CHIME_FILE.is_file())
        self.assertTrue((paths.FONT_DIR / "Pretendard-Regular.otf").is_file())

    def test_flat_release_and_fallback_layouts(self):
        with tempfile.TemporaryDirectory() as directory:
            flat = Path(directory) / "orin-reader"
            (flat / "assets").mkdir(parents=True)
            self.assertEqual(paths.find_root(flat), flat)
            nested = Path(directory) / "repo" / "app"
            nested.mkdir(parents=True)
            self.assertEqual(paths.find_root(nested), nested.parent)  # Fallback.
            (nested.parent / "assets").mkdir()
            self.assertEqual(paths.find_root(nested), nested.parent)


class RepositoryStructureTest(unittest.TestCase):
    REQUIRED = (
        "README.md", "README.en.md", "LICENSE", "THIRD_PARTY_LICENSES.md", ".gitignore",
        "app/__init__.py", "app/live_gui.py", "app/reader_ui.py", "app/stream.py",
        "app/inference.py", "app/paths.py", "app/signs.py",
        "pipeline/jetson_nano/client.py", "pipeline/jetson_nano/ocr.py", "pipeline/jetson_nano/ctc.py",
        "pipeline/jetson_nano/translator.py", "pipeline/jetson_nano/run_orin.sh",
        "pipeline/jetson_nano/requirements-orin.txt", "pipeline/jetson_nano/samples/demo.jpg",
        "pipeline/server/translation.py",
        "firmware/platformio.ini", "firmware/GyeotmalCamera/GyeotmalCamera.ino",
        "scripts/install.sh", "scripts/build_release.py", "scripts/download_models.py",
        "assets/fonts/Pretendard-LICENSE.txt", "assets/sounds/chime.wav", "assets/icon.svg",
        "assets/logo/gyeotmal_logo_dark_transparent.png", "assets/logo/gyeotmal_icon.ico",
        "docs/architecture.md", "docs/f5-softmax-filter.md", "docs/benchmarks.md",
        "docs/images/ui-final.png",
    )

    def test_required_files_exist(self):
        missing = [name for name in self.REQUIRED if not (REPO / name).is_file()]
        self.assertEqual(missing, [])

    def test_python_sources_parse_as_python_3_8(self):
        for path in sorted(REPO.rglob("*.py")):
            if ".venv" in path.parts or "models" in path.parts:
                continue
            with self.subTest(path=path.relative_to(REPO)):
                ast.parse(path.read_text(encoding="utf-8"), str(path), feature_version=(3, 8))

    def test_firmware_and_app_agree_on_stream_contract(self):
        server = (REPO / "firmware/GyeotmalCamera/camera_stream.cpp").read_text(encoding="utf-8")
        self.assertIn("config.server_port = 81;", server)
        self.assertIn('route.uri = "/stream";', server)
        self.assertIn("Content-Length", server)
        self.assertTrue(stream.camera_url("192.168.4.1").endswith(":81/stream"))

    def test_client_example_config_is_valid(self):
        config = json.loads((REPO / "pipeline/jetson_nano/client.example.json").read_text("utf-8"))
        self.assertEqual(config["mode"], "standalone")
        self.assertEqual(config["beam_size"], 2)

    def test_release_build_bundles_repo_code_and_external_models(self):
        build_release = load_script("build_release")
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory) / "models"
            with self.assertRaises(FileNotFoundError):
                build_release.collect(models)
            for name in ("detector.onnx", "recognizer.onnx", "profile.json"):
                (models / "nano_ocr").mkdir(parents=True, exist_ok=True)
                (models / "nano_ocr" / name).write_bytes(b"0")
            cache = models / build_release.OPUS_CACHE
            (cache / "refs").mkdir(parents=True)
            (cache / "refs/main").write_text("abc123\n")
            (cache / "snapshots/abc123").mkdir(parents=True)
            for name in build_release.OPUS_FILES:
                (cache / "snapshots/abc123" / name).write_bytes(b"0")
            output = Path(directory) / "orin-reader.tar.gz"
            with patch("sys.stdout", new=io.StringIO()):
                build_release.main(["--models-dir", str(models), "--output", str(output)])
            with tarfile.open(output) as archive:
                members = {member.name: member for member in archive.getmembers()}
        for name in ("live_gui.py", "paths.py", "signs.py", "install.sh", "LICENSE",
                     "assets/logo/gyeotmal_icon.png", "firmware/GyeotmalCamera/wifi_setup.cpp",
                     "pipeline/jetson_nano/ctc.py", "pipeline/models/nano_ocr/recognizer.onnx",
                     "pipeline/models/" + build_release.OPUS_CACHE + "snapshots/abc123/model.safetensors"):
            self.assertIn("orin-reader/" + name, members)
        self.assertEqual(members["orin-reader/install.sh"].mode, 0o755)
        self.assertEqual(members["orin-reader/live_gui.py"].mode, 0o644)
        self.assertEqual({(m.uname, m.gname, m.uid, m.gid) for m in members.values()}, {("", "", 0, 0)})
        self.assertEqual(members["orin-reader/pipeline/jetson_nano/run_orin.sh"].mode, 0o755)

    def test_no_personal_or_machine_specific_strings(self):
        forbidden = re.compile("|".join((
            r"C:\\" + "Users", "/" + "Users/", r"OneDrive\\" + "Desktop", r"\.chart-" + "data-",
        )), re.IGNORECASE)
        suffixes = {".py", ".md", ".sh", ".txt", ".ini", ".json", ".cpp", ".h", ".ino", ".svg", ".orin", ""}
        offenders = []
        for path in REPO.rglob("*"):
            if not path.is_file() or ".git" in path.parts or path.suffix not in suffixes:
                continue
            if forbidden.search(path.read_text(encoding="utf-8", errors="ignore")):
                offenders.append(str(path.relative_to(REPO)))
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
