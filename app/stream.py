"""Receive the Content-Length framed MJPEG stream from the Gyeotmal ESP32-CAM firmware.

Pillow is imported lazily, only when a frame is decoded, so ``camera_url`` and the
multipart parser stay importable (and testable) with the standard library alone.
"""

import io
import threading
from http.client import HTTPException
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen


def camera_url(address):
    """Normalize a camera IP or URL to the firmware's MJPEG endpoint.

    ``192.168.4.1`` -> ``http://192.168.4.1:81/stream``. An explicit port or path is kept.
    Raises ValueError for other schemes, missing hosts, credentials or whitespace.
    """
    value = address.strip()
    parsed = urlsplit(value if "://" in value else "http://" + value)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or any(c.isspace() for c in value)):
        raise ValueError("카메라 IP 또는 전체 스트림 주소를 입력하세요.")
    port = parsed.port  # validates the port
    host = parsed.netloc
    if parsed.path in ("", "/") and port is None:
        host += ":81"
    return urlunsplit((parsed.scheme, host, parsed.path.rstrip("/") or "/stream", parsed.query, ""))


def read_frames(response, stop):
    if response.headers.get_content_type() != "multipart/x-mixed-replace":
        raise ValueError("MJPEG 스트림 주소를 확인하세요 (기본 포트 81, 경로 /stream).")
    boundary = response.headers.get_boundary()
    if not boundary:
        raise ValueError("영상 스트림에 프레임 구분자가 없습니다.")
    delimiter = b"--" + boundary.encode("ascii")
    while not stop.is_set():
        line = response.readline(512)
        if line in (b"\r\n", b"\n"):
            continue
        if not line or line.strip() == delimiter + b"--":
            raise EOFError("카메라가 스트림을 종료했습니다.")
        if line.strip() != delimiter:
            raise ValueError("영상 프레임 경계를 읽을 수 없습니다.")
        size = 0
        for _ in range(20):
            line = response.readline(1024)
            if line in (b"\r\n", b"\n"):
                break
            if not line.endswith(b"\n"):
                raise ValueError("영상 헤더가 끊겼습니다.")
            name, _, value = line.partition(b":")
            if name.lower() == b"content-length":
                size = int(value)
        else:
            raise ValueError("영상 헤더가 너무 깁니다.")
        if not 0 < size <= 4 * 1024 * 1024:
            raise ValueError("프레임 크기를 확인할 수 없습니다.")
        data = response.read(size)
        if len(data) != size:
            raise EOFError("프레임 수신 중 연결이 끊겼습니다.")
        yield decode_jpeg(data)


def decode_jpeg(data):
    from PIL import Image

    with Image.open(io.BytesIO(data), formats=("JPEG",)) as frame:
        return frame.convert("RGB")


class Camera:
    """Publish just the latest image. A new connection gets a new generation."""

    def __init__(self, url):
        self.url = url
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.state = (0, 0, None, "카메라 연결 중…")

    def snapshot(self):
        with self.lock:
            return self.state

    def publish(self, generation, sequence, image, status):
        with self.lock:
            self.state = generation, sequence, image, status

    def run(self):
        from PIL import Image

        generation = 0
        while not self.stop.is_set():
            generation += 1
            try:
                with urlopen(self.url, timeout=4) as response:
                    for n, image in enumerate(read_frames(response, self.stop), 1):
                        if self.stop.is_set():
                            return
                        self.publish(generation, n, image, "카메라 연결됨")
            except (OSError, EOFError, HTTPException, ValueError, Image.DecompressionBombError) as exc:
                self.publish(generation, 0, None, f"재연결 대기 · {exc}")
            if self.stop.wait(1.5):
                return
