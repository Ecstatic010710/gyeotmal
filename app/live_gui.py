"""곁말 desktop reader: ESP32-CAM frames -> Korean OCR -> English text and speech.

Run from a source checkout with ``python app/live_gui.py`` or ``python -m app.live_gui``,
or from a flat release archive with ``python live_gui.py``.
"""

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from queue import Empty, Queue

from PIL import Image

if __package__:
    from .inference import Pipeline
    from .paths import CHIME_FILE, DEFAULT_PIPELINE
    from .reader_ui import DEFAULT_READ_MODE, READ_MODES, ReaderUI, create_window
    from .signs import same_sign
    from .stream import Camera, camera_url
else:  # Run as a script: the app folder is on sys.path.
    from inference import Pipeline
    from paths import CHIME_FILE, DEFAULT_PIPELINE
    from reader_ui import DEFAULT_READ_MODE, READ_MODES, ReaderUI, create_window
    from signs import same_sign
    from stream import Camera, camera_url

if os.name == "nt":
    import winsound

ADDRESS_FILE = Path.home() / ".config/orin-reader/camera.txt"
DEFAULT_OUTPUT = "기본 스피커 (시스템 설정)"
CHIME_SECONDS = 0.6  # The 0.5 s chime and a short pause.
SAMPLE = "jetson_nano/samples/demo.jpg"  # Inside the pipeline folder.
CAMERA_SIZE = (800, 600)  # SVGA, the ESP32-CAM firmware's frame size with PSRAM.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Speaker:
    def __init__(self):
        self.windows_shell = None
        if os.name == "nt":
            shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            if shell.is_file():
                self.windows_shell = str(shell)
        self.binary = self.windows_shell or shutil.which("espeak-ng")
        self.player = shutil.which("paplay") or shutil.which("aplay")
        self.lister = shutil.which("pactl")
        self.output = ""  # Playback device id; empty follows the system default.
        self.process = None
        self.pending = ""
        self.chime = self.chiming = False

    def outputs(self):
        """List (id, name) playback devices. Blocks for about a second on Windows."""
        if self.windows_shell:
            command = """
[Console]::OutputEncoding = [Text.Encoding]::UTF8
(New-Object -ComObject SAPI.SpVoice).GetAudioOutputs() | ForEach-Object {
    $_.Id + "`t" + $_.GetDescription()
}
"""
            args = [self.windows_shell, "-NoProfile", "-NonInteractive", "-Command", command]
        elif self.lister:
            args = [self.lister, "list", "sinks"]
        else:
            return []
        try:
            done = subprocess.run(
                args,
                capture_output=True,
                timeout=10,
                env={**os.environ, "LC_ALL": "C"},  # pactl translates its field names.
                creationflags=NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        found = []
        for line in done.stdout.decode("utf-8", "replace").splitlines():
            if self.windows_shell:
                device, _, name = line.partition("\t")
                if device and name:
                    found.append((device, name.strip()))
            elif line.strip().startswith("Name: "):
                found.append([line.split(": ", 1)[1].strip()] * 2)
            elif line.strip().startswith("Description: ") and found:
                found[-1][1] = line.split(": ", 1)[1].strip()
        return [tuple(item) for item in found]

    def say(self, text, chime=False):
        self.pending, self.chime = text, chime

    @property
    def busy(self):
        return bool(self.process or self.pending)

    def tick(self):
        if self.process:
            code = self.process.poll()
            if code is None:
                return
            self.process = None
            chiming, self.chiming = self.chiming, False
            if code and not chiming:  # A missing chime must not silence the translation.
                raise OSError("영어 음성과 오디오 출력 장치를 확인하세요.")
        if self.pending:
            chime, self.chime = self.chime, False
            # PulseAudio and PipeWire route espeak-ng, paplay and ALSA's pulse device by this.
            env = {**os.environ, "PULSE_SINK": self.output} if self.output else None
            if chime and not self.windows_shell and self.player:
                self.process = subprocess.Popen([self.player, str(CHIME_FILE)], env=env)
                self.chiming = True
                return  # The pending text follows once the chime ends.
            text, self.pending = self.pending, ""
            if self.windows_shell and self.binary == self.windows_shell:
                # Pass OCR text as data. SAPI flag 16 forces literal text even for XML-like input.
                # The voice takes over half a second to load, so the chime plays meanwhile.
                speak_at = time.time()
                if chime and not self.output:  # winsound only reaches the default device.
                    try:
                        winsound.PlaySound(
                            str(CHIME_FILE),
                            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                        )
                        speak_at += CHIME_SECONDS
                    except RuntimeError:
                        pass
                command = """
$ErrorActionPreference = 'Stop'
$voice = New-Object -ComObject SAPI.SpVoice
$english = $voice.GetVoices() | Where-Object {
    $language = ($_.GetAttribute('Language') -split ';')[0]
    ([Convert]::ToInt32($language, 16) -band 1023) -eq 9
} | Select-Object -First 1
if (-not $english) { throw 'No English desktop voice installed.' }
$voice.Voice = $english
if ($env:GYEOTMAL_AUDIO_OUTPUT) {
    $output = $voice.GetAudioOutputs() | Where-Object { $_.Id -eq $env:GYEOTMAL_AUDIO_OUTPUT }
    if (-not $output) { throw 'The selected audio output is not connected.' }
    $voice.AudioOutput = $output | Select-Object -First 1
}
if ($env:GYEOTMAL_CHIME_FILE) {
    try {  # A missing chime must not silence the translation.
        $chime = New-Object -ComObject SAPI.SpFileStream
        $chime.Open($env:GYEOTMAL_CHIME_FILE)
        [void]$voice.SpeakStream($chime)
        $chime.Close()
    } catch {}
}
$wait = [long]$env:GYEOTMAL_SPEAK_AT_MS - [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
if ($wait -gt 0) { Start-Sleep -Milliseconds ([Math]::Min($wait, 1000)) }
[void]$voice.Speak($env:GYEOTMAL_SPEECH_TEXT, 16)
"""
                self.process = subprocess.Popen(
                    [self.binary, "-NoProfile", "-NonInteractive", "-Command", command],
                    env={
                        **os.environ,
                        "GYEOTMAL_SPEECH_TEXT": text,
                        "GYEOTMAL_SPEAK_AT_MS": str(int(speak_at * 1000)),
                        "GYEOTMAL_AUDIO_OUTPUT": self.output,
                        "GYEOTMAL_CHIME_FILE": str(CHIME_FILE) if chime and self.output else "",
                    },
                    creationflags=NO_WINDOW,
                )
            else:
                self.process = subprocess.Popen(
                    [self.binary, "-v", "en-us", "-s", "155", "--", text], env=env
                )

    def stop(self):
        self.pending = ""
        self.chime = self.chiming = False
        if self.process:
            if self.windows_shell:
                winsound.PlaySound(None, 0)  # Also silence a chime that is still ringing.
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            self.process = None


class Reader:
    def __init__(self, window, model_root, device):
        self.window, self.model_root, self.device = window, model_root, device
        self.camera = self.pipeline = None
        self.events = Queue()
        self.session = self.generation = self.drawn = self.submitted = 0
        self.busy = self.model_error = False
        self.warming = self.loading_shown = False
        self.queued = None  # (session, image) asked for while the warm-up holds the model.
        self.last_run = float("-inf")
        self.source = self.english = self.status = self.audio_error = ""
        self.last_spoken = "", ""
        self.found_outputs = None  # Set by the device listing thread.
        self.listing = False
        self.speaker = Speaker()
        self.sound = tk.BooleanVar(value=bool(self.speaker.binary))
        try:
            address = ADDRESS_FILE.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            address = ""
        try:
            self.read_mode = ADDRESS_FILE.with_name("read-mode.txt").read_text("utf-8").strip()
        except (OSError, UnicodeError):
            self.read_mode = ""
        if self.read_mode not in READ_MODES:
            self.read_mode = DEFAULT_READ_MODE
        try:
            saved = ADDRESS_FILE.with_name("audio-output.txt").read_text("utf-8").split("\n")
        except (OSError, UnicodeError):
            saved = []
        if len(saved) >= 2 and saved[0]:
            self.speaker.output, self.output_name = saved[0], saved[1]
        else:
            self.output_name = ""
        self.ui = ReaderUI(
            window,
            address,
            self.sound,
            self.read_mode,
            self.toggle,
            self.sample,
            self.audio_changed,
            self.repeat,
            self.mode_changed,
            self.list_outputs,
        )
        self.ui.set_output(self.output_name)
        if not self.speaker.binary:
            self.ui.output.configure(state="disabled")
            self.ui.switch.set_enabled(False)
            self.ui.sound_label.configure(text="음성 엔진 없음 · eSpeak NG")
        self.disconnect()
        self.warm_up()
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.after(75, self.tick)

    def warm_up(self):
        """Load the model and translate the bundled sample once while the user is still
        connecting, so the first camera frame skips CUDA start-up. Nothing is shown unless
        a frame or the sample needs the model before this ends."""
        sample = self.model_root / SAMPLE
        if not sample.is_file():
            return
        self.warming = True

        def work():
            started = time.monotonic()
            try:
                with Image.open(sample) as image:
                    # cuDNN tunes kernels per input shape, so warm up at the camera's frame size.
                    image = image.convert("RGB").resize(CAMERA_SIZE)
                self.pipeline = Pipeline(self.model_root, self.device)
                loaded = time.monotonic()
                self.pipeline.run(image)
            except Exception as exc:  # noqa: BLE001 - a real request retries and reports it.
                print(f"[gyeotmal] warm-up failed: {exc}", file=sys.stderr, flush=True)
            else:
                print(
                    f"[gyeotmal] model loaded in {loaded - started:.1f} s, "
                    f"warm-up run {time.monotonic() - loaded:.1f} s",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                self.warming = False

        threading.Thread(target=work, daemon=True).start()

    def show_loading(self):
        if not self.loading_shown:
            self.loading_shown = True
            self.ui.show_message(
                "모델을 준비하고 있어요", "처음 한 번만 잠시 기다려 주세요.", loading=True
            )

    def audio_changed(self):
        self.audio_error = ""
        if not self.sound.get():
            self.speaker.stop()
        self.refresh_audio()

    def mode_changed(self, mode):
        self.read_mode = mode
        self.ui.mode_choices.set(mode)
        try:
            ADDRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
            ADDRESS_FILE.with_name("read-mode.txt").write_text(mode, encoding="utf-8")
        except OSError:
            pass

    def list_outputs(self):
        """Open the device menu once a fresh list arrives, so newly plugged speakers appear."""
        if self.listing:
            return
        self.listing = True
        self.ui.set_output("찾는 중…")

        def work():
            self.found_outputs = self.speaker.outputs()

        threading.Thread(target=work, daemon=True).start()

    def show_outputs(self):
        found, self.found_outputs, self.listing = self.found_outputs, None, False
        self.ui.set_output(self.output_name)
        self.output_names = {"": DEFAULT_OUTPUT, **dict(found)}
        labels = dict(self.output_names)
        if self.speaker.output not in labels:
            self.output_names[self.speaker.output] = self.output_name
            labels[self.speaker.output] = f"{self.output_name} · 연결 안 됨"
        self.ui.open_outputs(labels, self.speaker.output, bool(found), self.output_changed)

    def output_changed(self, device):
        if device == self.speaker.output:
            return
        self.speaker.stop()  # Continue on the chosen device from the next sentence.
        name = self.output_names[device] if device else ""
        self.speaker.output, self.output_name = device, name
        self.audio_error = ""
        self.ui.set_output(name)
        self.refresh_audio()
        try:
            file = ADDRESS_FILE.with_name("audio-output.txt")
            if device:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(f"{device}\n{name}", encoding="utf-8")
            else:
                file.unlink(missing_ok=True)
        except OSError:
            pass

    def reading_through(self):
        """The current speech must finish before another sign is taken."""
        return self.speaker.busy and not (self.sound.get() and self.read_mode == "switch")

    def repeat(self):
        self.audio_error = ""
        if self.speaker.busy:
            self.speaker.stop()
        elif self.english and self.speaker.binary:
            self.speaker.say(self.english)
            self.last_spoken = self.source, self.english
        self.refresh_audio()

    def refresh_audio(self):
        self.ui.audio(
            bool(self.english and self.speaker.binary),
            bool(self.speaker.process),
            self.audio_error or self.status,
        )

    def clear_scene(self):
        self.speaker.stop()
        self.source = self.english = self.status = self.audio_error = ""
        self.last_spoken = "", ""
        self.ui.image = None
        self.ui.draw()
        self.drawn = self.submitted = 0
        self.loading_shown = False

    def disconnect(self):
        self.session += 1
        if self.camera:
            self.camera.stop.set()
        self.camera = None
        self.generation = 0
        self.model_error = False
        self.last_run = float("-inf")
        self.clear_scene()
        self.ui.set_connected(False)
        self.ui.camera_info("연결 대기", "ESP32-CAM · Wi-Fi")
        self.ui.show_message(
            "번역 결과가 여기에 표시돼요", "카메라를 연결하거나 ‘샘플로 확인’을 눌러 주세요."
        )
        self.refresh_audio()

    def toggle(self):
        if self.camera:
            self.disconnect()
            return
        try:
            url = camera_url(self.ui.entry.get())
        except ValueError as exc:
            self.status = str(exc)
            self.refresh_audio()
            self.ui.entry.focus_set()
            return
        self.disconnect()
        self.camera = Camera(url)
        self.ui.set_connected(True)
        self.ui.camera_info("연결 중", url)
        self.ui.show_message("영상을 기다리고 있어요", "카메라가 연결되면 자동으로 번역해요.")
        threading.Thread(target=self.camera.run, daemon=True).start()
        try:
            ADDRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
            ADDRESS_FILE.write_text(url, encoding="utf-8")
        except OSError:
            pass

    def sample(self):
        if self.busy:
            self.status = "진행 중인 분석이 끝나면 다시 선택해 주세요."
            self.refresh_audio()
            return
        self.disconnect()
        try:
            with Image.open(self.model_root / SAMPLE) as image:
                self.ui.image = image.convert("RGB")
        except OSError as exc:
            self.ui.show_message("샘플 사진을 열 수 없어요", str(exc))
            return
        self.ui.draw()
        self.ui.camera_info("샘플 사진", "샘플 사진 · demo.jpg")
        self.submit(self.ui.image)

    def submit(self, image):
        if self.warming:  # Runs as soon as the start-up warm-up releases the model.
            self.queued = self.session, image
            self.show_loading()
            return
        self.busy = True
        tag = self.session, self.generation
        if self.pipeline is None:
            self.show_loading()
        elif not self.submitted or (not self.english and not self.status):
            self.ui.show_message(
                "한국어를 읽고 있어요", "인식한 글자를 영어로 번역해요.", loading=True
            )

        def work():
            try:
                if self.pipeline is None:
                    self.pipeline = Pipeline(self.model_root, self.device)
                result = self.pipeline.run(image)
            except Exception as exc:  # noqa: BLE001 - report backend failures to the GUI thread.
                self.events.put((tag, None, str(exc)))
            else:
                self.events.put((tag, result, None))

        threading.Thread(target=work, daemon=True).start()

    def collect(self):
        try:
            tag, result, error = self.events.get_nowait()
        except Empty:
            return
        self.busy = False
        if tag != (self.session, self.generation) or (self.camera and not self.drawn):
            return
        if error is not None:
            self.model_error = self.pipeline is None
            self.source = self.english = ""
            self.last_spoken = "", ""
            self.speaker.stop()
            self.status = "모델 환경을 확인한 뒤 다시 시도해 주세요."
            self.ui.show_message("분석할 수 없어요", error)
            return
        source, english, ms = result
        same = same_sign(self.last_spoken, (source, english))
        if self.speaker.busy and (not english or same or self.reading_through()):
            return  # Keep the sentence being read, and its text, on screen.
        self.source, self.english = source, english
        self.status = f"번역 완료 · 처리 시간 {ms / 1000:.2f}초"
        if english:
            self.ui.show_result(source, english)
            if self.sound.get() and not same:
                self.speaker.stop()
                self.speaker.say(english, chime=True)
                self.last_spoken = source, english
        else:
            self.last_spoken = "", ""
            self.status = f"인식 완료 · 처리 시간 {ms / 1000:.2f}초"
            self.ui.show_message(
                "한국어 글자를 찾지 못했어요", "글자가 화면 가운데 크게 보이도록 맞춰 주세요."
            )

    def tick(self):
        frame = None
        if self.camera:
            generation, seq, frame, status = self.camera.snapshot()
            if generation != self.generation or (frame is None and self.drawn):
                self.generation = generation
                self.clear_scene()
                if frame is None:
                    self.ui.camera_info("재연결 중", self.camera.url)
                    self.ui.show_message(
                        "연결을 기다리고 있어요", "같은 주소로 다시 연결하고 있어요."
                    )
                    self.status = status.partition(" · ")[2]
            if frame is not None and seq != self.drawn:
                self.ui.image, self.drawn = frame, seq
                self.ui.camera_info("연결됨", self.camera.url)
                self.ui.draw()
        self.collect()
        if self.found_outputs is not None:
            self.show_outputs()
        if self.warming:
            if frame is not None:
                self.show_loading()  # Only now does the user wait for the model.
        elif self.queued:
            (session, image), self.queued = self.queued, None
            if session == self.session:
                self.submit(image)
        if (
            frame is not None
            and not self.warming
            and not self.busy
            and not self.model_error
            and not self.reading_through()
            and self.drawn != self.submitted
            and time.monotonic() >= self.last_run + self.ui.cycle.get()
        ):
            self.submitted = self.drawn
            self.last_run = time.monotonic()
            self.submit(frame)
        try:
            self.speaker.tick()
        except OSError as exc:
            self.sound.set(False)
            self.speaker.stop()
            self.audio_error = f"음성 출력 실패 · {exc}"
        self.refresh_audio()
        self.window.after(75, self.tick)

    def close(self):
        if self.camera:
            self.camera.stop.set()
        self.speaker.stop()
        self.window.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description="곁말 desktop reader")
    parser.add_argument(
        "--pipeline",
        type=Path,
        default=DEFAULT_PIPELINE,
        help="folder with jetson_nano/, server/ and models/ (default: %(default)s)",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    window = create_window()
    Reader(window, args.pipeline, args.device)
    window.mainloop()


if __name__ == "__main__":
    main()
