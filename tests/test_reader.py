"""Desktop GUI regressions for app/live_gui.py.

Needs a graphical display, Tk 8.6+, Pillow >= 9.1, CustomTkinter 5.2.2 and an ``espeak-ng``
executable on PATH (without it the sound switch is built disabled); no models or GPU.
From the repository root::

    python -m unittest tests.test_reader -v
"""

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from app import live_gui  # noqa: E402


def wait_until(condition):
    for _ in range(500):
        if condition():
            return
        threading.Event().wait(0.01)
    raise AssertionError("timed out")


class ReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        address = patch.object(live_gui, "ADDRESS_FILE", Path(directory.name) / "address")
        address.start()
        cls.addClassCleanup(address.stop)
        window = live_gui.create_window()
        cls.app = live_gui.Reader(window, Path(directory.name), "cpu")
        cls.addClassCleanup(cls.app.close)

    def setUp(self):
        self.app.disconnect()
        self.app.speaker.binary = "espeak-ng"
        self.app.sound.set(True)

    def result(self, source, english):
        tag = self.app.session, self.app.generation
        self.app.events.put((tag, (source, english, 250), None))
        self.app.collect()
        self.app.refresh_audio()

    def test_late_translation_after_disconnect_is_discarded(self):
        old = self.app.session, self.app.generation
        self.app.disconnect()
        self.app.events.put((old, ("원문", "stale", 100), None))
        self.app.collect()
        self.assertIsNone(self.app.ui.result)
        self.assertFalse(self.app.speaker.pending)

    def test_repeat_frame_preserves_scroll_and_suppresses_duplicate_speech(self):
        english = "A long translated instruction. " * 70
        self.result("긴 문장", english)
        self.assertEqual(self.app.speaker.pending, english)
        self.app.speaker.pending = ""
        self.app.window.update_idletasks()
        self.app.ui.answer.yview_moveto(1)
        position = self.app.ui.answer.yview()
        self.assertGreater(position[0], 0)
        self.result("긴 문장", english)
        self.assertEqual(self.app.ui.answer.yview(), position)
        self.assertFalse(self.app.speaker.pending)
        self.app.repeat()
        self.assertEqual(self.app.speaker.pending, english)
        self.app.speaker.pending = ""
        self.result("", "")
        self.assertIsNone(self.app.ui.result)
        self.assertFalse(self.app.speaker.pending)
        self.assertEqual(self.app.ui.replay.cget("state"), "disabled")

    def test_cycle_choice_sets_capture_interval_immediately(self):
        app = self.app
        app.camera = live_gui.Camera("http://camera:81/stream")
        frame = Image.new("RGB", (64, 48))
        self.addCleanup(app.ui.set_cycle, 5)

        def captured_at(now, seq):
            app.camera.publish(1, seq, frame, "카메라 연결됨")
            with patch.object(app.window, "after"), patch.object(
                app, "submit"
            ) as submit, patch.object(live_gui.time, "monotonic", return_value=now):
                app.tick()
            return submit.called

        self.assertEqual(app.ui.cycle.get(), 5)
        self.assertTrue(captured_at(100, 1))
        self.assertFalse(captured_at(104.9, 2))
        self.assertTrue(captured_at(105, 3))
        app.ui.cycle_choices.buttons[10].invoke()
        self.assertFalse(captured_at(114.9, 4))
        app.ui.cycle_choices.buttons[1.5].invoke()
        self.assertTrue(captured_at(115, 5))

    def test_new_sign_interrupts_only_in_switch_mode(self):
        app = self.app
        self.addCleanup(app.mode_changed, "switch")
        first, second = ("학교 교문 앞 주차금지", "No parking"), ("잔디 보호", "Keep off the grass")
        for mode, expected in (("switch", second), ("finish", first)):
            app.disconnect()
            app.ui.mode_choices.buttons[mode].invoke()
            self.result(*first)
            app.speaker.pending, app.speaker.process = "", Mock(**{"poll.return_value": None})
            playing = app.speaker.process
            self.result("", "")  # Looking away.
            self.result("학교교문 앞 주차금지", "No parking here")  # OCR jitter.
            self.assertIs(app.speaker.process, playing)
            self.assertEqual(app.ui.result, first)
            self.result(*second)
            self.assertEqual(app.ui.result, expected)
            self.assertEqual(playing.kill.called, mode == "switch")
            self.assertEqual(app.speaker.pending, second[1] if mode == "switch" else "")
            app.speaker.process = None
            app.speaker.pending = ""
            self.result(*second)
            self.assertEqual(app.ui.result, second)
            self.assertEqual(app.speaker.pending, "" if mode == "switch" else second[1])

    def test_chime_precedes_new_signs_but_not_replays(self):
        speaker = self.app.speaker
        for patcher in (
            patch.object(speaker, "windows_shell", None),
            patch.object(speaker, "player", "aplay"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(speaker.stop)

        def played(exit_code=0):
            """Let the current sound end, then report which program plays next."""
            if speaker.process:
                speaker.process.poll.return_value = exit_code
            with patch.object(live_gui.subprocess, "Popen") as popen:
                popen.return_value.poll.return_value = None
                speaker.tick()
            return popen.call_args.args[0][0] if popen.called else None

        self.result("잔디 보호", "Keep off the grass")
        self.assertEqual(played(), "aplay")
        self.assertTrue(speaker.busy)
        self.assertEqual(played(exit_code=1), "espeak-ng")  # A chime failure is not fatal.
        self.assertIsNone(played())
        self.app.repeat()
        self.assertEqual(played(), "espeak-ng")

        self.result("학교 교문 앞 주차금지", "No parking")
        self.assertEqual(played(), "aplay")
        speaker.stop()
        self.assertIsNone(played())
        speaker.say("No parking")
        self.assertEqual(played(), "espeak-ng")

    def test_finish_mode_waits_for_speech_before_capturing(self):
        app = self.app
        self.addCleanup(app.mode_changed, "switch")
        app.camera = live_gui.Camera("http://camera:81/stream")
        seq = 0
        for mode, speaking, captures in (
            ("finish", True, False), ("finish", False, True), ("switch", True, True),
        ):
            seq += 1
            app.camera.publish(1, seq, Image.new("RGB", (64, 48)), "카메라 연결됨")
            app.generation, app.last_run = 1, float("-inf")
            app.mode_changed(mode)
            app.speaker.process = Mock(**{"poll.return_value": None}) if speaking else None
            with patch.object(app.window, "after"), patch.object(app, "submit") as submit:
                app.tick()
            self.assertEqual(submit.called, captures, mode)
        app.speaker.process = None

    def test_read_mode_is_saved_and_follows_sound_switch(self):
        app = self.app
        self.addCleanup(app.mode_changed, "switch")
        app.ui.mode_choices.buttons["finish"].invoke()
        saved = live_gui.ADDRESS_FILE.with_name("read-mode.txt").read_text("utf-8")
        self.assertEqual(saved, "finish")
        app.ui.switch.press()
        app.ui.mode_choices.buttons["switch"].invoke()
        self.assertEqual(app.read_mode, "finish")
        app.ui.switch.press()
        app.ui.mode_choices.buttons["switch"].invoke()
        self.assertEqual(app.read_mode, "switch")

    def test_same_sign_tolerates_spacing_but_not_numbers(self):
        same = live_gui.same_sign
        self.assertTrue(same(("주차 금지", "No parking"), ("주차금지", "Parking banned")))
        self.assertFalse(same(("시청역 지하철 1번 출구 방향", "a"), ("시청역 지하철 2번 출구 방향", "b")))
        self.assertFalse(same(("학교 교문 앞 주차금지", "a"), ("학교 교문 앞 주차가능", "b")))

    def test_sound_switch_toggles_and_respects_disabled(self):
        switch, sound = self.app.ui.switch, self.app.sound
        switch.press()
        self.assertFalse(sound.get())
        switch.set_enabled(False)
        self.addCleanup(switch.set_enabled, True)
        switch.press()
        self.assertFalse(sound.get())

    def test_camera_loss_clears_frame_translation_and_playback(self):
        camera = live_gui.Camera("http://camera:81/stream")
        app = self.app
        app.camera, app.generation, app.drawn = camera, 1, 1
        app.ui.image = Image.new("RGB", (64, 48))
        self.result("학교", "school")
        camera.publish(1, 0, None, "재연결 대기 · timed out")
        with patch.object(app.window, "after"):
            app.tick()
        self.assertEqual(app.ui.camera_state[0], "재연결 중")
        self.assertIsNone(app.ui.result)
        self.assertIsNone(app.ui.image)
        self.assertFalse(app.speaker.pending)

    def test_linux_output_list_and_routing(self):
        speaker = self.app.speaker
        listing = (
            "Sink #0\n\tState: SUSPENDED\n\tName: alsa_output.hdmi\n\tDescription: HDMI Audio\n"
            "Sink #1\n\tName: alsa_output.usb\n\tDescription: USB Speaker\n"
        ).encode()
        with patch.object(speaker, "windows_shell", None), patch.object(
            speaker, "lister", "pactl"
        ), patch.object(live_gui.subprocess, "run") as run:
            run.return_value.stdout = listing
            self.assertEqual(
                speaker.outputs(),
                [("alsa_output.hdmi", "HDMI Audio"), ("alsa_output.usb", "USB Speaker")],
            )
            self.assertEqual(run.call_args.kwargs["env"]["LC_ALL"], "C")

        def env_of_next_sound():
            with patch.object(speaker, "windows_shell", None), patch.object(
                speaker, "player", "paplay"
            ), patch.object(live_gui.subprocess, "Popen") as popen:
                speaker.tick()
            speaker.stop()
            env = popen.call_args.kwargs["env"]
            return env and env.get("PULSE_SINK")

        self.addCleanup(setattr, speaker, "output", "")
        speaker.output = "alsa_output.usb"
        speaker.say("Exit", chime=True)
        self.assertEqual(env_of_next_sound(), "alsa_output.usb")  # The chime too.
        speaker.say("Exit")
        self.assertEqual(env_of_next_sound(), "alsa_output.usb")
        speaker.output = ""
        speaker.say("Exit")
        self.assertIsNone(env_of_next_sound())

    def test_output_choice_is_saved_and_missing_device_is_marked(self):
        app = self.app
        saved = live_gui.ADDRESS_FILE.with_name("audio-output.txt")
        self.addCleanup(lambda: app.output_changed("") if app.speaker.output else None)
        found = [("usb", "USB Speaker"), ("hdmi", "HDMI Audio")]

        def menu(found):
            with patch.object(app.speaker, "outputs", return_value=found):
                app.list_outputs()
                for _ in range(100):
                    if app.found_outputs is not None:
                        break
                    live_gui.time.sleep(0.01)
            with patch.object(app.ui, "open_outputs") as open_outputs:
                app.show_outputs()
            return open_outputs.call_args.args

        labels, selected, any_found, pick = menu(found)
        self.assertEqual(list(labels), ["", "usb", "hdmi"])
        self.assertEqual(selected, "")
        app.speaker.process = playing = Mock(**{"poll.return_value": None})
        pick("usb")
        self.assertTrue(playing.kill.called)  # The old device stops; the next sentence moves.
        self.assertEqual(app.speaker.output, "usb")
        self.assertEqual(saved.read_text("utf-8"), "usb\nUSB Speaker")
        self.assertIn("USB Speaker", app.ui.output.cget("text"))

        labels, selected, any_found, pick = menu([("hdmi", "HDMI Audio")])
        self.assertEqual(selected, "usb")
        self.assertEqual(labels["usb"], "USB Speaker · 연결 안 됨")
        pick("")
        self.assertEqual(app.speaker.output, "")
        self.assertFalse(saved.exists())
        self.assertFalse(menu([])[2])

    def add_sample(self):
        sample = self.app.model_root / live_gui.SAMPLE
        sample.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (640, 480)).save(sample)
        self.addCleanup(sample.unlink)
        self.addCleanup(setattr, self.app, "pipeline", None)

    def test_start_up_warm_up_is_silent_until_a_frame_needs_the_model(self):
        app = self.app
        self.add_sample()
        release, sizes = threading.Event(), []

        class Model:
            def __init__(self, root, device):
                pass

            def run(self, image):
                sizes.append(image.size)
                release.wait(5)

        with patch.object(live_gui, "Pipeline", Model):
            app.warm_up()
            wait_until(lambda: sizes)
        self.assertEqual(sizes, [live_gui.CAMERA_SIZE])
        app.window.update()
        self.assertEqual(app.ui.title.cget("text"), "번역 결과가 여기에 표시돼요")  # Unnoticed.

        app.camera = live_gui.Camera("http://camera:81/stream")
        app.camera.publish(1, 1, Image.new("RGB", (64, 48)), "카메라 연결됨")
        with patch.object(app.window, "after"), patch.object(app, "submit") as submit:
            app.tick()
            self.assertFalse(submit.called)
            self.assertEqual(app.ui.title.cget("text"), "모델을 준비하고 있어요")
            release.set()
            wait_until(lambda: not app.warming)
            app.tick()
        self.assertIs(submit.call_args.args[0], app.ui.image)  # The latest frame, at once.
        self.assertIsInstance(app.pipeline, Model)
        self.assertIsNone(app.ui.result)
        self.assertFalse(app.speaker.pending)

    def test_sample_during_warm_up_runs_right_after_it(self):
        app = self.app
        self.add_sample()
        self.addCleanup(setattr, app, "warming", False)
        app.warming = True
        app.sample()
        self.assertEqual(app.ui.title.cget("text"), "모델을 준비하고 있어요")
        self.assertFalse(app.busy)
        with patch.object(app.window, "after"), patch.object(app, "submit") as submit:
            app.tick()
            self.assertFalse(submit.called)
            app.warming = False
            app.tick()
        self.assertIs(submit.call_args.args[0], app.ui.image)
        self.assertIsNone(app.queued)

        app.warming = True
        app.sample()
        app.disconnect()  # Leaving the sample drops the queued request.
        app.warming = False
        with patch.object(app.window, "after"), patch.object(app, "submit") as submit:
            app.tick()
        self.assertFalse(submit.called)
