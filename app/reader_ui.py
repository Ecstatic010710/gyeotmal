"""Desktop presentation for the Orin reader."""

import sys
import tkinter as tk
import tkinter.font as tkfont

import customtkinter as ctk
from PIL import Image, ImageTk

if __package__:
    from .paths import FONT_DIR, LOGO_DIR
else:  # Run as a script: the app folder is on sys.path.
    from paths import FONT_DIR, LOGO_DIR

BLUE, BLUE_INK, PALE = "#3182F6", "#1B64DA", "#E8F3FF"
INK, SUB, LINE, PAPER = "#191F28", "#586575", "#E5E8EB", "#F2F4F6"
WHITE = "#FFFFFF"
CYCLES = (1.5, 3, 5, 10)  # seconds between translations
DEFAULT_CYCLE = 5
# What a newly seen sign does while the previous translation is still being read.
READ_MODES = {"switch": "바로 전환", "finish": "끝까지 듣기"}
DEFAULT_READ_MODE = "switch"


def create_window():
    ctk.set_appearance_mode("light")
    if sys.platform == "win32":
        # Private to this process. Linux desktop installation uses fontconfig.
        from ctypes import windll

        windll.shell32.SetCurrentProcessExplicitAppUserModelID("Gyeotmal.Reader")
        for face in ("Regular", "Bold"):
            file = FONT_DIR / f"Pretendard-{face}.otf"
            if not windll.gdi32.AddFontResourceExW(str(file), 0x10, None):
                raise RuntimeError(f"글꼴을 열 수 없습니다: {file}")
    return ctk.CTk()


def font(size, bold=False):
    return ("Pretendard", size, "bold" if bold else "normal")


def label(parent, text, size=14, color=INK, bold=False, **kwargs):
    return ctk.CTkLabel(
        parent, text=text, font=font(size, bold), text_color=color, height=size + 6, **kwargs
    )


class Toggle(ctk.CTkFrame):
    """Pill switch. CTkSwitch's full-height white knob disappears on a white card."""

    def __init__(self, parent, variable, command):
        super().__init__(parent, width=42, height=24, corner_radius=12)
        self.variable, self.command, self.enabled = variable, command, True
        self.knob = ctk.CTkFrame(self, width=16, height=16, corner_radius=8, fg_color=WHITE)
        for widget in (self, self.knob):
            widget.bind("<Button-1>", lambda _: self.press())
        variable.trace_add("write", lambda *_: self.paint())
        self.paint()

    def paint(self):
        active = self.variable.get()
        track = BLUE if active and self.enabled else "#C4CAD1"
        self.configure(fg_color=track)
        self.knob.configure(bg_color=track)
        self.knob.place(x=22 if active else 4, y=4)

    def press(self):
        if self.enabled:
            self.variable.set(not self.variable.get())
            self.command()

    def set_enabled(self, enabled):
        self.enabled = enabled
        self.paint()


class Segments(ctk.CTkFrame):
    """Pill buttons that pick one value."""

    def __init__(self, parent, choices, width, command):
        super().__init__(parent, fg_color=PAPER, corner_radius=10)
        self.value, self.enabled, self.buttons = None, True, {}
        for column, (value, text) in enumerate(choices.items()):
            choice = ctk.CTkButton(
                self,
                text=text,
                width=width,
                height=28,
                corner_radius=8,
                font=font(13, True),
                command=lambda value=value: command(value),
            )
            choice.grid(row=0, column=column, padx=2, pady=2)
            self.buttons[value] = choice

    def set(self, value):
        self.value = value
        self.paint()

    def set_enabled(self, enabled):
        self.enabled = enabled
        self.paint()

    def paint(self):
        for value, choice in self.buttons.items():
            chosen = value == self.value
            active = BLUE if self.enabled else "#C4CAD1"
            choice.configure(
                state="normal" if self.enabled else "disabled",
                fg_color=active if chosen else PAPER,
                text_color=WHITE if chosen else SUB,
                text_color_disabled=WHITE if chosen else "#A3ABB5",
                hover_color=BLUE_INK if chosen else LINE,
            )


class ReaderUI:
    def __init__(
        self,
        window,
        address,
        sound,
        read_mode,
        on_connect,
        on_sample,
        on_audio,
        on_replay,
        on_mode,
        on_output,
    ):
        window.title("곁말")
        window.geometry("990x605")
        window.minsize(740, 500)
        window.configure(fg_color=PAPER)
        self.image = self.photo = None
        self.result = None
        self.play_state = None
        self.camera_state = None
        if sys.platform == "win32":
            window.iconbitmap(str(LOGO_DIR / "gyeotmal_icon.ico"))
        else:
            with Image.open(LOGO_DIR / "gyeotmal_icon.png") as icon:
                self.icon = ImageTk.PhotoImage(icon, master=window)
            window.iconphoto(True, self.icon)
        window.grid_columnconfigure(0, weight=1)
        window.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(window, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=20, pady=(6, 4))
        bar.grid_columnconfigure(1, weight=1)
        with Image.open(LOGO_DIR / "gyeotmal_logo_transparent.png") as logo:
            header = logo.crop(logo.getbbox())
        height = 60
        size = (round(header.width * height / header.height), height)
        ctk.CTkLabel(bar, text="", image=ctk.CTkImage(header, size=size)).grid(
            row=0, column=0, sticky="w"
        )
        # Speaker choice sits beside the camera address: both are where the reader's I/O goes.
        self.output = ctk.CTkButton(
            bar,
            width=190,
            height=38,
            corner_radius=11,
            font=font(14),
            anchor="w",
            fg_color=WHITE,
            hover_color=PAPER,
            border_color=LINE,
            border_width=1,
            text_color=INK,
            text_color_disabled=SUB,
            command=on_output,
        )
        self.output.grid(row=0, column=2, padx=(4, 0))
        self.output_menu = tk.Menu(
            window,
            tearoff=0,
            font=("Pretendard", -14),
            bg=WHITE,
            fg=INK,
            activebackground=PALE,
            activeforeground=BLUE_INK,
            disabledforeground=SUB,
            selectcolor=BLUE,
            relief="flat",
            bd=1,
        )
        self.output_choice = tk.StringVar(window)
        self.entry = ctk.CTkEntry(
            bar,
            width=170,
            height=38,
            font=font(14),
            border_color=LINE,
            border_width=1,
            corner_radius=11,
            fg_color=WHITE,
            placeholder_text="카메라 IP 주소 또는 URL",
        )
        if address:
            self.entry.insert(0, address)
        self.entry.grid(row=0, column=3, padx=6)
        self.entry.bind("<Return>", lambda _: on_connect())
        button = {"height": 38, "corner_radius": 11, "font": font(14, True)}
        self.connect = ctk.CTkButton(
            bar,
            text="연결",
            width=83,
            fg_color=BLUE,
            hover_color=BLUE_INK,
            text_color=WHITE,
            command=on_connect,
            **button,
        )
        self.connect.grid(row=0, column=4)
        self.sample = ctk.CTkButton(
            bar,
            text="샘플로 확인",
            width=97,
            fg_color=PALE,
            hover_color="#D7E9FF",
            text_color=BLUE_INK,
            command=on_sample,
            **button,
        )
        self.sample.grid(row=0, column=5, padx=(6, 0))
        panels = ctk.CTkFrame(window, fg_color="transparent")
        panels.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))
        panels.grid_rowconfigure(0, weight=1)
        panels.grid_columnconfigure(0, weight=108, uniform="card")
        panels.grid_columnconfigure(1, weight=100, uniform="card")
        cam = ctk.CTkFrame(panels, fg_color=WHITE, corner_radius=20)
        cam.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        right = ctk.CTkFrame(panels, fg_color=WHITE, corner_radius=20)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        for panel in (cam, right):
            panel.grid_columnconfigure(0, weight=1)
            panel.grid_rowconfigure(1, weight=1)
        camhead = self.heading(cam, "카메라 화면")
        self.badge = label(camhead, "", 13, bold=True, corner_radius=12, padx=10)
        self.badge.pack(side="right")
        surface = ctk.CTkFrame(cam, fg_color=PAPER, corner_radius=14)
        surface.grid(row=1, column=0, sticky="nsew", padx=16)
        self.preview = tk.Label(surface, bg=PAPER, fg=SUB, bd=0, font=("Pretendard", -16, "bold"))
        self.preview.place(
            relx=0.5, rely=0.5, anchor="center", relwidth=1, relheight=1, width=-12, height=-12
        )
        self.preview.bind("<Configure>", lambda _: self.draw())
        self.meta = label(cam, "", 13, SUB, anchor="w", wraplength=290, justify="left")
        self.meta.grid(row=2, column=0, sticky="ew", padx=18, pady=(10, 15))
        head = self.heading(right, "번역 결과")
        label(head, "한국어  →  영어", 13, SUB).pack(side="right")

        self.body = ctk.CTkFrame(right, fg_color=WHITE)
        self.body.grid(row=1, column=0, sticky="nsew", padx=18)
        self.body.grid_columnconfigure(0, weight=1)
        self.body.grid_rowconfigure(0, weight=1)
        self.result_panel = ctk.CTkFrame(self.body, fg_color=WHITE)
        self.result_panel.grid_columnconfigure(0, weight=1)
        self.result_panel.grid_rowconfigure(1, weight=1)
        self.result_panel.grid_rowconfigure(4, weight=4)
        label(self.result_panel, "인식한 원문", 13, SUB).grid(row=0, column=0, sticky="w")
        self.source = self.textbox(1, 17)
        ctk.CTkFrame(self.result_panel, height=1, fg_color=LINE).grid(
            row=2, column=0, sticky="ew", pady=10
        )
        label(self.result_panel, "영어 번역", 13, BLUE_INK, True).grid(row=3, column=0, sticky="w")
        self.answer = self.textbox(4, 33)
        self.message = ctk.CTkFrame(self.body, fg_color=WHITE)
        self.message.grid(row=0, column=0)
        self.indicator = ctk.CTkProgressBar(
            self.message,
            width=90,
            height=4,
            mode="indeterminate",
            fg_color=PALE,
            progress_color=BLUE,
        )
        self.title = label(self.message, "", 18, INK, True, wraplength=260)
        self.title.grid(row=1, column=0)
        self.hint = label(self.message, "", 14, SUB, wraplength=260)
        self.hint.grid(row=2, column=0, pady=(4, 0))
        self.status = label(right, "", 13, SUB, anchor="w", wraplength=270, justify="left")
        self.status.grid(row=2, column=0, sticky="ew", padx=18, pady=(6, 4))
        ctk.CTkFrame(right, height=1, fg_color=LINE).grid(row=3, column=0, sticky="ew", padx=18)
        timing = ctk.CTkFrame(right, fg_color=WHITE)
        timing.grid(row=4, column=0, sticky="ew", padx=18, pady=(10, 8))
        label(timing, "번역 주기", 14, SUB).pack(side="left")
        self.cycle = tk.DoubleVar(window)
        self.cycle_choices = Segments(
            timing, {seconds: f"{seconds:g}초" for seconds in CYCLES}, 50, self.set_cycle
        )
        self.cycle_choices.pack(side="right")
        self.set_cycle(DEFAULT_CYCLE)
        controls = ctk.CTkFrame(right, fg_color=WHITE)
        controls.grid(row=5, column=0, sticky="ew", padx=18, pady=(2, 16))
        self.sound_label = label(controls, "번역되면 자동으로 읽기", 14, SUB)
        self.sound_label.pack(side="top", anchor="w", pady=(2, 14))
        self.switch = Toggle(controls, sound, on_audio)
        self.switch.place(relx=1, y=0, anchor="ne")
        reading = ctk.CTkFrame(controls, fg_color=WHITE)
        reading.pack(fill="x", pady=(0, 14))
        label(reading, "새 표지판을 보면", 14, SUB).pack(side="left")
        self.mode_choices = Segments(reading, READ_MODES, 84, on_mode)
        self.mode_choices.pack(side="right")
        self.mode_choices.set(read_mode)
        sound.trace_add("write", lambda *_: self.mode_choices.set_enabled(sound.get()))
        self.mode_choices.set_enabled(sound.get())
        self.replay = ctk.CTkButton(
            controls,
            text="다시 듣기",
            height=44,
            corner_radius=13,
            font=font(16, True),
            command=on_replay,
            hover_color=BLUE_INK,
        )
        self.replay.pack(fill="x")
        self.replay.bind("<Return>", lambda _: self.replay.invoke())

    def heading(self, parent, title):
        header = ctk.CTkFrame(parent, fg_color=WHITE)
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(17, 12))
        label(header, title, 18, bold=True).pack(side="left")
        return header

    def textbox(self, row, size):
        box = ctk.CTkTextbox(
            self.result_panel,
            width=1,
            height=16,
            fg_color=WHITE,
            corner_radius=0,
            text_color=INK,
            font=font(size, True),
            wrap="word",
            state="disabled",
            border_spacing=0,
        )
        box.grid(row=row, column=0, sticky="nsew", pady=(4, 0))
        return box

    def set_cycle(self, seconds):
        self.cycle.set(seconds)
        self.cycle_choices.set(seconds)

    def set_output(self, name):
        """Show the speaker in the button, shortened to fit, with the arrow at the right edge."""
        text = f"스피커 · {name or '시스템 기본'}"
        measure = tkfont.Font(family="Pretendard", size=-14).measure
        room = self.output.cget("width") - 30 - measure("  ▾")
        if measure(text) > room:
            while text and measure(text + "…") > room:
                text = text[:-1]
            text = text.rstrip() + "…"
        gap = max(2, round((room - measure(text)) / measure(" ")) + 2)
        self.output.configure(text=text + " " * gap + "▾")

    def open_outputs(self, labels, selected, found, on_pick):
        """labels maps device id to menu text; the empty id is the system default."""
        menu = self.output_menu
        menu.delete(0, "end")
        self.output_choice.set(selected or "default")  # Tk menus cannot mark an empty value.
        for device, text in labels.items():
            menu.add_radiobutton(
                label=text,
                value=device or "default",
                variable=self.output_choice,
                command=lambda device=device: on_pick(device),
            )
            if not device:
                menu.add_separator()
        if not found:
            menu.add_command(label="다른 출력 장치를 찾지 못했어요", state="disabled")
        x, y = self.output.winfo_rootx(), self.output.winfo_rooty() + self.output.winfo_height()
        try:
            menu.tk_popup(x, y)
        finally:
            menu.grab_release()

    def set_connected(self, active):
        self.entry.configure(state="disabled" if active else "normal")
        self.sample.configure(state="disabled" if active else "normal")
        self.connect.configure(
            text="연결 해제" if active else "연결",
            fg_color=LINE if active else BLUE,
            text_color=INK if active else WHITE,
            hover_color="#D8DDE3" if active else BLUE_INK,
        )

    def camera_info(self, mode, meta):
        if self.camera_state == (mode, meta):
            return
        self.camera_state = mode, meta
        colors = {
            "연결됨": (PALE, BLUE_INK),
            "샘플 사진": (PALE, BLUE_INK),
            "재연결 중": ("#FFF2DD", "#904B00"),
        }
        bg, fg = colors.get(mode, (PAPER, SUB))
        self.badge.configure(text=mode, fg_color=bg, text_color=fg)
        self.meta.configure(text=meta)
        if self.image is None:
            self.draw()

    def draw(self):
        if self.image is None:
            mode = self.camera_state[0] if self.camera_state else ""
            hint = {"재연결 중": "연결이 끊겼어요", "연결 중": "첫 영상을 기다리고 있어요"}
            self.preview.configure(image="", text=hint.get(mode, "카메라가 연결되지 않았어요"))
            self.photo = None
            return
        w, h = self.preview.winfo_width(), self.preview.winfo_height()
        scale = min(w / self.image.width, h / self.image.height)
        size = (max(1, round(self.image.width * scale)), max(1, round(self.image.height * scale)))
        self.photo = ImageTk.PhotoImage(self.image.resize(size, Image.Resampling.BILINEAR))
        self.preview.configure(image=self.photo, text="")

    def show_message(self, title, hint="", loading=False):
        self.result = None
        self.result_panel.grid_remove()
        self.message.grid()
        self.title.configure(text=title)
        self.hint.configure(text=hint)
        if loading:
            self.indicator.grid(row=0, column=0, pady=(0, 12))
            self.indicator.start()
        else:
            self.indicator.stop()
            self.indicator.grid_remove()

    def show_result(self, source, english):
        if self.result == (source, english):
            return  # Preserve the reader's scroll position across repeated frames.
        self.result = source, english
        self.indicator.stop()
        self.message.grid_remove()
        self.result_panel.grid(row=0, column=0, sticky="nsew")
        size = 20 if len(english) > 90 else 26 if len(english) > 45 else 34
        self.answer.configure(font=font(size, True))
        for box, value in ((self.source, source), (self.answer, english)):
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.insert("1.0", value)
            box.yview_moveto(0)
            box.configure(state="disabled")

    def audio(self, enabled, speaking, status):
        if self.play_state == (enabled, speaking, status):
            return
        self.play_state = enabled, speaking, status
        self.replay.configure(
            text="읽는 중 · 중지" if speaking else "다시 듣기",
            state="normal" if enabled else "disabled",
            fg_color=PALE if speaking else BLUE if enabled else PAPER,
            text_color=BLUE_INK if speaking else WHITE,
            text_color_disabled=SUB,
            hover_color="#D7E9FF" if speaking else BLUE_INK,
        )
        self.status.configure(
            text="스피커로 번역을 읽고 있어요" if speaking else status,
            text_color=BLUE_INK if speaking else SUB,
        )
