#!/usr/bin/env python3
"""Whismer overlay app. Launch to start dictating; launch again (or click Stop) to finish."""
import ctypes
import json
import os
import queue
import subprocess
import threading
import traceback
from pathlib import Path

ctypes.CDLL("libgtk4-layer-shell.so.0")  # must be loaded before Gtk pulls in libwayland-client

import gi

gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
gi.require_version("Gtk4LayerShell", "1.0")
import numpy as np
import sounddevice as sd
from gi.repository import Gdk, GLib, Gtk
from gi.repository import Gtk4LayerShell as LayerShell

import engine

CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "whismer/config.json"
SOCKET = os.path.join(os.environ["XDG_RUNTIME_DIR"], "whismer-ydotool.sock")
FFT = 512     # mic block size: 32 ms, one visualizer frame
BARS = 24
DB_FLOOR, DB_RANGE = -65, 40  # bar is empty at -65 dBFS and full at -25 dBFS

CSS = """
window.whismer { background: transparent; }
.pill { background: rgba(18, 18, 22, 0.78); border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 16px; padding: 10px 14px; color: white; }
.pill label { color: rgba(255, 255, 255, 0.85); }
"""


class App(Gtk.Application):
    def __init__(self):
        super().__init__(application_id="io.github.whismer")
        self.cfg = {"persist": False, "model": "large-v3-turbo"}
        try:
            self.cfg.update(json.loads(CONFIG.read_text()))
        except (OSError, ValueError):
            pass
        self.state = "idle"  # idle -> recording -> finishing -> idle
        self.decode = self.mic = self.ydotoold = None
        self.latest = np.zeros(FFT, np.float32)
        self.bars = np.zeros(BARS)
        self.hann = np.hanning(FFT)

    def do_startup(self):
        Gtk.Application.do_startup(self)
        self.hold()  # the window is hidden between sessions; lifetime is managed in finished()
        if not os.environ.get("WHISMER_DRY"):
            Path(SOCKET).unlink(missing_ok=True)
            self.ydotoold = subprocess.Popen(
                ["ydotoold", "-p", SOCKET], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )

        css = Gtk.CssProvider()
        css.load_from_string(CSS)
        Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        self.area = Gtk.DrawingArea(content_width=200, content_height=36)
        self.area.set_draw_func(self.draw)
        self.status = Gtk.Label()
        keep = Gtk.ToggleButton(label="Keep loaded", active=self.cfg["persist"])
        keep.set_tooltip_text("Keep the model in GPU memory between sessions")
        keep.connect("toggled", self.set_persist)
        stop = Gtk.Button(label="Stop")
        stop.connect("clicked", self.stop)

        pill = Gtk.Box(spacing=12)
        pill.add_css_class("pill")
        for widget in (self.area, self.status, keep, stop):
            pill.append(widget)

        self.win = Gtk.Window(application=self, child=pill, decorated=False)
        self.win.add_css_class("whismer")
        LayerShell.init_for_window(self.win)
        LayerShell.set_namespace(self.win, "whismer")
        LayerShell.set_layer(self.win, LayerShell.Layer.OVERLAY)
        LayerShell.set_anchor(self.win, LayerShell.Edge.BOTTOM, True)
        LayerShell.set_margin(self.win, LayerShell.Edge.BOTTOM, 64)
        # no keyboard focus: the typed text must land in the app the user was in
        LayerShell.set_keyboard_mode(self.win, LayerShell.KeyboardMode.NONE)

    def do_activate(self):
        # every launch lands here, in the first instance: the hotkey toggles
        if self.state == "idle":
            self.start()
        else:
            self.stop()

    def do_shutdown(self):
        if self.ydotoold:
            self.ydotoold.terminate()
        Gtk.Application.do_shutdown(self)

    def set_persist(self, button):
        self.cfg["persist"] = button.get_active()
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(json.dumps(self.cfg, indent=2))

    def start(self):
        self.state = "recording"
        self.audio, self.stopping = queue.Queue(), threading.Event()
        self.status.set_text("Listening" if self.decode else "Loading model...")
        self.win.set_visible(True)
        self.tick = GLib.timeout_add(33, self.animate)
        try:
            self.mic = sd.InputStream(
                samplerate=engine.RATE, channels=1, dtype="float32", blocksize=FFT, callback=self.on_audio
            )
            self.mic.start()
        except sd.PortAudioError as e:
            self.stopping.set()
            self.finished(f"Microphone: {e}")
            return
        threading.Thread(target=self.work, daemon=True).start()

    def on_audio(self, indata, frames, time, status):
        self.latest = indata[:, 0].copy()
        self.audio.put(self.latest)

    def work(self):
        error = None
        try:
            if self.decode is None:
                self.decode = engine.load(self.cfg["model"])
                GLib.idle_add(lambda: self.state == "recording" and self.status.set_text("Listening"))
            engine.stream(self.decode, engine.mic_chunks(self.audio, self.stopping), self.type)
        except Exception as e:
            traceback.print_exc()
            error = f"{type(e).__name__}: {e}"
        GLib.idle_add(self.finished, error)

    def type(self, text):
        if os.environ.get("WHISMER_DRY"):  # test hook: print instead of typing into the focused app
            print(text, end="", flush=True)
            return
        subprocess.run(
            ["ydotool", "type", "-d", "3", "-H", "3", "-f", "-"],
            input=text.encode(), env={**os.environ, "YDOTOOL_SOCKET": SOCKET}, check=True, capture_output=True,
        )

    def stop(self, *_):
        if self.state != "recording":
            return
        self.state = "finishing"
        self.close_mic()
        self.stopping.set()  # the worker types what is left, then calls finished()
        self.status.set_text("Finishing...")

    def close_mic(self):
        if self.mic:
            self.mic.close()
            self.mic = None

    def finished(self, error=None):
        self.close_mic()
        if error:
            self.state = "finishing"
            self.status.set_text(error[:80])
            GLib.timeout_add_seconds(5, self.finished)
            return False
        GLib.source_remove(self.tick)
        self.win.set_visible(False)
        self.state = "idle"
        if not self.cfg["persist"]:
            # only process exit releases the CUDA context, so the GPU can power down
            self.quit()
        return False

    def animate(self):
        magnitude = np.abs(np.fft.rfft(self.latest * self.hann))[1:1 + BARS * 5] / (FFT / 4)  # up to 3.75 kHz
        db = 20 * np.log10(magnitude.reshape(BARS, 5).mean(1) + 1e-9)
        self.bars = np.maximum(np.clip((db - DB_FLOOR) / DB_RANGE, 0, 1), self.bars * 0.85)
        self.area.queue_draw()
        return True

    def draw(self, area, cr, width, height):
        step = width / BARS
        cr.set_source_rgba(1, 1, 1, 0.9)
        cr.set_line_width(step * 0.55)
        cr.set_line_cap(1)  # round
        for i, level in enumerate(self.bars):
            half = max(level * height / 2 - step * 0.3, 0.5)
            x = (i + 0.5) * step
            cr.move_to(x, height / 2 - half)
            cr.line_to(x, height / 2 + half)
        cr.stroke()


if __name__ == "__main__":
    App().run()
