"""
Live translator: a small always-on-top window that listens to one app
(e.g. only Brave), all computer audio, or a microphone, and shows a live
translation.

Run:   python live_translator.py
       python live_translator.py --model medium     (lighter / faster model)
"""

import argparse
import datetime
import os
import queue
import re
import sys
from collections import Counter, deque
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
import psutil

from app_audio import SR, AppAudioCapture
from local_mt import LocalTranslator

TARGET_LANGS = [("English", "en"), ("Hungarian", "hu"), ("German", "de"), ("Spanish", "es"),
                ("French", "fr"), ("Italian", "it"), ("Portuguese", "pt"), ("Polish", "pl"),
                ("Romanian", "ro"), ("Czech", "cs"), ("Slovak", "sk"), ("Dutch", "nl"),
                ("Russian", "ru"), ("Ukrainian", "uk"), ("Turkish", "tr"), ("Japanese", "ja"),
                ("Korean", "ko"), ("Chinese", "zh-CN")]
SPOKEN_LANGS = [("Auto-detect", None), ("Chinese", "zh"), ("Japanese", "ja"), ("Korean", "ko"),
                ("English", "en"), ("Hungarian", "hu"), ("German", "de"), ("Spanish", "es"),
                ("French", "fr"), ("Italian", "it"), ("Portuguese", "pt"), ("Russian", "ru"),
                ("Ukrainian", "uk"), ("Polish", "pl"), ("Turkish", "tr"), ("Arabic", "ar"),
                ("Hindi", "hi"), ("Thai", "th"), ("Vietnamese", "vi"), ("Indonesian", "id")]

# Apps that should show up even before they have played any sound
KNOWN_APPS = {"brave.exe", "chrome.exe", "msedge.exe", "firefox.exe", "opera.exe",
              "discord.exe", "spotify.exe", "vlc.exe", "zoom.exe", "ms-teams.exe", "teams.exe"}

# Whisper learned YouTube outros/credits from its training data and "hears" them in music
# or silence. A line is dropped if its original OR its translation contains one of these.
HALLUCINATION_PARTS = (
    # English (also catches translations of the phrases below)
    "thank you for watching", "thanks for watching", "thank you for listening", "subscribe",
    "register for the channel", "register your channel", "register to the channel",
    "see you in the next video", "see you next time", "next time i'll let you know",
    "like and share", "amara.org", "subtitles by", "captions by", "yoyo television",
    # Japanese
    "ご視聴", "チャンネル登録", "次回もお楽しみに", "高評価",
    # Korean
    "구독", "시청해", "좋아요", "다음 영상",
    # Chinese
    "字幕", "订阅", "訂閱", "点赞", "點贊", "明镜与点点", "优优独播", "感谢观看", "謝謝觀看", "谢谢观看",
    # European languages
    "untertitel", "sous-titres", "sottotitoli", "napisy", "feliratozta",
)
# Whole-line junk (compared after removing punctuation)
HALLUCINATION_LINES = {"you", "thank you", "thanks", "bye", "byh", "by h", "the end", "ending",
                       "the ending is", "music", "applause", "laughter", "ok", "okay"}


def is_hallucination(text):
    low = text.lower().strip()
    bare = re.sub(r"[^\w\s]", "", low).strip()
    return (len(bare) < 2 or bare in HALLUCINATION_LINES
            or any(h in low for h in HALLUCINATION_PARTS))

MAX_CHUNK = 5.0    # seconds: never wait longer than this before translating
MIN_CHUNK = 1.5     # seconds: don't translate tiny fragments


def add_cuda_dlls():
    """Let faster-whisper use the CUDA/cuDNN DLLs that ship with PyTorch."""
    try:
        import torch
        lib = Path(torch.__file__).parent / "lib"
        if lib.is_dir():
            os.add_dll_directory(str(lib))
            os.environ["PATH"] = str(lib) + os.pathsep + os.environ["PATH"]
    except Exception:
        pass


def rms(a):
    return float(np.sqrt(np.mean(a * a))) if len(a) else 0.0


# ---------------------------------------------------------------- sources ----

def _root_app(proc):
    """Walk up to the top process of the same exe (Brave's main process)."""
    try:
        name = proc.name()
        while True:
            parent = proc.parent()
            if parent is None or parent.name() != name:
                return proc
            proc = parent
    except psutil.Error:
        return proc


def list_sources():
    """Returns [(label, kind, value)]; kind is 'app', 'all' or 'mic'."""
    apps = {}
    try:
        from pycaw.pycaw import AudioUtilities
        for s in AudioUtilities.GetAllSessions():
            if s.Process:
                r = _root_app(s.Process)
                apps[r.pid] = r.name()
    except Exception:
        pass
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower() in KNOWN_APPS:
            r = _root_app(p)
            apps[r.pid] = r.name()

    def nice(n):
        return n[:-4].capitalize() if n.lower().endswith(".exe") else n

    app_items = sorted(apps.items(), key=lambda kv: (kv[1].lower() != "brave.exe", kv[1].lower()))
    sources = [(f"App: {nice(n)}  (pid {pid})", "app", pid) for pid, n in app_items]
    sources.append(("All computer audio", "all", os.getpid()))
    try:
        import sounddevice as sd
        mme = next(i for i, h in enumerate(sd.query_hostapis()) if h["name"] == "MME")
        for i, d in enumerate(sd.query_devices()):
            if d["hostapi"] == mme and d["max_input_channels"] > 0 and "Mapper" not in d["name"]:
                sources.append((f"Mic: {d['name']}", "mic", i))
    except Exception:
        pass
    return sources


class MicCapture:
    def __init__(self, device, on_audio, on_error=None):
        import sounddevice as sd
        self.stream = sd.InputStream(device=device, samplerate=SR, channels=1, dtype="float32",
                                     callback=lambda d, *_: on_audio(d[:, 0].copy()))

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()


# ----------------------------------------------------------------- engine ----

class Engine:
    """Collects audio, cuts it into phrases, runs Whisper + translation."""

    def __init__(self, model_name, out_q):
        self.model_name = model_name
        self.out_q = out_q                    # messages to the UI
        self.audio_q = queue.Queue()
        self.model = None
        self.mt = LocalTranslator()
        self.settings = {"target": "en", "spoken": None, "original": False}
        self.level = 0.0
        self.active = False
        self.reset()
        threading.Thread(target=self._load, daemon=True).start()
        threading.Thread(target=self._loop, daemon=True).start()

    def _load(self):
        add_cuda_dlls()
        from faster_whisper import WhisperModel
        self.out_q.put(("status", f"Loading Whisper '{self.model_name}' (first time downloads it)..."))
        try:
            self.model = WhisperModel(self.model_name, device="cuda", compute_type="float16")
            dev = "GPU"
        except Exception:
            self.model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
            dev = "CPU (slow)"
        self.out_q.put(("status", "Loading translation model (first time downloads ~5 GB)..."))
        try:
            self.mt.load()
        except Exception as e:
            self.out_q.put(("status", f"Translation model failed: {e}"))
            return
        self.out_q.put(("ready", f"Ready ({dev}). Pick a source and press Start."))

    def feed(self, pcm):
        self.level = 0.8 * self.level + 0.2 * rms(pcm)
        if self.active:
            self.audio_q.put(pcm)

    def _loop(self):
        buf = np.zeros(0, np.float32)
        last_audio = time.time()
        while True:
            try:
                buf = np.concatenate([buf, self.audio_q.get(timeout=0.1)])
                last_audio = time.time()
            except queue.Empty:
                pass
            if not self.active:
                buf = np.zeros(0, np.float32)
                continue
            dur = len(buf) / SR
            if dur == 0 or self.model is None:
                continue
            gap = time.time() - last_audio > 0.6               # app stopped sending audio
            tail_quiet = dur >= MIN_CHUNK and rms(buf[-int(0.4 * SR):]) < max(0.006, 0.25 * rms(buf))

            if dur >= MAX_CHUNK:
                # cut at the quietest moment in the last 2 seconds (likely between words)
                win = int(0.05 * SR)
                start = len(buf) - 2 * SR
                energies = [rms(buf[i:i + win]) for i in range(start, len(buf) - win, win)]
                cut = start + int(np.argmin(energies)) * win
                seg, buf = buf[:cut], buf[cut:]
                self._process(seg)
            elif (dur >= MIN_CHUNK and (tail_quiet or gap)) or (gap and dur >= 0.5):
                seg, buf = buf, np.zeros(0, np.float32)
                self._process(seg)

    def reset(self):
        """Forget recent languages/lines (called when listening starts)."""
        self.lang_hist = deque(maxlen=6)
        self.recent = deque(maxlen=3)

    def _whisper(self, audio, task, language):
        segs, info = self.model.transcribe(
            audio, language=language, task=task, beam_size=5,
            condition_on_previous_text=False, vad_filter=False)
        keep = []
        for s in segs:
            # Whisper is very unsure, or it's repetitive garbage. (Don't filter on no_speech_prob:
            # sung lyrics score high there too, while invented outros often look "confident".)
            if s.avg_logprob < -1.0 or s.compression_ratio > 2.4:
                continue
            keep.append(s.text.strip())
        return " ".join(keep).strip(), info.language, info.language_probability

    def _process(self, audio):
        if rms(audio) < 0.004:          # silence
            return
        target = self.settings["target"]
        spoken = self.settings["spoken"]
        try:
            # 1) write down what was said (more reliable than Whisper's own translate mode)
            original, lang, prob = self._whisper(audio, "transcribe", spoken)
            if spoken is None:
                if prob >= 0.7:
                    self.lang_hist.append(lang)
                elif self.lang_hist:
                    # unsure about the language (common over music): use the recent main language
                    main = Counter(self.lang_hist).most_common(1)[0][0]
                    if main != lang:
                        original, lang, _ = self._whisper(audio, "transcribe", main)
            if not original or is_hallucination(original):
                return
            # 2) translate it (offline NLLB model on the GPU)
            text = original
            if lang != target.split("-")[0]:
                if self.mt.supports(lang) and self.mt.supports(target):
                    text = self.mt.translate([original], lang, target)[0] or original
                elif target == "en":      # rare language NLLB map doesn't cover
                    text = self._whisper(audio, "translate", lang)[0] or original
            key = re.sub(r"[^\w]", "", text.lower())
            if is_hallucination(text) or key in self.recent:
                return
            self.recent.append(key)
            self.out_q.put(("line", (text, "" if text == original else original, lang)))
        except Exception as e:
            self.out_q.put(("status", f"Error: {e}"))


# --------------------------------------------------------------------- UI ----

class App:
    BG, FG, DIM, ACC = "#16181d", "#f2f2f2", "#8a8f98", "#4f9cff"

    def __init__(self, root, model_name):
        self.root = root
        self.ui_q = queue.Queue()
        self.engine = Engine(model_name, self.ui_q)
        self.capture = None
        self.log = None

        root.title("Live Translator")
        root.geometry("560x280")
        root.minsize(380, 160)
        root.configure(bg=self.BG)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.94)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground="#23262d", background="#23262d",
                        foreground=self.FG, arrowcolor=self.FG, bordercolor="#333")
        style.map("TCombobox", fieldbackground=[("readonly", "#23262d")],
                  foreground=[("readonly", self.FG)])
        style.configure("TCheckbutton", background=self.BG, foreground=self.DIM)

        top = tk.Frame(root, bg=self.BG)
        top.pack(fill="x", padx=8, pady=(8, 2))
        self.source_var = tk.StringVar()
        self.source_box = ttk.Combobox(top, textvariable=self.source_var, state="readonly")
        self.source_box.pack(side="left", fill="x", expand=True)
        self._btn(top, "⟳", self.refresh_sources).pack(side="left", padx=(4, 0))
        self.start_btn = self._btn(top, "▶ Start", self.toggle, accent=True)
        self.start_btn.pack(side="left", padx=(4, 0))
        self.start_btn.configure(state="disabled")

        row = tk.Frame(root, bg=self.BG)
        row.pack(fill="x", padx=8, pady=2)
        tk.Label(row, text="From", bg=self.BG, fg=self.DIM).pack(side="left")
        self.spoken_var = tk.StringVar(value=SPOKEN_LANGS[0][0])
        cb = ttk.Combobox(row, textvariable=self.spoken_var, state="readonly", width=12,
                          values=[n for n, _ in SPOKEN_LANGS])
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", self.apply_settings)
        tk.Label(row, text="To", bg=self.BG, fg=self.DIM).pack(side="left")
        self.target_var = tk.StringVar(value=TARGET_LANGS[0][0])
        cb = ttk.Combobox(row, textvariable=self.target_var, state="readonly", width=12,
                          values=[n for n, _ in TARGET_LANGS])
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", self.apply_settings)
        self.orig_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="show original", variable=self.orig_var,
                        command=self.apply_settings).pack(side="left", padx=4)
        self.pin_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="on top", variable=self.pin_var,
                        command=lambda: root.attributes("-topmost", self.pin_var.get())).pack(side="left")
        self.meter = tk.Canvas(row, width=60, height=8, bg="#23262d", highlightthickness=0)
        self.meter.pack(side="right")

        self.status = tk.Label(root, text="Starting...", bg=self.BG, fg=self.DIM, anchor="w",
                               font=("Segoe UI", 9))
        self.status.pack(side="bottom", fill="x", padx=8, pady=(0, 4))

        self.text = tk.Text(root, bg=self.BG, fg=self.FG, wrap="word", bd=0, padx=10, pady=6, height=4,
                            font=("Segoe UI", 14), highlightthickness=0, cursor="arrow")
        self.text.pack(fill="both", expand=True, padx=2)
        self.text.tag_configure("orig", foreground=self.DIM, font=("Segoe UI", 10))
        self.text.tag_configure("new", foreground=self.FG)
        self.text.tag_configure("old", foreground="#b5b9c0")
        self.text.configure(state="disabled")

        self.refresh_sources()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self.poll)

    def _btn(self, parent, text, cmd, accent=False):
        return tk.Button(parent, text=text, command=cmd, relief="flat", bd=0, padx=10, pady=2,
                         bg=self.ACC if accent else "#2b2f37", fg="white",
                         activebackground="#6aaeff", activeforeground="white", cursor="hand2")

    # -- actions --
    def refresh_sources(self):
        self.sources = list_sources()
        self.source_box["values"] = [s[0] for s in self.sources]
        if self.source_var.get() not in self.source_box["values"]:
            self.source_box.current(0)

    def apply_settings(self, *_):
        self.engine.settings = {
            "target": dict(TARGET_LANGS)[self.target_var.get()],
            "spoken": dict(SPOKEN_LANGS)[self.spoken_var.get()],
            "original": self.orig_var.get(),
        }

    def toggle(self):
        if self.capture:
            self.stop()
        else:
            self.start()

    def start(self):
        self.apply_settings()
        label = self.source_var.get()
        _, kind, value = next(s for s in self.sources if s[0] == label)
        err = lambda e: self.ui_q.put(("error", str(e)))
        try:
            if kind == "mic":
                self.capture = MicCapture(value, self.engine.feed, err)
            else:
                self.capture = AppAudioCapture(value, self.engine.feed, include=(kind == "app"), on_error=err)
            self.capture.start()
        except Exception as e:
            self.capture = None
            self.set_status(f"Could not start: {e}")
            return
        Path("transcripts").mkdir(exist_ok=True)
        self.log = open(Path("transcripts") / f"live_{datetime.datetime.now():%Y-%m-%d_%H%M%S}.txt",
                        "w", encoding="utf-8")
        self.engine.reset()
        self.engine.active = True
        self.start_btn.configure(text="■ Stop", bg="#e0565b")
        self.set_status(f"Listening: {label.split('  (')[0]}")

    def stop(self):
        self.engine.active = False
        if self.capture:
            self.capture.stop()
            self.capture = None
        if self.log:
            self.log.close()
            self.log = None
        self.start_btn.configure(text="▶ Start", bg=self.ACC)
        self.set_status("Stopped. Transcripts are saved in the 'transcripts' folder.")

    def set_status(self, msg):
        self.status.configure(text=msg)

    def add_line(self, text, original, lang):
        t = self.text
        t.configure(state="normal")
        t.tag_remove("new", "1.0", "end")
        t.tag_add("old", "1.0", "end")
        if original and self.orig_var.get():
            t.insert("end", original + "\n", "orig")
        t.insert("end", text + "\n", "new")
        if int(t.index("end").split(".")[0]) > 300:      # keep it light
            t.delete("1.0", "50.0")
        t.see("end")
        t.configure(state="disabled")
        if self.log:
            stamp = datetime.datetime.now().strftime("%H:%M:%S")
            if original:
                self.log.write(f"[{stamp}] ({lang}) {original}\n")
            self.log.write(f"[{stamp}] {text}\n")
            self.log.flush()

    def poll(self):
        try:
            while True:
                kind, data = self.ui_q.get_nowait()
                if kind == "line":
                    self.add_line(*data)
                elif kind == "ready":
                    self.start_btn.configure(state="normal")
                    self.set_status(data)
                elif kind == "error":
                    self.stop()
                    self.set_status(f"Capture error: {data}")
                else:
                    self.set_status(data)
        except queue.Empty:
            pass
        w = min(60, int(self.engine.level * 400)) if self.capture else 0
        self.meter.delete("all")
        self.meter.create_rectangle(0, 0, w, 8, fill="#3ecf8e", width=0)
        self.engine.level *= 0.9
        self.root.after(80, self.poll)

    def close(self):
        self.stop()
        self.root.destroy()
        os._exit(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3", help="tiny/base/small/medium/large-v3")
    args = ap.parse_args()
    os.chdir(Path(__file__).parent)
    if sys.stderr is None or sys.stdout is None:
        # started by double-click (pythonw): there is no console, so keep errors in a log file
        sys.stdout = sys.stderr = open("translator.log", "a", encoding="utf-8", buffering=1)
    root = tk.Tk()
    App(root, args.model)
    root.mainloop()
