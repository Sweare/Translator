"""
Translate a YouTube (or local) video.

Steps:
  1. Download the video with yt-dlp
  2. Transcribe the speech with Whisper (faster-whisper, GPU if available)
  3. Translate the text into the target language
  4. Save plain text + .srt subtitles, and optionally make a subtitled video

Usage examples:
  python translate_video.py https://www.youtube.com/watch?v=AWXVrplfFEc
  python translate_video.py <url> --to hu                # translate to Hungarian
  python translate_video.py <url> --text-only            # only .txt and .srt, no video
  python translate_video.py <url> --burn                 # subtitles drawn into the picture
  python translate_video.py <url> --from ja --model large-v3
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def add_cuda_dlls():
    """On Windows, let faster-whisper use the CUDA/cuDNN DLLs that ship with PyTorch."""
    if os.name != "nt":
        return
    try:
        import torch  # noqa: F401
        lib = Path(torch.__file__).parent / "lib"
        if lib.is_dir():
            os.add_dll_directory(str(lib))
            os.environ["PATH"] = str(lib) + os.pathsep + os.environ["PATH"]
    except Exception:
        pass


def download(url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    template = str(out_dir / "%(id)s.%(ext)s")
    print(f"[1/4] Downloading {url} ...")
    subprocess.run(
        ["yt-dlp", "--no-update", "-q", "--no-warnings", "--progress", "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
         "--merge-output-format", "mp4", "-o", template, url],
        check=True,
    )
    vid = subprocess.run(
        ["yt-dlp", "--no-update", "--print", "%(id)s", url],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return out_dir / f"{vid}.mp4"


def load_audio(video: Path):
    """Decode the audio track to 16 kHz mono float32 using ffmpeg."""
    import numpy as np
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def transcribe(video: Path, model_name: str, src_lang: str | None, to_english: bool, vad: bool = False):
    add_cuda_dlls()
    from faster_whisper import WhisperModel

    audio = load_audio(video)
    task = "translate" if to_english else "transcribe"
    print(f"[2/4] Loading Whisper model '{model_name}' and transcribing ...")
    try:
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
        segs, info = model.transcribe(audio, language=src_lang, vad_filter=vad, task=task)
        segs = list(segs)
    except Exception as e:
        print(f"      GPU failed ({e}); falling back to CPU (slower).")
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        segs, info = model.transcribe(audio, language=src_lang, vad_filter=vad, task=task)
        segs = list(segs)

    print(f"      Detected language: {info.language} ({info.language_probability:.0%})")
    return [(s.start, s.end, s.text.strip()) for s in segs if s.text.strip()], info.language


def translate_segments(segments, src: str, dst: str):
    """Offline translation with the NLLB model (see local_mt.py)."""
    from local_mt import LocalTranslator

    out = LocalTranslator().translate([t for _, _, t in segments], src, dst)
    return [(a, b, t or orig) for (a, b, orig), t in zip(segments, out)]


def ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_outputs(segments, original, base: Path):
    srt = base.with_name(base.name + ".srt")
    txt = base.with_name(base.name + ".txt")
    with open(srt, "w", encoding="utf-8") as f:
        for i, (a, b, t) in enumerate(segments, 1):
            f.write(f"{i}\n{ts(a)} --> {ts(b)}\n{t}\n\n")
    with open(txt, "w", encoding="utf-8") as f:
        f.write("\n".join(t for _, _, t in segments) + "\n")
    if original is not None:
        with open(base.with_name(base.name + ".original.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(t for _, _, t in original) + "\n")
    return srt, txt


def make_video(video: Path, srt: Path, lang: str, burn: bool) -> Path:
    if burn:
        out = video.with_name(video.stem + f".{lang}.burned.mp4")
        # ffmpeg's subtitles filter needs an escaped path (Windows drive colon)
        esc = str(srt.resolve()).replace("\\", "/").replace(":", r"\:")
        cmd = ["ffmpeg", "-y", "-i", str(video), "-vf", f"subtitles='{esc}'",
               "-c:a", "copy", str(out)]
    else:
        out = video.with_name(video.stem + f".{lang}.subbed.mp4")
        cmd = ["ffmpeg", "-y", "-i", str(video), "-i", str(srt),
               "-map", "0", "-map", "1", "-c", "copy", "-c:s", "mov_text",
               "-metadata:s:s:0", f"language={lang}", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def main():
    p = argparse.ArgumentParser(description="Translate a video's speech into subtitles / text.")
    p.add_argument("source", help="YouTube URL or path to a local video file")
    p.add_argument("--to", default="en", help="target language code (en, hu, de, es, ja...). Default: en")
    p.add_argument("--from", dest="src", default=None, help="spoken language code (default: auto-detect)")
    p.add_argument("--model", default="large-v3", help="Whisper model: tiny/base/small/medium/large-v3")
    p.add_argument("--out", default="output", help="output folder (default: ./output)")
    p.add_argument("--text-only", action="store_true", help="only produce .txt and .srt")
    p.add_argument("--burn", action="store_true", help="draw subtitles into the picture instead of a toggleable track")
    p.add_argument("--vad", action="store_true",
                   help="skip non-speech parts (faster on long, quiet videos, but can drop speech over music)")
    a = p.parse_args()

    out_dir = Path(a.out)
    src = Path(a.source)
    video = src if src.exists() else download(a.source, out_dir)

    to_english = a.to == "en"
    segments, detected = transcribe(video, a.model, a.src, to_english, a.vad)
    if not segments:
        sys.exit("No speech found in the video.")

    original = None
    if not to_english:
        if detected == a.to:
            print("[3/4] Video is already in the target language; no translation needed.")
        else:
            print(f"[3/4] Translating {detected} -> {a.to} ...")
            original = segments
            segments = translate_segments(segments, detected, a.to)
    else:
        print("[3/4] Whisper translated directly to English.")

    base = out_dir / f"{video.stem}.{a.to}"
    srt, txt = write_outputs(segments, original, base)
    print(f"[4/4] Saved:\n      {txt.resolve()}\n      {srt.resolve()}")

    if not a.text_only:
        v = make_video(video, srt, a.to, a.burn)
        print(f"      {v.resolve()}")

    print("\n--- Translation ---")
    print(txt.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
