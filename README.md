# Translator

Translate speech from videos and live audio. Everything runs locally on the GPU:
[Whisper](https://github.com/SYSTRAN/faster-whisper) turns speech into text and
[NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-1.3B) translates it (200 languages, offline).

## Live Translator (Windows 10 2004+ / 11)

A small always-on-top window that listens to **one app only** (e.g. just Brave), all computer audio,
or a microphone, and shows the translation as it's spoken.

**Start it:** double-click `Live Translator.bat`, or run `python live_translator.py`.

1. Wait until the bottom line says **Ready** (first start downloads the models).
2. Pick a source, e.g. `App: Brave`. Press ⟳ if an app is missing.
3. Choose the target language under **To**, then press **▶ Start**.

Options: *show original* displays the source text above each line, *on top* keeps the window above
other windows. Every session is saved to `transcripts/`. Errors go to `translator.log`.
Use `--model medium` for a lighter Whisper model.

Recording one app uses the Windows process-loopback API (`app_audio.py`), so other sounds such as
music, Discord or games are not picked up.

## Translate a video

```
python translate_video.py <youtube-url-or-file>            # English .txt + .srt + video with subtitle track
python translate_video.py <url> --to hu                    # another target language
python translate_video.py <url> --burn                     # subtitles drawn into the picture
python translate_video.py <url> --text-only                # only .txt and .srt
```

Results are written to `output/`.

## Setup

1. Install PyTorch with CUDA from https://pytorch.org.
2. `pip install -r requirements.txt`
3. Put `ffmpeg` and `yt-dlp` on PATH (`winget install yt-dlp.yt-dlp Gyan.FFmpeg`).

## Files

| File | What it does |
|---|---|
| `live_translator.py` | The live window |
| `app_audio.py` | Records the audio of a single app (Windows process loopback) |
| `local_mt.py` | Offline translation with NLLB-200 |
| `translate_video.py` | Translates a whole video or YouTube link |
