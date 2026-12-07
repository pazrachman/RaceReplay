# RaceReplay

Analyzes Mario Kart 8 Deluxe race recordings and answers:
**How did the player's place change during the race, which items did they use,
and what happened to their place after each use?**

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
FFmpeg (`ffmpeg`, `ffprobe`) must be installed.

## Run

```bash
.venv/bin/python -m racereplay analyze recordings/rec1_CrbHin3jDqM.mp4 --start 4:38 --duration 165
.venv/bin/python -m racereplay analyze "https://www.youtube.com/watch?v=..." --start 8:50 --duration 220
```
- `source`: a local video file or a YouTube link (downloaded with yt-dlp into `recordings/`).
- `--start`, `--duration`: the race excerpt, in seconds or `m:ss`.
- `--fps`: frames sampled per second (default 4).

Output: `output/<video>_<start>/place/*.png` and `item/*.png`, the HUD crops of
every sampled frame, named by their time in the video.
To check the crops by eye: `.venv/bin/python scripts/contact_sheet.py output/<run_folder>`.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Recordings and outputs are not committed (see `.gitignore`).
