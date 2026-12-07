# RaceReplay

Analyzes Mario Kart 8 Deluxe race recordings and answers:
**How did the player's place change during the race, which items did they use,
and what happened to their place after each use?**

## Setup

Everything runs in Docker (Python 3.12, FFmpeg, OpenCV), so only Docker is needed:
```bash
docker compose build
```

## Run

```bash
docker compose run --rm racereplay python -m racereplay analyze recordings/rec1_CrbHin3jDqM.mp4 --start 4:38 --duration 165
docker compose run --rm racereplay python -m racereplay analyze "https://www.youtube.com/watch?v=..." --start 8:50 --duration 220
```
- `source`: a local video file or a YouTube link (downloaded with yt-dlp into `recordings/`).
- `--start`, `--duration`: the race excerpt, in seconds or `m:ss`.
- `--fps`: frames sampled per second (default 4).

Output: `output/<video>_<start>/place/*.png` and `item/*.png`, the HUD crops of
every sampled frame, named by their time in the video.
To check the crops by eye:
`docker compose run --rm racereplay python scripts/contact_sheet.py output/<run_folder>`.

## Tests

```bash
docker compose run --rm racereplay python -m pytest -q
```

Without Docker: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`,
plus FFmpeg installed on the machine.

Recordings and outputs are not committed (see `.gitignore`).
