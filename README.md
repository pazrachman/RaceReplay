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

The two analyzed races and their exact boundaries are in `races.csv`:
```bash
docker compose run --rm racereplay python -m racereplay analyze --race rec1
docker compose run --rm racereplay python -m racereplay analyze --race rec2
```
Any other video or link:
```bash
docker compose run --rm racereplay python -m racereplay analyze "https://www.youtube.com/watch?v=..." --start 9:07 --duration 196
```
- `source`: a local video file or a YouTube link (downloaded with yt-dlp into `recordings/`).
- `--start`, `--duration`: the race excerpt, in seconds or `m:ss`.
- `--fps`: frames sampled per second (default 4).

Output in `output/<video>_<start>/`:
- `timeline.csv`: every sampled frame: time, place read, place after filling unknown frames.
- `events.csv` and the printed list: every place change, with `brief` when the new place
  lasted under a second.
- `events/`: the full frame of every place change, to check it by eye.
- `place/`, `item/`: the HUD crops of every frame
  (`python scripts/contact_sheet.py output/<run_folder>` tiles them into one image).

Place-reading accuracy against the hand labels in `labels/`:
`docker compose run --rm racereplay python scripts/evaluate_place.py`

## Tests

```bash
docker compose run --rm racereplay python -m pytest -q
```

Without Docker: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`,
plus FFmpeg installed on the machine.

Recordings and outputs are not committed (see `.gitignore`).
