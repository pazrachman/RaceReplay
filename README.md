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
- `report.md`: **the answer**: place changes, every item use, and the place just before
  it and 5 seconds later (what followed the use, not proof the item caused it).
- `items.csv` and `items/`: every item that left the box, with its picture.
- `timeline.csv`: every sampled frame: time, place read, place after filling unknown frames.
- `events.csv` and the printed list: every place change, with `brief` when the new place
  lasted under a second.
- `events/`: the full frame of every place change, to check it by eye.
- `place/`, `item/`: the HUD crops of every frame
  (`python scripts/contact_sheet.py output/<run_folder>` tiles them into one image).

Accuracy against the hand labels in `labels/`:
```bash
docker compose run --rm racereplay python scripts/evaluate_place.py
docker compose run --rm racereplay python scripts/evaluate_items.py
```

### Item names (vision model)
Without a key every item is named `unknown`. To name items, copy `.env.example` to
`.env`, put your OpenRouter key in it, and add `--classify-items` to `analyze`
(or `--classify` to `evaluate_items.py`). The model is called once per item, not
per frame, and answers are cached in `output/cache/items.json`.

## Tests

```bash
docker compose run --rm racereplay python -m pytest -q
```

Without Docker: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`,
plus FFmpeg installed on the machine.

Recordings and outputs are not committed (see `.gitignore`).
