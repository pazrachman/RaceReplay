# RaceReplay

**A computer-vision pipeline that reads Mario Kart 8 Deluxe race videos and reports how the player's place changed, which items they used, and what happened to their place after each use. Every number is measured against hand-labeled ground truth.**

Course project, *Advanced Systems Development Using AI* (Reichman University, 2026).

## Highlights

- **Video pipeline:** takes a local video or a YouTube link (yt-dlp), samples frames with FFmpeg at 4 fps and crops the HUD.
- **Computer vision:** reads the place with OpenCV template matching and detects when an item is held and when it leaves the item box.
- **Vision LLM, used carefully:** names each item with a vision model limited to a closed list of 22 items, at temperature 0, called once per item (not per frame) and cached, so a second run costs nothing.
- **Validation:** evaluation scripts compare the output with hand labels: place read correctly in 98–100% of frames, item uses found 20/21 with 100% precision, item names 14/18. Known limits are listed below.
- **Testing:** 121 pytest tests, with a stub for the vision model so they run with no network and no API cost. Everything runs in Docker.

## Pipeline

```mermaid
flowchart LR
    V[Video file or<br/>YouTube link] --> F[FFmpeg<br/>4 frames per second]
    F --> P[Place<br/>OpenCV template matching]
    F --> I[Item box<br/>hold and use detection]
    I --> M[Vision LLM<br/>item name, cached]
    P --> T[Timeline and<br/>place changes]
    I --> T
    T --> R[report.md, CSVs<br/>and frame evidence]
    M --> R
```

The question each report answers:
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
- `source`: a local video file in any format FFmpeg reads (`.mp4`, `.mov`, `.mkv`, `.webm`, ...),
  or a YouTube link (downloaded with yt-dlp into `recordings/`). The video must show the
  standard single-player HUD (place at the bottom right, item box at the top left).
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

## Recordings used in the demo

Both are races from the same game (Mario Kart 8 Deluxe, single player), from YouTube.
The recordings themselves are not in the repo or the ZIP.

| Name | Video | Track | Excerpt start | Length |
|---|---|---|---|---|
| rec1 | https://www.youtube.com/watch?v=CrbHin3jDqM | Toad Harbor | 4:53.25 (293.25 s) | 3:44.75 |
| rec2 | https://www.youtube.com/watch?v=FbpfOXKEXhQ | Sweet Sweet Canyon | 9:07 (547 s) | 3:16 |

## Settings used in the demo

- 4 frames per second (`--fps 4`), excerpts exactly as in `races.csv`.
- Place: OpenCV template matching (`TM_CCOEFF_NORMED`) against `racereplay/templates/place_1..4.png`,
  threshold 0.5; crops resized to the 720p size first. No smoothing: a change that lasted under
  1 second is kept and marked `brief`.
- Item box: ring score threshold 0.5, a new item needs 3 frames (`MIN_HOLD_FRAMES`).
- After-item window: place just before the use and 5 seconds later.
- Item names: `deepseek/deepseek-v4.1-flash-1017` on OpenRouter, temperature 0, a closed list of
  22 item names, one call per item, cached.

## Results (against the hand labels in `labels/`)

| | rec1 (Toad Harbor) | rec2 (Sweet Sweet Canyon) |
|---|---|---|
| Place read correctly | 108/110 (2 unknown, 0 wrong) | 98/98 |
| Item uses found | 11/12, precision 100% | 9/9, precision 100% |
| Item names (vision model) | 14/18 correct over both races | |

Known limits:
- A second item used straight after the first one can be missed (rec1, 7:53.25).
- The model named a Super Horn "fire flower".
- The place templates were cut from these same two recordings, so the place accuracy is
  measured on footage the templates came from.

## Tests

```bash
docker compose run --rm racereplay python -m pytest -q
```

Without Docker: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`,
plus FFmpeg installed on the machine.

Recordings and outputs are not committed (see `.gitignore`).
