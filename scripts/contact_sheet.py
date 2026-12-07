"""Tile saved HUD crops into one image per region, for checking them by eye.

Usage: python scripts/contact_sheet.py output/<run_folder> [every_nth=8]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

COLUMNS = 12


def main(run_dir: Path, step: int) -> None:
    for region_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        tiles = []
        for path in sorted(region_dir.glob("*.png"))[::step]:
            tile = cv2.copyMakeBorder(cv2.imread(str(path)), 14, 2, 2, 2,
                                      cv2.BORDER_CONSTANT, value=(40, 40, 40))
            cv2.putText(tile, path.stem[1:], (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 255), 1)
            tiles.append(tile)
        if not tiles:
            continue
        while len(tiles) % COLUMNS:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)]
        out = run_dir / f"sheet_{region_dir.name}.png"
        cv2.imwrite(str(out), np.vstack(rows))
        print(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8)
