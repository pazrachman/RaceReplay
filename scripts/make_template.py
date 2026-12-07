"""Turn one saved place crop into a template for the place reader.

Usage: python scripts/make_template.py <crop.png> <place>
Writes racereplay/templates/place_<place>.png (grayscale, 8px margin trimmed so
matching can tolerate small shifts of the indicator).
"""
import sys
from pathlib import Path

import cv2

MARGIN = 8
TEMPLATES = Path(__file__).resolve().parent.parent / "racereplay" / "templates"


def main(crop_path: str, place: int) -> None:
    gray = cv2.cvtColor(cv2.imread(crop_path), cv2.COLOR_BGR2GRAY)
    template = gray[MARGIN:-MARGIN, MARGIN:-MARGIN]
    out = TEMPLATES / f"place_{place}.png"
    cv2.imwrite(str(out), template)
    print(f"{out.name} <- {crop_path} {template.shape}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
