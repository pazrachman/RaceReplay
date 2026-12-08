"""Name the item in the item box with a vision model (OpenRouter).

Only called once per item that left the box (about 10 per race), never per frame.
Answers are cached on disk by image content, so a second run costs nothing.
The API key is read from the environment (.env, filled in by the user) and is
never logged or printed.
"""
import base64
import hashlib
import json
import logging
import os
import re
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from racereplay.items import ItemClassifier

log = logging.getLogger(__name__)

URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"
PROMPT_VERSION = "v1"
ITEMS = [
    "banana", "triple bananas", "green shell", "triple green shells", "red shell",
    "triple red shells", "spiny shell", "bob-omb", "mushroom", "triple mushrooms",
    "golden mushroom", "star", "lightning", "bullet bill", "blooper", "fire flower",
    "boomerang flower", "piranha plant", "super horn", "boo", "coin", "crazy eight",
]
PROMPT = (
    "This is the item slot from the Mario Kart 8 Deluxe HUD. Which item is shown in it? "
    f"Answer with exactly one of: {', '.join(ITEMS)}, unknown. "
    "Answer unknown if the slot is empty, blurred, or you are not sure. "
    "Reply with the item name only."
)


def parse_answer(text: str) -> str:
    """Map the model's reply to one of ITEMS, or "unknown"."""
    answer = re.sub(r"[^a-z\- ]", "", text.lower()).strip()
    if answer in ITEMS:
        return answer
    mentioned = [item for item in ITEMS if re.search(rf"\b{re.escape(item)}\b", answer)]
    return max(mentioned, key=len) if mentioned else "unknown"


def encode_png(image: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("could not encode image")
    return data.tobytes()


class OpenRouterItemClassifier(ItemClassifier):
    def __init__(self, model: str | None = None, api_key: str | None = None,
                 cache_file: Path = Path("output/cache/items.json")):
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
        self.api_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")
        self.cache_file = cache_file
        self.cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        self.calls = 0

    def _post(self, body: dict) -> dict:
        """The only network call. Tests replace it with a stub."""
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (put it in .env)")
        request = urllib.request.Request(
            URL, data=json.dumps(body).encode(), method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    def classify(self, image: np.ndarray) -> str:
        png = encode_png(image)
        key = hashlib.sha256(png + f"|{self.model}|{PROMPT_VERSION}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
            ]}],
            "max_tokens": 20,
            "temperature": 0,
            "reasoning": {"enabled": False},
        }
        reply = self._post(body)
        self.calls += 1
        text = reply["choices"][0]["message"]["content"] or ""
        name = parse_answer(text)
        usage = reply.get("usage", {})
        log.info("item model answered %r -> %s (tokens in %s, out %s)",
                 text.strip()[:40], name, usage.get("prompt_tokens"), usage.get("completion_tokens"))
        self.cache[key] = name
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(json.dumps(self.cache, indent=1))
        return name
