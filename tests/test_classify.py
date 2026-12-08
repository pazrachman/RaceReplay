import logging

import numpy as np
import pytest

from racereplay.classify import ITEMS, OpenRouterItemClassifier, parse_answer

log = logging.getLogger(__name__)


class OpenRouterItemClassifierStub(OpenRouterItemClassifier):
    """Same class, but _post returns a hardcoded reply: no network, no key, no cost."""

    def __init__(self, reply_text, **kwargs):
        super().__init__(api_key="", **kwargs)
        self.reply_text = reply_text
        self.bodies = []

    def _post(self, body):
        self.bodies.append(body)
        return {"choices": [{"message": {"content": self.reply_text}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 2}}


@pytest.fixture
def image():
    return np.random.default_rng(1).integers(0, 255, (134, 134, 3), dtype=np.uint8)


@pytest.mark.parametrize(
    "text, expected",
    [("banana", "banana"), ("Banana.", "banana"), (" Super Horn\n", "super horn"),
     ("triple bananas", "triple bananas"), ("It is a green shell.", "green shell"),
     ("unknown", "unknown"), ("a pizza", "unknown"), ("", "unknown")],
)
def test_parse_answer(text, expected):
    assert parse_answer(text) == expected


def test_request_has_prompt_image_and_no_reasoning(tmp_path, image):
    classifier = OpenRouterItemClassifierStub("coin", cache_file=tmp_path / "c.json")
    assert classifier.classify(image) == "coin"
    body = classifier.bodies[0]
    text, picture = body["messages"][0]["content"]
    assert all(item in text["text"] for item in ITEMS)
    assert picture["image_url"]["url"].startswith("data:image/png;base64,")
    assert body["reasoning"] == {"enabled": False}


def test_answers_are_cached_on_disk(tmp_path, image, caplog):
    caplog.set_level(logging.INFO)
    cache = tmp_path / "c.json"
    first = OpenRouterItemClassifierStub("mushroom", cache_file=cache)
    first.classify(image)
    second = OpenRouterItemClassifierStub("banana", cache_file=cache)  # would answer differently
    assert second.classify(image) == "mushroom"
    assert (first.calls, second.calls) == (1, 0)


def test_missing_key_is_a_clear_error(tmp_path, image, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    classifier = OpenRouterItemClassifier(cache_file=tmp_path / "c.json")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        classifier.classify(image)
