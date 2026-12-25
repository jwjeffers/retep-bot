from __future__ import annotations
"""Unit tests for semantic context-aware GIF URL extraction and slug parsing."""

from core import gifs


def test_gif_slug_extraction_and_cleaning():
    url = gifs.extract_gif_url("lmao https://tenor.com/view/spongebob-my-eyes-fire-gif-4625130.")
    assert url == "https://tenor.com/view/spongebob-my-eyes-fire-gif-4625130"
    assert gifs.slug_to_description(url) == "spongebob my eyes fire"
    assert gifs.extract_gif_url("just normal text") is None
