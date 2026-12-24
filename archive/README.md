# Archived Features

This directory holds retired Retep features kept for reference (not loaded at runtime):

- **`score.py`** (formerly `core/score.py`) — DialoGPT-small + cosine similarity message relevance scorer, retired after Retep upgraded from Markov chain to a fine-tuned QLoRA LLM.
- **`leaderboard.py`** (formerly `cogs/leaderboard.py`) — Live `/leaderboard` cog that tracked top message scores.
- **`test_score.py`** (formerly `tests/test_score.py`) — Unit tests for the retired scorer.

Historical `query_scores` and `leaderboard_config` tables remain untouched in `retep.db`.
