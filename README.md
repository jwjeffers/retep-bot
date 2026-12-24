# Retep — Local QLoRA Discord Personality Bot

Retep is a 100% locally hosted Discord bot fine-tuned via **4-bit QLoRA** (`Llama-3.1-8B-Instruct` or `Llama-3.2-3B-Instruct`) on your server's multi-year chat history. It pairs a custom-trained local LLM (`llama-server` / Ollama, CPU-only so GPU VRAM stays free for gaming) with **midnight-synced Lore RAG**, **context-aware reaction GIFs**, **voice-activated VC chat** (DAVE E2EE + `faster-whisper` + `edge-tts` / offline `piper-tts`), and a **Windows Desktop Control Panel**.

*(Includes an automatic order-3 Markov chain fallback whenever local LLM inference is disabled or offline.)*

---

## Features

### QLoRA LLM & Lore Memory
- **4-bit QLoRA Fine-Tuning Pipeline (`training/`):** Cleans Discord history, resolves canonical usernames/mentions/emojis, scrubs PII/spam, merges rapid message bursts, trains LoRA adapters (`r=32`, BF16, completion-only loss) on consumer GPUs (e.g. RTX 4070 SUPER 12 GB), merges weights, and exports quantized `Q4_K_M` `.gguf` files (`~4.6 GB` for 8B, `~1.9 GB` for 3B).
- **Multi-Turn Live Context:** Formats recent channel history into proper alternating `user` / `assistant` turns so Retep tracks back-and-forth conversations cleanly.
- **Midnight-Synced Lore RAG (`core/rag.py`):** Embeds historical conversation windows with `all-MiniLM-L6-v2` (float16 vectors on disk, `<60 ms` retrieval) so Retep can recall specific old server moments and inside jokes.
- **Fast CPU Inference:** Runs `llama-server` on CPU (`--threads-batch`, `--flash-attn`, `--cache-reuse`, static KV-cached system prompt) with **0% GPU VRAM** usage.

### Voice Channel TTS & Chill VC Listening (`cogs/voice.py`, `core/voice_recv.py`)
- **Auto-Join TTS:** When a user pings `@Retep` or uses `/ask` while in a voice call, Retep joins their VC and speaks the reply aloud using Microsoft neural `edge-tts`, with automatic **offline, uncensored `piper-tts` fallback** (~55 ms warm synthesis).
- **Chill VC Voice Activation:** Receives & decrypts live Discord voice streams (transport AEAD + **DAVE E2EE** via `davey`), transcribes locally on CPU with `faster-whisper`, and responds aloud when explicitly addressed (`"Hey Retep, ..."` / `"Yo Retep, ..."` / `"Retep, ..."`) with a configurable cooldown (default 20s) and rolling multi-turn VC context.
- **Stay-Until-Empty:** Stays in VC as long as at least one human is present, disconnecting cleanly only when everyone leaves (or on `/leave`).

### Reactions, Smart GIFs & Scheduled Messages
- **Context-Aware Reaction GIFs (`core/gifs.py`):** Indexes your server's historical Tenor/Giphy links using URL slugs + triggering chat context (`all-MiniLM-L6-v2`), posting a GIF only when it semantically matches the current conversation (`>= 0.40` similarity).
- **Weighted Emoji Reactions:** Occasionally reacts with server-popular emoji (~3% chance).
- **Scheduled Unprompted Messages:** Posts daily during auto-detected peak server hours.

### Desktop Control Panel & Brain Dashboard (`retep_ui.py`, `core/dashboard.py`)
- **Taskbar Control Panel:** Start, stop, restart, and stream live logs for both `llama-server` and `bot.py`.
- **3B / 8B Brain Switcher:** Swap between `Retep 8B (Smart)` and `Retep 3B (Fast / Pi-ready)` in one click.
- **Game Mode Toggle:** Drops `llama-server` and `bot.py` to Below Normal Windows priority and caps CPU/STT threads (`4/6` LLM, `1` STT, `0%` GPU VRAM) to preserve frame times while gaming.
- **Live Brain Dashboard:** Generates an offline interactive HTML dashboard with real training curves (loss, validation loss, accuracy, learning rate, grad norm), data cleaning funnel, year breakdown, and live architecture diagram.

---

## Slash Commands

| Command | Description |
|---|---|
| `/ask <question>` | Ask Retep a question (uses QLoRA LLM + RAG, falls back to Markov) |
| `/join` | Bring Retep into your voice channel in Chill VC listening mode |
| `/leave` | Disconnect Retep from voice chat |
| `/tts [enabled] [voice]` | Toggle VC TTS or switch between Edge neural voices and offline Piper |
| `/listen <enabled>` | Toggle voice-activated `"Hey Retep"` listening in VC |
| `/teams <players>` | Split players into two 5v5 League of Legends teams with random roles & Markov team names |
| `/readlist add\|remove\|show` | Manage channels Retep ingests history from (admin) |
| `/chatlist add\|remove\|show` | Manage channels Retep can reply and react in (admin) |
| `/sync` | Manually sync chat history and rebuild indices (admin) |
| `/retep` | Show bot status: active brain, read/chat channels, message count, and schedule |

---

## Project Structure

```
retep-bot/
├── bot.py                        # Entry point — loads cogs, warms up RAG & GIF indices
├── retep_ui.py                   # Windows Desktop Control Panel (3B/8B switcher, Game Mode, logs)
├── cogs/
│   ├── admin.py                  # /readlist, /chatlist, /retep, /sync
│   ├── chat.py                   # @mention replies, /ask, /teams
│   ├── random_talk.py            # Scheduled messages, weighted emoji reactions, smart GIFs
│   ├── sync.py                   # Startup, live, and midnight message/RAG/GIF sync
│   └── voice.py                  # VC edge-tts + Piper fallback, /join, /leave, /tts, /listen
├── core/
│   ├── config.py                 # .env configuration loader
│   ├── dashboard.py              # Generates live interactive HTML Brain Dashboard
│   ├── database.py               # Async SQLite storage (messages, channels, boosts, emoji)
│   ├── gifs.py                   # Semantic GIF retriever (MiniLM embeddings over slugs + context)
│   ├── llm.py                    # Async Ollama / llama-server client with multi-turn formatting
│   ├── markov.py                 # Order-3 Markov chain fallback engine
│   ├── rag.py                    # Midnight-synced vector RAG memory (all-MiniLM-L6-v2)
│   ├── scheduler.py              # Peak-hour daily message scheduler
│   └── voice_recv.py             # DAVE E2EE RTP receiver + local CPU faster-whisper STT
├── training/
│   ├── prepare_dataset.py        # Cleans retep.db -> curated multi-turn JSONL dataset
│   ├── train_lora.py             # 4-bit QLoRA trainer (PyTorch CUDA + PEFT + TRL)
│   ├── export_gguf.py            # Converts merged HF model -> quantized GGUF via llama.cpp
│   ├── run_8b_overnight.py       # Unattended overnight 8B train -> export -> dashboard runner
│   └── README.md                 # Detailed training & quantization guide
├── archive/                      # Retired message score & leaderboard modules (kept for reference)
├── tests/                        # Unit tests (LLM formatting, RAG, GIFs, voice RTP/wake word)
├── .env.example                  # Environment variable template
└── requirements.txt              # Runtime dependencies
```

---

## Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.13)
- A Discord bot token ([Discord Developer Portal](https://discord.com/developers/applications)) with **Message Content Intent** enabled (and **Connect** / **Speak** permissions for VC)
- Optional: NVIDIA GPU (12 GB+ VRAM) for training your own QLoRA weights; CPU-only is sufficient to run the bot

### Installation

```bash
git clone https://github.com/jwjeffers/retep-bot.git
cd retep-bot
python -m venv venv
# Windows: venv\Scripts\activate   |   Linux/macOS: source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

- **Required:** `DISCORD_TOKEN`
- **Local LLM:** `LLM_ENABLED=true`, `LLM_API_STYLE=openai` (for `llama-server`) or `ollama`, `OLLAMA_URL`, `OLLAMA_MODEL`
- **Lore RAG:** `RAG_ENABLED=true`, `RAG_TOP_K=2`, `RAG_MIN_SCORE=0.45`
- **Voice TTS & Listening:** `TTS_ENABLED=true`, `TTS_VOICE=en-US-AndrewNeural`, `VOICE_LISTEN_ENABLED=true`, `VOICE_COOLDOWN_SECONDS=20`, `STT_MODEL=base.en`

### Running

- **Desktop Control Panel (Windows):** `pythonw retep_ui.py`
- **Headless / CLI (Linux, Raspberry Pi 5, or Windows):** `python bot.py`

### Training Your Own Model
See [`training/README.md`](training/README.md) for the full pipeline (`prepare_dataset.py` → `train_lora.py` → `export_gguf.py`). All private chat databases (`retep.db`), datasets (`training/data/`), model weights (`*.gguf`), vector indices (`rag_index/`), and `.env` secrets are excluded via `.gitignore`.

## License

MIT
