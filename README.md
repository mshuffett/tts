# tts

A persistent TTS daemon with a Unix pipe interface, powered by [Kokoro](https://github.com/hexgrad/kokoro) (82M parameter open-weight model).

Loads the model once, then accepts text via CLI args or stdin. Synthesizes ~9x faster than real-time on Apple Silicon.

## Setup

Requires macOS with Homebrew and [uv](https://github.com/astral-sh/uv).

```bash
brew install espeak-ng
uv sync
uv pip install pip  # needed for kokoro's auto-download of spacy model
```

## Usage

```bash
tts start                    # Start daemon (~4s to load model)
tts "Hello world"            # Speak text
echo "Hello world" | tts     # Pipe text
cat essay.txt | tts          # Pipe a file
tts stop                     # Stop daemon
```

The daemon queues incoming text and plays it back seamlessly — you can send multiple messages while it's still speaking and they'll play in order with no gaps.

## Install to PATH

Create a wrapper script (e.g. `~/.local/bin/tts`):

```bash
#!/usr/bin/env bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec uv run --project /path/to/this/repo python /path/to/this/repo/tts "$@"
```

```bash
chmod +x ~/.local/bin/tts
```

## Architecture

Three threads connected by queues:

```
socket_listener → text_queue → synth_worker → audio_queue → playback_worker → speakers
```

- **socket_listener**: Accepts text over a Unix domain socket (`/tmp/tts.sock`)
- **synth_worker**: Pulls text, runs Kokoro inference, trims silence padding, pushes audio chunks
- **playback_worker**: Plays audio on a continuous `sounddevice` output stream

Synthesis and playback run concurrently — while audio is playing, the next message is already being synthesized. This eliminates gaps between messages.

## Performance

On Apple Silicon (M-series Mac):

| Metric | Value |
|---|---|
| Cold start (model load) | ~4s |
| Synthesis speed | ~9x real-time |
| Per-sentence latency | ~250ms |
| Memory footprint | ~1.2 GB |
| Model size | 82M parameters |

## Model

Uses [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) from HuggingFace (auto-downloaded on first run). Default voice is `af_heart` (American English). See the [Kokoro repo](https://github.com/hexgrad/kokoro) for available voices and languages.

## License

MIT
