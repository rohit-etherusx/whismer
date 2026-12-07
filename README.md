# Whismer

Local voice dictation for Linux. Press a hotkey, speak, and the words are typed into whatever app has focus. Speech recognition runs on your own GPU. Nothing is sent to a cloud service.

## How it works

1. Press **Alt+W**. A small translucent overlay appears with a live audio visualizer and a Stop button.
2. Speak. Text is typed into the focused app as you go, about one to two seconds behind your voice.
3. Press **Alt+W** again or click **Stop**. The remaining words are typed and the overlay closes.

When a session ends, Whismer exits, which frees all GPU memory and lets the GPU power down. Turn on **Keep loaded** in the overlay to keep the model in GPU memory between sessions, so the next session starts without a load wait.

## Design

| Part | Choice |
|---|---|
| Speech model | `faster-whisper` with `large-v3-turbo` on CUDA, English |
| Streaming | The growing audio buffer is decoded about once a second. A word is typed once two consecutive decodes agree on it, so typed text is never taken back. A pause ends the phrase. |
| Overlay | GTK4 with `gtk4-layer-shell`, so it stays on top without taking keyboard focus |
| Typing | `ydotool` through `/dev/uinput` |
| Hotkey | KDE global shortcut that launches the app; a second launch toggles the running one |

## Requirements

- Linux on Wayland. Developed on Fedora 45 with KDE Plasma 6.
- NVIDIA GPU with a working driver. The model uses about 2 GB of VRAM.
- System packages: `gtk4-layer-shell`, `python3-gobject`, `ydotool`, `portaudio`.
- [`uv`](https://docs.astral.sh/uv/) for the Python environment.
- A US keyboard layout. `ydotool type` sends US keycodes.

## Setup

```sh
sudo dnf install gtk4-layer-shell python3-gobject ydotool portaudio
uv venv --python /usr/bin/python3 --system-site-packages .venv
uv pip install -p .venv/bin/python -r requirements.txt
# --no-deps skips onnxruntime, which is only needed for a voice filter Whismer does not use
uv pip install -p .venv/bin/python --no-deps faster-whisper
```

The first run downloads the model (about 1.6 GB) from Hugging Face.

Register the app and its Alt+W shortcut:

```sh
./install.sh
```

If Alt+W does not respond, log out and in, or set it by hand in System Settings > Keyboard > Shortcuts > Add New > Application > Whismer.

## Configuration

`~/.config/whismer/config.json`:

```json
{ "persist": false, "model": "large-v3-turbo" }
```

`persist` is the Keep loaded toggle. `model` takes any `faster-whisper` model name.

## Tests

```sh
.venv/bin/python test_engine.py
```

The GPU test synthesizes speech with `espeak-ng`, streams it through the model, and checks the typed text.

## Status

Early development. Code lands through feature branches:

- `feature/streaming-engine`: streaming transcription core and tests
- `feature/overlay-app`: overlay window, visualizer, hotkey, typing, Keep loaded toggle

## Later

- Hold-to-talk
- Optional local LLM cleanup of filler words
- Custom vocabulary
- Languages other than English
