"""Streaming speech-to-text core: audio chunks in, committed words out. No UI here."""
import ctypes
import importlib
import os
import queue
import re

import numpy as np

RATE = 16000
BLOCK = RATE // 10   # 100 ms loudness blocks
STEP = 1.0           # seconds of new audio between decodes
PAUSE = 0.7          # trailing silence that ends a phrase
MAX_BUF = 25.0       # shortcut: a phrase longer than this is cut mid-speech, trim by word timestamps if it bites
MIN_RMS = 0.004      # loudness floor for "speech" when the room is silent

_ASCII = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-", "…": "..."})


def clean(text):
    # shortcut: ASCII only because `ydotool type` sends US-layout keycodes, switch to clipboard paste for other languages
    return text.translate(_ASCII).encode("ascii", "ignore").decode()


def _norm(word):
    return re.sub(r"[^\w']", "", word).lower()


class Committer:
    """A word is released once two consecutive decodes of the growing buffer agree on it.

    Typed text cannot be taken back, so nothing unstable is ever released.
    """

    def __init__(self):
        self.prev, self.done = [], 0

    def feed(self, words, final=False):
        if final:
            stable = len(words)
        else:
            stable = 0
            for a, b in zip(words, self.prev):
                if _norm(a) != _norm(b):
                    break
                stable += 1
            stable = max(stable - 1, 0)  # hold the newest agreed word: its punctuation still changes
        out = words[self.done:stable]
        self.done = max(self.done, stable)
        self.prev = words
        if final:
            self.prev, self.done = [], 0
        return out


def _rms(audio):
    n = len(audio) // BLOCK
    return np.sqrt((audio[: n * BLOCK].reshape(n, BLOCK) ** 2).mean(1)) if n else np.zeros(0)


def stream(decode, chunks, emit):
    """Consume audio chunks until exhausted; call emit(text) for each run of committed words.

    decode(audio, prompt) -> list of words.
    """
    buf, fresh, com, typed, prior, hist = np.zeros(0, np.float32), 0, Committer(), "", "", np.zeros(0)

    def flush(last):
        nonlocal buf, fresh, typed, prior, hist
        if fresh:
            hist = np.concatenate([hist, _rms(buf[-fresh:])])[-300:]  # last 30 s
        fresh = 0
        # adaptive threshold: 3x the quiet level of this room and mic
        thresh = max(MIN_RMS, 3 * np.percentile(hist, 10)) if len(hist) else MIN_RMS
        loud = _rms(buf) > thresh
        if not loud.any():
            buf = buf[-3 * BLOCK:]  # silence: decoding it makes Whisper invent text
            return
        final = last or not loud[-int(PAUSE * 10):].any() or len(buf) > MAX_BUF * RATE
        # prompt with finished phrases only: words from this buffer in the prompt make Whisper skip them
        out = com.feed(decode(buf, prior[-200:]), final)
        if out:
            text = clean(" ".join(out))
            emit((" " if typed else "") + text)
            typed += " " + text
        if final:
            buf, prior = buf[-2 * BLOCK:], typed

    for chunk in chunks:
        buf = np.concatenate([buf, chunk])
        fresh += len(chunk)
        if fresh >= STEP * RATE:
            flush(False)
    flush(True)


def mic_chunks(q, stop):
    """Yield everything queued so far, so a slow decode never builds a backlog."""
    while not (stop.is_set() and q.empty()):
        try:
            parts = [q.get(timeout=0.1)]
        except queue.Empty:
            continue
        while not q.empty():
            parts.append(q.get_nowait())
        yield np.concatenate(parts)


def load(name):
    """Load a Whisper model on the GPU and return decode(audio, prompt) -> words."""
    for pkg, lib in (("cublas", "libcublas.so.12"), ("cudnn", "libcudnn.so.9")):
        # pip-installed CUDA libraries are not on the loader path
        ctypes.CDLL(os.path.join(importlib.import_module("nvidia." + pkg).__path__[0], "lib", lib), ctypes.RTLD_GLOBAL)
    from faster_whisper import WhisperModel

    model = WhisperModel(name, device="cuda", compute_type="float16")

    def decode(audio, prompt):
        segments, _ = model.transcribe(
            audio,
            language="en",
            initial_prompt=prompt or None,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(s.text for s in segments).split()

    return decode
