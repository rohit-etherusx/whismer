"""Run: .venv/bin/python test_engine.py   (the GPU test needs espeak-ng and ffmpeg)"""
import difflib
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

import engine


def test_committer():
    c = engine.Committer()
    assert c.feed("the quick".split()) == []                       # nothing to agree with yet
    assert c.feed("the quick brown".split()) == ["the"]            # "quick" agreed but held back
    assert c.feed("The quick brown fox".split()) == ["quick"]      # case change is not a disagreement
    assert c.feed("the quick drown".split()) == []                 # changed its mind: no retyping
    assert c.feed("the quick brown fox.".split(), final=True) == ["brown", "fox."]
    assert c.feed(["next"]) == []                                  # state reset after final


def test_stream_with_fake_decode():
    words = "one two three four five six".split()
    speech = (np.random.default_rng(0).standard_normal(6 * engine.RATE) * 0.1).astype(np.float32)
    silence = np.zeros(2 * engine.RATE, np.float32)
    audio = np.concatenate([silence, speech, silence])
    out, calls = [], []

    def decode(buf, prompt):
        calls.append(len(buf))
        return words[: max(1, min(6, len(buf) // engine.RATE - 1))]

    engine.stream(decode, np.array_split(audio, 100), out.append)
    assert "".join(out) == "one two three four five six", out
    assert len(out) > 2, "words must arrive incrementally, not in one lump"
    assert max(calls) <= 10 * engine.RATE, "silence must not pile up in the buffer"

    out.clear()
    engine.stream(lambda *_: ["Thank", "you."], [silence], out.append)
    assert out == [], "silence must never be decoded"


def test_gpu_end_to_end():
    if not (shutil.which("espeak-ng") and shutil.which("ffmpeg")):
        print("skip gpu test: espeak-ng or ffmpeg missing")
        return
    text = "The quick brown fox jumps over the lazy dog. Streaming dictation should type these words in order."
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["espeak-ng", "-s", "140", "-w", f"{d}/a.wav", text], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", f"{d}/a.wav", "-ar", "16000", "-ac", "1", f"{d}/b.wav"], check=True)
        with wave.open(f"{d}/b.wav") as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    audio = np.concatenate([np.zeros(engine.RATE, np.float32), audio, np.zeros(engine.RATE, np.float32)])

    t = time.time()
    decode = engine.load("large-v3-turbo")
    print(f"model load {time.time() - t:.1f}s")
    out, times = [], []

    def timed(buf, prompt):
        t = time.time()
        words = decode(buf, prompt)
        times.append(time.time() - t)
        return words

    engine.stream(timed, np.array_split(audio, len(audio) // 512), out.append)
    got = "".join(out)
    print(f"decodes {len(times)}, slowest {max(times):.2f}s, emits {len(out)}\n{got!r}")
    norm = lambda s: [engine._norm(w) for w in s.split()]
    ratio = difflib.SequenceMatcher(None, norm(got), norm(text)).ratio()
    assert ratio > 0.95, ratio
    assert len(out) > 2, "words must arrive incrementally"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or sys.argv[1] in name):
            fn()
            print("ok", name)
