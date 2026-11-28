"""
Synthesize every narration line, lay them out on the timeline and save
  build/voice.wav       mono 24 kHz narration track
  build/timeline.json   absolute start/end of every line + per-char times

usage: python narrate.py <asset_dir> [--report]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from script import LINES, PHRASES, TAIL
from tts import MandarinTTS, SR

BUILD = Path(__file__).parent / "build"


def main():
    asset_dir = sys.argv[1]
    tts = MandarinTTS(asset_dir, speed=1.05)
    tts.add_phrases(PHRASES)
    if "--report" in sys.argv:
        for ln in LINES:
            print(ln["id"], tts.pinyin_report(ln["say"]).replace(" #0", "").replace("sil ", ""))
        return
    BUILD.mkdir(exist_ok=True)
    t = 0.0
    out, timeline = [], []
    for ln in LINES:
        t += ln.get("gap", 0.3)
        u = tts.synth(ln["say"])
        start = t
        timeline.append(dict(
            id=ln["id"], start=start, end=start + u.duration,
            say=ln["say"], show=ln.get("show", ln["say"]),
            chars=[(c.char, start + c.t0, start + c.t1) for c in u.chars],
        ))
        out.append((int(round(start * SR)), u.audio))
        t = start + u.duration
        print(f"{ln['id']:7s} {start:7.2f} -> {t:7.2f}  {ln['say'][:30]}")
    total = t + TAIL
    voice = np.zeros(int(total * SR) + 1, np.float32)
    for s, a in out:
        voice[s:s + len(a)] += a
    wavfile.write(BUILD / "voice.wav", SR, voice)
    (BUILD / "timeline.json").write_text(json.dumps(
        dict(duration=total, lines=timeline), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"total {total:.1f}s")


if __name__ == "__main__":
    main()
