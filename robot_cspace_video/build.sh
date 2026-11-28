#!/usr/bin/env bash
# Rebuild the whole film from source: voice, data, music, frames, mux.
set -euo pipefail
cd "$(dirname "$0")"
ASSETS=${ASSETS:-build/assets}
FPS=${FPS:-60}

python3 prepare_assets.py "$ASSETS"   # TTS weights from PyPI (+ graph fix)
python3 narrate.py "$ASSETS"          # narration + timeline with per-character timing
python3 data.py                       # kinematics, C-space, Dijkstra, RRT
python3 scenes.py                     # export cue times & sound-effect events
python3 qa_motion.py                  # sanity check: no unintended collisions
python3 audio.py                      # score + sfx + voice mix
python3 render.py video -o build/video_silent.mp4 --fps "$FPS"
python3 mux.py build/video_silent.mp4 build/mix.wav configuration_space.mp4
