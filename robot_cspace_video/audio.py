"""
The soundtrack, synthesised from scratch with numpy:

  * a score in D minor (pads, sub bass, plucked arpeggios, FM bells, soft
    drums) whose arrangement follows the scenes, resolving to D major at the
    end card
  * sound effects (whoosh, impact, chime, scan ticks, ...) at the cue times
  * the narration, cleaned up (EQ, compression) and placed on the timeline
  * mixing: music ducks under the voice, convolution reverb, limiter

usage: python audio.py   ->  build/mix.wav (48 kHz stereo)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

BUILD = Path(__file__).parent / "build"
SR = 48000
BPM = 92.0
BEAT = 60.0 / BPM
RNG = np.random.default_rng(2024)


# ----------------------------------------------------------------- helpers
def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def lp(x, fc, order=2):
    return sosfilt(butter(order, fc, "low", fs=SR, output="sos"), x, axis=0)


def hp(x, fc, order=2):
    return sosfilt(butter(order, fc, "high", fs=SR, output="sos"), x, axis=0)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x, axis=0)


def peaking(x, f0, gain_db, q=1.0):
    a = 10 ** (gain_db / 40)
    w0 = 2 * math.pi * f0 / SR
    alpha = math.sin(w0) / (2 * q)
    b = np.array([1 + alpha * a, -2 * math.cos(w0), 1 - alpha * a])
    aa = np.array([1 + alpha / a, -2 * math.cos(w0), 1 - alpha / a])
    from scipy.signal import lfilter
    return lfilter(b / aa[0], aa / aa[0], x, axis=0)


def pan(x, p):
    """mono -> stereo, p in [-1, 1] (equal power)"""
    a = (p + 1) * math.pi / 4
    return np.stack([x * math.cos(a), x * math.sin(a)], -1)


def env_ar(n, a, r, curve=3.0):
    """attack (s) then exponential-ish release over the rest"""
    t = np.arange(n) / SR
    att = np.clip(t / max(a, 1e-4), 0, 1)
    rel = np.exp(-curve * np.clip(t - a, 0, None) / max(r, 1e-4))
    return att * rel


def add(buf, x, t0):
    i = int(round(t0 * SR))
    if i >= len(buf):
        return
    if i < 0:
        x = x[-i:]
        i = 0
    n = min(len(x), len(buf) - i)
    buf[i:i + n] += x[:n]


def reverb_ir(seconds=2.8, decay=3.2, bright=6000, seed=1):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-decay * t)[:, None]
    ir = lp(ir, bright)
    ir[: int(0.012 * SR)] *= np.linspace(0, 1, int(0.012 * SR))[:, None]
    return ir / np.sqrt((ir ** 2).sum(0, keepdims=True))


def reverb(x, wet=0.3, ir=None):
    ir = reverb_ir() if ir is None else ir
    if x.ndim == 1:
        x = np.stack([x, x], -1)
    y = np.stack([fftconvolve(x[:, 0], ir[:, 0])[: len(x)], fftconvolve(x[:, 1], ir[:, 1])[: len(x)]], -1)
    return x * (1 - wet) + y * wet


# ----------------------------------------------------------------- instruments
_TABLE_N = 4096
_TABLES = {}


def _saw_table(nh):
    """band-limited, slightly softened sawtooth (one cycle)"""
    if nh not in _TABLES:
        x = np.arange(_TABLE_N) / _TABLE_N
        tab = sum(np.sin(2 * math.pi * h * x) / h * 0.86 ** h for h in range(1, nh + 1))
        _TABLES[nh] = tab / np.abs(tab).max()
    return _TABLES[nh]


def pad_note(f, dur, detune=0.08, bright=1.0):
    """three detuned wavetable saws (harmonics limited below ~4.5 kHz)"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    nh = int(max(3, min(16, 4500 / f * bright)))
    tab = _saw_table(nh)
    idx = np.arange(_TABLE_N)
    for d in (-detune, 0.0, detune):
        ff = f * 2 ** (d / 12)
        ph = (ff * t + RNG.uniform()) % 1.0
        out += np.interp(ph * _TABLE_N, idx, tab, period=_TABLE_N)
    return out / 3


_CACHE = {}


def pluck(f, dur=1.6, bright=1.0):
    key = ("p", round(f, 3), dur, bright)
    if key not in _CACHE:
        n = int(dur * SR)
        t = np.arange(n) / SR
        out = np.zeros(n)
        for h in range(1, 9):
            out += np.sin(2 * math.pi * f * h * t) * np.exp(-t * (2.2 + 2.8 * h / bright)) / h
        _CACHE[key] = out * np.clip(t / 0.003, 0, 1)
    return _CACHE[key]


def bell(f, dur=3.0, index=2.4, ratio=3.5):
    key = ("b", round(f, 3), dur, index, ratio)
    if key not in _CACHE:
        _CACHE[key] = _bell(f, dur, index, ratio)
    return _CACHE[key]


def _bell(f, dur, index, ratio):
    n = int(dur * SR)
    t = np.arange(n) / SR
    imod = index * np.exp(-t * 2.2)
    out = np.sin(2 * math.pi * f * t + imod * np.sin(2 * math.pi * f * ratio * t))
    out += 0.35 * np.sin(2 * math.pi * f * 2.0 * t) * np.exp(-t * 3)
    return out * np.exp(-t * 1.25) * np.clip(t / 0.002, 0, 1)


def kick(gain=1.0):
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    f = 45 + 85 * np.exp(-t * 32)
    ph = 2 * math.pi * np.cumsum(f) / SR
    return gain * (np.sin(ph) * np.exp(-t * 7.5) + 0.25 * np.exp(-t * 400) * RNG.standard_normal(n))


def hat(gain=1.0, length=0.05):
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    x = hp(RNG.standard_normal(n), 7500, 4)
    return gain * x * np.exp(-t / length * 4)


def clap(gain=1.0):
    n = int(0.3 * SR)
    t = np.arange(n) / SR
    x = bp(RNG.standard_normal(n), 900, 3500)
    e = np.exp(-t * 18) + 0.5 * np.exp(-((t - 0.012) % 0.011) * 300) * (t < 0.035)
    return gain * x * e


# ----------------------------------------------------------------- score
CHORDS = [  # (pad voicing, bass)
    ([50, 53, 57, 60, 64], 38),   # Dm9
    ([46, 50, 53, 57, 60], 34),   # Bbmaj9
    ([48, 53, 57, 64, 67], 41),   # Fmaj9
    ([52, 55, 60, 62, 67], 36),   # C(add9)/E
]
FINAL = ([50, 54, 57, 62, 64], 38)  # D major add9 - the Picardy ending
BAR = 4 * BEAT
CHORD_LEN = 2 * BAR


def level_curve(keys, n):
    t = np.arange(n) / SR
    kt = np.array([k[0] for k in keys])
    kv = np.array([k[1] for k in keys])
    return np.interp(t, kt, kv)


def score(dur, cue):
    n = int(dur * SR) + SR
    pad = np.zeros(n)
    bass = np.zeros(n)
    arp = np.zeros((n, 2))
    bells = np.zeros((n, 2))
    drums = np.zeros((n, 2))
    final_t = cue["card"] - 0.3

    # --- pads + bass, chord by chord with overlapping crossfades
    k = 0
    t = 0.0
    while t < dur:
        voicing, root = CHORDS[k % 4]
        if t >= final_t - CHORD_LEN * 0.5:
            voicing, root = FINAL
            t = final_t
        L = CHORD_LEN + 1.6 if t < final_t else dur - t + 0.5
        seg = np.zeros(int(L * SR))
        for m in voicing:
            seg += pad_note(mtof(m), L, bright=1.0 + 0.3 * (m > 56))
        e = np.minimum(1.0, np.arange(len(seg)) / (1.2 * SR))
        e = e * np.minimum(1.0, (len(seg) - np.arange(len(seg))) / (1.6 * SR))
        add(pad, seg * e / len(voicing), t)
        bseg = np.sin(2 * math.pi * mtof(root) * np.arange(int(L * SR)) / SR)
        bseg += 0.3 * np.sin(4 * math.pi * mtof(root) * np.arange(int(L * SR)) / SR)
        add(bass, bseg * e, t)
        if t >= final_t:
            break
        t += CHORD_LEN
        k += 1
    pad = lp(pad, 2600)

    # --- arrangement levels (keyframes in seconds)
    c = cue
    lv_pad = level_curve([(0, 0.0), (1.5, 0.75), (c["title0"], 0.9), (c["title1"], 0.65), (c["fold"], 0.7),
                          (c["fold"] + 3, 0.95), (c["unroll"], 0.9), (c["scan0"], 0.7), (c["dim0"], 0.85),
                          (c["end0"], 0.85), (c["card"], 1.0), (dur - 0.5, 0.0), (dur + 1, 0.0)], n)
    lv_bass = level_curve([(0, 0), (c["title1"], 0.0), (c["title1"] + 2, 0.5), (c["fold"], 0.5),
                           (c["fold"] + 1, 0.2), (c["unroll"], 0.3), (c["scan0"], 0.6), (c["dim0"], 0.6),
                           (c["dim0"] + 2, 0.3), (c["rrt0"], 0.6), (c["end0"], 0.45), (c["card"], 0.7),
                           (dur - 0.5, 0.0), (dur + 1, 0)], n)
    # arp density: 0 = off, 1 = 8ths, 2 = 16ths
    arp_keys = [(0, 1, 0.5), (c["title0"], 0, 0), (c["title1"] + 4, 1, 0.35), (c["s:ang1"], 1, 0.45),
                (c["s:cs1"], 1, 0.6), (c["fold"], 0, 0), (c["unroll"] + 1.5, 1, 0.55), (c["scan0"], 2, 0.5),
                (c["scan1"] + 1.5, 1, 0.55), (c["maze"], 2, 0.6), (c["exec1"] + 1.0, 1, 0.45),
                (c["dim0"], 0, 0), (c["rrt0"], 2, 0.6), (c["end0"], 1, 0.4), (c["card"], 0, 0)]
    drum_keys = [(c["scan0"], 1, 0.45), (c["scan1"] + 1.5, 0, 0), (c["maze"] + 1.0, 1, 0.55),
                 (c["goal"], 2, 0.7), (c["exec1"] + 1.0, 0, 0), (c["rrt_fast0"] if "rrt_fast0" in c else c["rrt0"] + 15, 2, 0.6),
                 (c["end0"], 0, 0)]
    bell_keys = [(c["fold"] - 0.5, 0.6), (c["unroll"] + 0.5, 0.0), (c["s:end3"], 0.5), (c["card"] - 0.5, 0.0)]

    def lookup(keys, t):
        cur = None
        for k_ in keys:
            if t >= k_[0]:
                cur = k_
        return cur

    # --- arpeggios
    step = BEAT / 2
    tt = 0.0
    idx = 0
    while tt < dur:
        kk = lookup(arp_keys, tt)
        if kk and kk[1] > 0 and kk[2] > 0:
            sub = 2 if kk[1] == 2 else 1
            chord = CHORDS[int(tt // CHORD_LEN) % 4][0]
            tones = sorted(set([m + 12 for m in chord] + [chord[0] + 24]))
            pattern = [0, 2, 1, 3, 2, 4, 3, 1]
            for s_ in range(sub):
                ti = tt + s_ * step / sub
                m = tones[pattern[(idx * sub + s_) % len(pattern)] % len(tones)]
                acc = 1.0 if (idx * sub + s_) % 4 == 0 else 0.72
                note = pluck(mtof(m), 1.4, bright=1.3) * acc * kk[2]
                add(arp, pan(note, 0.35 * math.sin(idx * 0.7 + s_)), ti)
        tt += step
        idx += 1

    # --- drums
    tt = 0.0
    beat_i = 0
    while tt < dur:
        kk = lookup(drum_keys, tt)
        if kk and kk[1] > 0:
            g = kk[2]
            if beat_i % 4 in (0,) or (kk[1] == 2 and beat_i % 4 == 2):
                add(drums, pan(kick(0.9 * g), 0.0), tt)
            if kk[1] == 2 and beat_i % 4 in (1, 3):
                add(drums, pan(clap(0.35 * g), 0.1), tt)
            for h in range(2):
                add(drums, pan(hat((0.22 if h else 0.13) * g), -0.3 + 0.6 * h), tt + h * BEAT / 2)
        tt += BEAT
        beat_i += 1

    # --- bells (torus section and the ending): slow pentatonic melody
    melody = [74, 77, 81, 79, 76, 74, 72, 69, 74, 81, 79, 77]
    tt = 0.0
    j = 0
    while tt < dur:
        g = np.interp(tt, [k_[0] for k_ in bell_keys], [k_[1] for k_ in bell_keys], left=0, right=0)
        if g > 0.02:
            add(bells, pan(bell(mtof(melody[j % len(melody)]), 3.5) * g * 0.5, 0.4 * math.sin(j)), tt)
            j += 1
        tt += BEAT * 2

    pad_st = np.stack([pad, pad], -1) * lv_pad[:, None] * 0.55
    # gentle stereo widening of the pad
    d = int(0.011 * SR)
    pad_st[d:, 1] = pad_st[:-d, 1]
    bass_st = np.stack([bass, bass], -1) * lv_bass[:, None] * 0.22
    music = pad_st + bass_st + arp * 0.34 + drums * 0.5 + bells * 0.38
    music = reverb(music, 0.28)
    return music[:int(dur * SR)]


# ----------------------------------------------------------------- sound effects
def sfx_render(ev):
    k = ev["kind"]
    g = ev.get("gain", 0.5)
    dur = ev.get("dur", 1.0)
    if k == "whoosh":
        n = int(dur * SR)
        t = np.arange(n) / SR
        x = RNG.standard_normal(n)
        u = np.clip(t / dur, 0, 1)
        sweep = np.sin(np.pi * (1 - u if ev.get("rev") else u)) ** 1.5
        lf = np.log2(300 + 3800 * sweep)                # swept centre (log2 Hz)
        out = np.zeros(n)
        for fc in (350, 700, 1400, 2800, 5000):
            w = np.exp(-((lf - math.log2(fc)) ** 2) / (2 * 0.55 ** 2))
            out += bp(x, fc / 1.6, min(fc * 1.6, 20000)) * w
        e = np.sin(np.pi * u) ** 2
        st = np.stack([out * e * (1 - u * 0.6), out * e * (0.4 + u * 0.6)], -1)
        return st * g * 0.8
    if k == "boom":
        n = int(3.0 * SR)
        t = np.arange(n) / SR
        f = 38 + 30 * np.exp(-t * 6)
        x = np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-t * 1.4)
        x += lp(RNG.standard_normal(n), 400) * np.exp(-t * 5) * 0.6
        return pan(x * g * 1.2, 0)
    if k == "riser":
        n = int(dur * SR)
        t = np.arange(n) / SR
        f = 200 + 1400 * (t / dur) ** 2
        x = np.sin(2 * math.pi * np.cumsum(f) / SR) * 0.3 + hp(RNG.standard_normal(n), 2000) * 0.5
        return pan(x * (t / dur) ** 2 * g, 0)
    if k == "click":
        n = int(0.15 * SR)
        t = np.arange(n) / SR
        x = np.sin(2 * math.pi * 2400 * t) * np.exp(-t * 120) + np.sin(2 * math.pi * 140 * t) * np.exp(-t * 40)
        return pan(x * g, 0.1)
    if k == "clank":
        n = int(1.6 * SR)
        t = np.arange(n) / SR
        x = np.zeros(n)
        for f, d, a in ((523, 6, 1.0), (1187, 9, 0.7), (1733, 11, 0.6), (2901, 14, 0.4), (3960, 18, 0.3)):
            x += a * np.sin(2 * math.pi * f * t + RNG.uniform(0, 6)) * np.exp(-t * d)
        x += 1.2 * np.sin(2 * math.pi * 70 * t) * np.exp(-t * 12)
        x += hp(RNG.standard_normal(n), 1500) * np.exp(-t * 35) * 0.9
        return pan(x * g * 0.7, -0.2)
    if k in ("blip", "pop"):
        n = int(0.4 * SR)
        t = np.arange(n) / SR
        f0 = 880 * ev.get("pitch", 1.0)
        if k == "pop":
            f = 300 + 700 * np.exp(-t * 30)
        else:
            f = f0 * np.ones(n)
        x = np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-t * 18)
        return pan(x * g * 0.6, 0.2)
    if k == "draw":
        n = int(dur * SR)
        t = np.arange(n) / SR
        x = bp(RNG.standard_normal(n), 2500, 7000) * (0.6 + 0.4 * np.sin(2 * math.pi * 9 * t))
        e = np.sin(np.pi * np.clip(t / dur, 0, 1))
        return pan(x * e * g * 0.25, 0.3)
    if k in ("chime", "success", "bloom"):
        notes = {"chime": [86, 90, 93], "success": [74, 78, 81, 86], "bloom": [62, 69, 74, 76, 81]}[k]
        n = int(4.0 * SR)
        out = np.zeros((n, 2))
        for i, m in enumerate(notes):
            b = bell(mtof(m), 3.5, index=1.6 if k != "bloom" else 1.0)
            if k == "bloom":
                tt = np.arange(len(b)) / SR
                b = b * np.clip(tt / 0.4, 0, 1)
            add(out, pan(b * 0.5, -0.4 + 0.8 * i / max(1, len(notes) - 1)), i * (0.07 if k != "bloom" else 0.12))
        return out * g
    if k == "drop":
        n = int(0.8 * SR)
        t = np.arange(n) / SR
        x = np.sin(2 * math.pi * (60 + 40 * np.exp(-t * 20)) * t) * np.exp(-t * 9)
        x += bp(RNG.standard_normal(n), 300, 1500) * np.exp(-t * 25) * 0.4
        return pan(x * g, 0)
    if k == "scan":
        n = int(dur * SR)
        out = np.zeros((n, 2))
        tt = 0.0
        i = 0
        while tt < dur - 0.05:
            f = 1200 + 900 * ((i * 7919) % 13) / 13
            m = int(0.04 * SR)
            ti = np.arange(m) / SR
            b = np.sin(2 * math.pi * f * ti) * np.exp(-ti * 120)
            add(out, pan(b * 0.25, ((i * 37) % 11) / 5.5 - 1), tt)
            tt += 1 / 22
            i += 1
        return out * g
    if k == "ripple":
        n = int(dur * SR)
        out = np.zeros((n, 2))
        tt = 0.0
        i = 0
        while tt < dur - 0.3:
            f = 300 + 500 * ((i * 4513) % 17) / 17
            m = int(0.3 * SR)
            ti = np.arange(m) / SR
            fr = f * (1 + 0.6 * ti / 0.3)
            b = np.sin(2 * math.pi * np.cumsum(fr) / SR) * np.exp(-ti * 14)
            add(out, pan(b * 0.3, ((i * 53) % 9) / 4.5 - 1), tt)
            tt += 0.17 + 0.08 * ((i * 31) % 5) / 5
            i += 1
        return out * g
    raise ValueError(k)


# ----------------------------------------------------------------- voice
def voice_track(dur):
    sr_v, v = wavfile.read(BUILD / "voice.wav")
    v = v.astype(np.float64)
    if v.dtype.kind == "i":
        v /= 32768.0
    v = resample_poly(v, SR, sr_v)
    v = hp(v, 75, 2)
    v = peaking(v, 220, -1.5, 0.8)       # less boom
    v = peaking(v, 3200, 2.5, 0.9)      # presence
    v = peaking(v, 9000, 1.5, 0.7)      # air
    # simple RMS compressor (feed-forward, smooth gain)
    win = int(0.03 * SR)
    rms = np.sqrt(np.convolve(v * v, np.ones(win) / win, mode="same") + 1e-9)
    thr = 0.06
    gain = np.where(rms > thr, (thr / rms) ** 0.45, 1.0)
    gain = np.convolve(gain, np.hanning(int(0.02 * SR)) / np.hanning(int(0.02 * SR)).sum(), mode="same")
    v = v * gain
    v = v / (np.abs(v).max() + 1e-9) * 0.85
    out = np.zeros(int(dur * SR))
    out[: min(len(v), len(out))] = v[: len(out)]
    st = np.stack([out, out], -1)
    st = reverb(st, 0.06, reverb_ir(1.0, 7.0, 7000, seed=3))
    return st, np.abs(out)


def duck_curve(voice_abs, depth_db=-9.0, attack=0.08, release=0.6):
    """sidechain: music gain that dips while the narrator speaks"""
    win = int(0.05 * SR)
    lvl = np.sqrt(np.convolve(voice_abs ** 2, np.ones(win) / win, mode="same"))
    speaking = (lvl > 0.02).astype(np.float64)
    # asymmetric smoothing (fast attack, slow release), decimated for speed
    hop = 240
    s = speaking[::hop]
    g = np.empty_like(s)
    a_c = math.exp(-hop / (attack * SR))
    r_c = math.exp(-hop / (release * SR))
    cur = 0.0
    for i, x in enumerate(s):
        c = a_c if x > cur else r_c
        cur = c * cur + (1 - c) * x
        g[i] = cur
    g = np.interp(np.arange(len(voice_abs)), np.arange(len(g)) * hop, g)
    return 10 ** (depth_db * g / 20)


def main():
    cue = json.loads((BUILD / "cues.json").read_text())
    events = json.loads((BUILD / "sfx.json").read_text())
    dur = cue["duration"]
    n = int(dur * SR)
    print("score ...")
    music = score(dur, cue)
    print("voice ...")
    voice, vabs = voice_track(dur)
    duck = duck_curve(vabs)
    print("sfx ...")
    fx = np.zeros((n, 2))
    for ev in events:
        add(fx, sfx_render(ev), ev["t"])
    fx = reverb(fx, 0.22, reverb_ir(2.0, 4.0, 8000, seed=5))
    mix = music * duck[:, None] * 0.55 + voice * 1.0 + fx * 0.55
    # fade in/out
    f = int(0.8 * SR)
    mix[:f] *= np.linspace(0, 1, f)[:, None]
    mix[-f:] *= np.linspace(1, 0, f)[:, None]
    # soft limiter
    peak = np.abs(mix).max()
    mix = mix / peak * 0.98
    stems = BUILD / "stems"
    stems.mkdir(exist_ok=True)
    for name, x in (("music", music * duck[:, None] * 0.55), ("voice", voice), ("fx", fx * 0.55)):
        wavfile.write(stems / f"{name}.wav", SR, (x / peak * 0.98).astype(np.float32))
    mix = np.tanh(mix * 1.15) / np.tanh(1.15)
    wavfile.write(BUILD / "mix.wav", SR, (mix * 32767 * 0.95).astype(np.int16))
    wavfile.write(BUILD / "music.wav", SR, (music / (np.abs(music).max() + 1e-9) * 32767 * 0.9).astype(np.int16))
    print("wrote", BUILD / "mix.wav", f"{dur:.1f}s")


if __name__ == "__main__":
    main()
