"""Synthesise the soundtrack (guzheng-like plucks, drone, seal knocks) in sync with index.html's timeline."""
import numpy as np, wave, sys
SR = 44100; DUR = 34.0
out = np.zeros((int(SR * DUR) + SR, 2))
rng = np.random.default_rng(3)
PENT = [0, 2, 4, 7, 9]                       # G major pentatonic
def note(i, base=55.0 * 2 ** (10 / 12)):     # i-th step above G2
    o, k = divmod(i, 5); return base * 2 ** (o + PENT[k] / 12)

def add(sig, t, pan=0.0, gain=1.0):
    s = int(t * SR); e = min(len(out), s + len(sig)); sig = sig[: e - s] * gain
    out[s:e, 0] += sig * np.sqrt(0.5 * (1 - pan)); out[s:e, 1] += sig * np.sqrt(0.5 * (1 + pan))

def pluck(f, dur=3.0, bright=0.5, decay=0.996):
    """Karplus-Strong, vectorised per period, with a pitch-bend 'press' typical of guzheng."""
    p = max(2, int(SR / f)); n = int(dur * SR); y = np.zeros(n + p + 1)
    y[:p] = rng.uniform(-1, 1, p) * np.linspace(1, bright, p)
    for i in range(p, n + p, p):
        a = y[i - p: i]; b = y[i - p - 1: i - 1] if i - p - 1 >= 0 else np.r_[0, a[:-1]]
        m = min(p, n + p - i); y[i: i + m] = (0.5 * (a + b) * decay)[:m]
    y = y[p: n + p]; y *= np.exp(-np.linspace(0, 3.2, n)); return y / (np.abs(y).max() + 1e-9)

def swoosh(dur, gain=1.0):
    n = int(dur * SR); x = rng.normal(0, 1, n); spec = np.fft.rfft(x); fr = np.fft.rfftfreq(n, 1 / SR)
    spec *= np.exp(-((fr - 1800) / 1500) ** 2); x = np.fft.irfft(spec, n)
    env = np.sin(np.linspace(0, np.pi, n)) ** 2; return x / np.abs(x).max() * env * gain

def knock(f=180, dur=0.6, noise=0.4):
    n = int(dur * SR); t = np.arange(n) / SR
    body = np.sin(2 * np.pi * f * t * (1 + 0.3 * np.exp(-t * 30))) * np.exp(-t * 9)
    click = rng.normal(0, 1, n) * np.exp(-t * 80) * noise; return body + click

def gong(f=72, dur=4.0):
    n = int(dur * SR); t = np.arange(n) / SR
    s = sum(a * np.sin(2 * np.pi * f * r * t + ph) for a, r, ph in [(1, 1, 0), (.5, 2.76, 1), (.3, 5.4, 2), (.2, 8.9, .5)])
    return s * np.exp(-t * 1.3) * (1 - np.exp(-t * 200))

def gliss(t0, steps, start, up=True, span=0.6, gain=.35, pan=0):
    for k in range(steps):
        i = start + (k if up else -k); add(pluck(note(i), 2.2, .7), t0 + k * span / steps, pan + .5 * (k / steps - .5), gain)

# drone pad
tt = np.arange(len(out)) / SR
pad = sum(a * np.sin(2 * np.pi * f * tt + 0.3 * np.sin(2 * np.pi * .1 * tt)) for f, a in [(98, .5), (146.8, .35), (196, .18), (293.7, .08)])
pad *= (0.75 + 0.25 * np.sin(2 * np.pi * 0.17 * tt)) * np.clip(tt / 3, 0, 1) * np.clip((DUR - tt) / 1.8, 0, 1)
out[:, 0] += pad * .08; out[:, 1] += pad * .08

# A · ink drop
n = int(.5 * SR); t = np.arange(n) / SR
add(np.sin(2 * np.pi * np.cumsum(400 * np.exp(-t * 9) + 110) / SR) * np.exp(-t * 7), 1.1, 0, .5)
add(pluck(note(7), 4), 1.12, 0, .45)
for i, k in enumerate([0, 1, 2, None, 3, 4, 5]):
    if k is not None: add(pluck(note(10 + k), 2.5), 2.0 + i * .13, -.4 + i * .13, .22)
# B · mountains
gliss(4.4, 12, 5, True, .8, .3)
for i in range(4): add(pluck(note(12 - i), 2.6), 7.0 + i * .16, .4, .22)
for i in range(4): add(pluck(note(9 + i), 2.6), 7.7 + i * .16, -.4, .22)
add(knock(210), 8.72, -.6, .35)
# C · three lines
for j, s0 in enumerate([10.8, 12.7, 14.6]):
    root = [5, 7, 8][j]
    for k, d in enumerate([0, 2, 4]): add(pluck(note(root + d), 3.0), s0 + k * .05, (k - 1) * .3, .3)
    gliss(s0 + .35, 5, root + 5, True, .35, .14)
# D · scrolls
for i in range(3):
    st = 16.6 + i * .3; add(swoosh(1.2, .12), st, (i - 1) * .6); add(pluck(note(3 + i * 2), 3), st + 1.0, (i - 1) * .6, .3)
    add(knock(240, .4), st + 1.82, (i - 1) * .6, .25)
add(pluck(note(10), 3), 18.9, 0, .2); add(pluck(note(12), 3), 19.3, 0, .18)
# E · finale
gliss(22.2, 10, 14, False, .7, .25)
add(swoosh(1.6, .16), 22.8)
for k, i in enumerate([5, 7, 9, 10, 12, 14]): add(pluck(note(i), 4), 24.6 + k * .11, -.5 + k * .2, .28)
add(gong(), 25.4, 0, .5); add(knock(120, .8, .6), 25.4, 0, .35)
for k, i in enumerate([12, 14, 15, 17]): add(pluck(note(i), 3.5, .4), 26.0 + k * .35, .3 - k * .2, .14)
add(pluck(note(5), 6, .3), 30.5, 0, .2); add(pluck(note(10), 6, .3), 30.5, 0, .15)

# reverb (FFT convolution with decaying noise IR)
ir_n = int(2.8 * SR); irt = np.arange(ir_n) / SR
ir = rng.normal(0, 1, (ir_n, 2)) * np.exp(-irt * 2.4)[:, None]; ir[:int(.012 * SR)] = 0; ir /= np.sqrt((ir ** 2).sum(0))
L = len(out) + ir_n; N = 1 << (L - 1).bit_length()
wet = np.stack([np.fft.irfft(np.fft.rfft(out[:, c], N) * np.fft.rfft(ir[:, c], N), N)[:len(out)] for c in range(2)], 1)
mix = out * .75 + wet * .55
mix = mix[: int(SR * DUR)]; mix *= np.clip((DUR - np.arange(len(mix)) / SR) / 1.5, 0, 1)[:, None]
mix = np.tanh(mix / np.abs(mix).max() * 1.2) * .89
with wave.open(sys.argv[1] if len(sys.argv) > 1 else 'soundtrack.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype('<i2').tobytes())
print('ok')
