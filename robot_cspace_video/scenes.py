"""
Scene choreography: everything that happens on screen, keyed to the
narration timeline (cues come from the real TTS durations).

render(ctx, t) draws one frame.  SFX is the list of sound-effect events
that the audio mixer uses, derived from the very same cue times.
"""
import math

import cairo
import numpy as np

import cspace_view as CV
import data as DATA
import icons as IC
import robot as R
import robot3d as RB3
import three_d as T3
import world as WD
from engine import *
from timeline import Timeline

TL = Timeline()
D = DATA.load()
ARM = WD.ARM
QS, QG = np.array(D["q_start"]), np.array(D["q_goal"])
PATH = D["path"]
DUR = TL.duration
s, e, at = TL.s, TL.e, TL.at
TAU = 2 * math.pi


def rad(*a):
    return np.radians(np.array(a, float))


SFX = []


def sfx(t, kind, **kw):
    SFX.append(dict(t=float(t), kind=kind, **kw))


# ====================================================================== tracks
def interp(a, b, u):
    if hasattr(a, "lerp"):
        return a.lerp(b, u)
    if isinstance(a, tuple):
        return tuple(x + (y - x) * u for x, y in zip(a, b))
    return a + (b - a) * u


class Track:
    def __init__(self, *keys, fn=smooth):
        self.k = sorted(keys, key=lambda kv: kv[0])
        self.fn = fn

    def __call__(self, t):
        k = self.k
        if t <= k[0][0]:
            return k[0][1]
        for (t0, v0), (t1, v1) in zip(k, k[1:]):
            if t <= t1:
                u = self.fn((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
                return interp(v0, v1, u)
        return k[-1][1]


def make_warp(keys, smooth_win=0.08, ease_frac=0.10):
    """monotone time warp passing (approximately) through (u_time, u_path)
    keys.  Built from a smoothed velocity profile with zero velocity at both
    ends, so the arm starts and stops gently."""
    ku = np.array([k[0] for k in keys], float)
    kv = np.array([k[1] for k in keys], float)
    x = np.linspace(0, 1, 2001)
    vel = np.gradient(np.interp(x, ku, kv), x)
    w = max(3, int(smooth_win * 2000))
    ker = np.hanning(w)
    ker /= ker.sum()
    vel = np.convolve(np.pad(vel, (w, w), mode="edge"), ker, mode="same")[w:-w]
    env = np.clip(np.minimum(x, 1 - x) / ease_frac, 0, 1)
    vel = vel * env * env * (3 - 2 * env)
    ys = np.concatenate([[0.0], np.cumsum((vel[1:] + vel[:-1]) / 2 * np.diff(x))])
    ys /= ys[-1]
    return lambda u: float(np.interp(u, x, ys))


class Motion:
    """piecewise joint-space motion of the arm over the whole video"""

    def __init__(self, q0):
        self.segs = []
        self.end = np.array(q0, float)
        self.q0 = self.end.copy()

    def _add(self, t0, t1, f):
        qe = np.array(f(1.0), float)
        self.segs.append((t0, t1, f, qe))
        self.end = qe
        return self

    def to(self, t0, t1, q1, fn=ease_in_out, shortest=True):
        a = self.end.copy()
        b = np.array(q1, float)
        if shortest:
            b = a + R.wrap(b - a)
        return self._add(t0, t1, lambda u, a=a, b=b: a + (b - a) * fn(u))

    def follow(self, t0, t1, qs, warp=None):
        qs = np.asarray(qs, float)
        off = self.end - qs[0]
        off = off - R.wrap(off)
        qs = qs + off
        n = len(qs)

        def f(u, qs=qs):
            if warp:
                u = warp(u)
            x = min(max(u, 0.0), 1.0) * (n - 1)
            i = min(n - 2, int(x))
            fr = x - i
            return qs[i] + (qs[i + 1] - qs[i]) * fr
        return self._add(t0, t1, f)

    def spline(self, t0, t1, wps, fn=ease_in_out):
        """Catmull-Rom spline through waypoints (degrees), constant speed with
        eased ends"""
        pts = [self.end] + [np.radians(np.array(w, float)) for w in wps]
        for i in range(1, len(pts)):
            pts[i] = pts[i - 1] + R.wrap(pts[i] - pts[i - 1])
        P = np.array(pts)
        ext = np.vstack([P[0], P, P[-1]])
        smp = []
        for i in range(len(P) - 1):
            p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            for u in np.linspace(0, 1, 40, endpoint=False):
                smp.append(0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                                  + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
        smp.append(P[-1])
        return self.follow(t0, t1, R.resample(np.array(smp), 500), warp=fn)

    def func(self, t0, t1, fq):
        return self._add(t0, t1, lambda u: np.array(fq(t0 + u * (t1 - t0)), float))

    def jump(self, t, q):
        q = np.array(q, float)
        return self._add(t, t, lambda u, q=q: q)

    def __call__(self, t):
        q = self.q0
        for t0, t1, f, qe in self.segs:
            if t < t0:
                return q
            if t <= t1:
                return f((t - t0) / (t1 - t0) if t1 > t0 else 1.0)
            q = qe
        return q


# ====================================================================== layouts
FULL = WD.View(960, 624, 300)
OPEN0 = WD.View(1010, 380, 560)
ANGV = WD.View(700, 640, 330)
SPLIT = WD.View(500, 668, 212)
CARD_FULL = (0.0, 0.0, float(W), float(H), 0.0)
CARD_LEFT = (40.0, 96.0, 900.0, 808.0, 18.0)
P_SPLIT = CV.Panel(1110, 136, 690)
P_CENTER = CV.Panel(585, 64, 740)

# ---------------------------------------------------------------------- key times
T = {}
T["title0"] = e("intro3") + 0.35
T["title1"] = s("prob1") - 0.25
T["fold"] = at("tor4", "先卷成")
T["bend"] = at("tor4", "再把圆筒")
T["unroll"] = e("tor5") + 0.5
T["scan0"] = at("obs2", "检查一遍") - 0.2
T["scan1"] = at("obs3", "十三万", end=True) + 0.4
T["maze"] = s("plan3")
T["wave0"] = at("plan4", "从起点出发")
T["wrap"] = at("plan5", "下边缘消失")
T["goal"] = at("plan6", "到达终点", end=True)
T["path0"] = at("plan6", "往回找")
T["path1"] = at("plan6", "最短的路径", end=True)
T["exec0"] = at("plan7", "机械臂先") - 0.3
T["exec1"] = at("plan7", "放到架子上", end=True) + 0.2
T["dim0"] = s("dim1") - 0.55
T["rrt0"] = s("rrt1") - 0.6
T["end0"] = s("end1") - 1.0
T["card"] = e("end3") + 0.6

# ====================================================================== arm motion
M = Motion(QS)
M.follow(1.3, 10.6, PATH, warp=make_warp([(0, 0), (0.35, 0.36), (0.6, 0.52), (1, 1)]))
T["place1"] = 10.9
M.jump(T["title0"] + 1.0, QS)

# --- scene 1: straight-line hand motion that fails
cart = D["cart_q"][: D["cart_hit"] + 1]
T["cart0"] = e("prob2") + 0.15
T["hit1"] = T["cart0"] + 1.75
M.follow(T["cart0"], T["hit1"], cart, warp=lambda u: u ** 1.45)
T["back1"] = s("prob4") + 0.1
M.follow(T["back1"], T["back1"] + 1.7, cart[::-1], warp=ease_in_out)

# --- scene 2: joint angles
QA = rad(48, -78)
M.to(s("ang1") + 0.5, s("ang1") + 2.8, QA)
T["pwm0"] = at("ang2", "脉冲越宽")
T["pwm1"] = at("ang2", "转得越多", end=True) + 0.4


def pwm_ms(t):
    return 1.0 + 1.2 * ease_in_out(ramp(t, T["pwm0"], T["pwm1"]))


def servo_deg(t):
    return (pwm_ms(t) - 0.5) / 2.0 * 180.0


M.func(T["pwm0"], T["pwm1"], lambda t: (QA[0], QA[1] + math.radians(0.55 * (servo_deg(t) - 45))))
q_ = M.end.copy()
t31 = at("ang3", "西塔一")
M.func(t31 - 0.2, t31 + 2.6, lambda t, q=q_: (q[0] + math.radians(22) * math.sin(TAU * (t - t31 + 0.2) / 2.8), q[1]))
t32 = at("ang3", "西塔二")
M.func(t32 - 0.2, t32 + 2.6, lambda t, q=q_: (q[0], q[1] + math.radians(30) * math.sin(TAU * (t - t32 + 0.2) / 2.8)))
t4 = s("ang4") + 0.2
M.func(t4, s("cs2"), lambda t, q=q_: (q[0] + math.radians(16) * math.sin(0.9 * (t - t4)),
                                      q[1] + math.radians(24) * math.sin(1.35 * (t - t4))))

# --- scene 3: configuration space (all demo motions keep 25 < theta1 < 155 deg,
# where no theta2 can touch the floor or the pedestal; checked by qa_motion.py)
M.spline(s("cs2") + 0.9, s("cs3") - 0.1, [(95, -30), (122, -95), (72, -132), (55, -60)])
T["drag0"] = at("cs3", "图上的") - 0.1
T["drag1"] = e("cs3") + 1.1
M.spline(T["drag0"], T["drag1"], [(80, 12), (122, -18), (104, -92), (62, -72)])
t6 = at("cs5", "挥动") - 0.2
M.spline(t6, e("cs5") + 0.7, [(140, -12), (42, -138), (112, 62), (88, -40)])

# --- scene 4: wrap-around
M.to(s("tor1") + 0.1, s("tor1") + 2.3, rad(148, -40))
T["w180"] = at("tor2", "正一百八十度", end=True)
M.to(s("tor2") + 0.2, T["w180"], rad(180, -40), shortest=False)
T["wm180"] = at("tor2", "负一百八十度", end=True)
M.to(T["w180"] + 0.15, T["wm180"], rad(212, -40), shortest=False)
T["lr"] = at("tor3", "左边缘和右边缘")
M.to(T["lr"] - 0.2, T["lr"] + 2.5, rad(100, 140), shortest=False)     # back across theta1 = 180
T["tb"] = at("tor3", "上边缘和下边缘")
M.to(T["tb"] - 0.2, T["tb"] + 2.5, rad(100, 222), shortest=False)     # across theta2 = 180
q_ = M.end.copy()
T["wind0"] = s("tor5") - 0.4
M.func(T["wind0"], T["unroll"] - 0.2,
       lambda t, q=q_: (q[0] + math.radians(48) * math.sin(0.9 * (t - T["wind0"])),
                        q[1] + math.radians(100) * (t - T["wind0"])))
QN = rad(60, -100)
M.to(T["unroll"], T["unroll"] + 1.4, QN)

# --- scene 5: probe into the box region
q_in = QN + 0.8 * (rad(20, -118) - QN)
T["probe0"] = at("obs6", "进入")
M.to(T["probe0"] - 0.2, T["probe0"] + 1.5, q_in)
M.to(T["probe0"] + 2.3, T["probe0"] + 3.6, QN)

# --- scene 6: planning
M.to(s("plan1") + 0.1, s("plan1") + 1.9, QS)
jq = D["joint_q"][: D["joint_hit"] + 1]
T["jl0"] = at("plan2", "走一条直线")
T["hit3"] = at("plan2", "吊灯的区域") + 0.15
M.follow(T["jl0"], T["hit3"], jq)                               # constant speed = "匀速"
M.follow(e("plan2") + 0.4, e("plan2") + 1.7, jq[::-1], warp=ease_in_out)
i_fold = int(np.argmax(PATH[:, 1] < -math.pi)) / (len(PATH) - 1)
i_lamp = int(np.argmax(PATH[:, 0] > math.radians(71))) / (len(PATH) - 1)
tf, tl_, tp = at("plan7", "收起来", end=True), at("plan7", "钻过去"), T["exec1"]
span = tp - T["exec0"]
M.follow(T["exec0"], tp, PATH, warp=make_warp([(0, 0), ((tf - T["exec0"]) / span, i_fold),
                                               ((tl_ - T["exec0"]) / span, i_lamp), (1, 1)]))
T["place2"] = tp + 0.25


def collision_time(t0, t1, step=1 / 120):
    for t in np.arange(t0, t1, step):
        q = M(t)
        if ARM.collides(q[0], q[1]):
            return float(t)
    return None


T["hit2"] = collision_time(T["probe0"] - 0.2, T["probe0"] + 2.0) or T["probe0"] + 1.0


def part_placed(t):
    return (T["place1"] <= t < T["title0"] + 1.0) or t >= T["place2"]


def grip_open(t):
    a = ramp(t, T["place1"] - 0.1, T["place1"] + 0.35) * (t < T["title0"] + 1.0)
    b = ramp(t, T["place2"] - 0.1, T["place2"] + 0.35)
    return max(a, b)


# ====================================================================== layout tracks
VIEW = Track(
    (0.0, OPEN0), (2.0, OPEN0), (9.5, FULL),
    (s("ang1") + 0.3, FULL), (s("ang1") + 2.8, ANGV),
    (at("cs1", "画一张图") - 0.4, ANGV), (at("cs1", "画一张图") + 1.4, SPLIT),
)
CARD = Track(
    (0.0, CARD_FULL), (at("cs1", "画一张图") - 0.4, CARD_FULL), (at("cs1", "画一张图") + 1.4, CARD_LEFT),
)
WS_ALPHA = Track(
    (0.0, 0.0), (0.9, 1.0),
    (T["title0"], 1.0), (T["title0"] + 0.7, 0.0), (T["title1"] - 0.5, 0.0), (T["title1"] + 0.4, 1.0),
    (at("tor4", "粘起来") - 0.4, 1.0), (at("tor4", "粘起来") + 0.4, 0.0),
    (T["unroll"] + 1.7, 0.0), (T["unroll"] + 2.6, 1.0),
    (T["maze"] + 0.2, 1.0), (T["maze"] + 1.2, 0.0),
    (T["exec0"] - 1.6, 0.0), (T["exec0"] - 0.6, 1.0),
    (T["dim0"] - 0.8, 1.0), (T["dim0"] - 0.05, 0.0),
)
OBS_HIDE = Track((0.0, 1.0), (s("ang1") + 0.3, 1.0), (s("ang1") + 1.6, 0.0),
                 (s("obs1") - 0.1, 0.0), (s("obs1") + 1.6, 1.0))
PANEL_A = Track(
    (0.0, 0.0), (at("cs1", "画一张图") - 0.2, 0.0), (at("cs1", "画一张图") + 0.6, 1.0),
    (T["dim0"] - 0.8, 1.0), (T["dim0"] - 0.05, 0.0), (T["rrt0"], 0.0), (T["rrt0"] + 0.9, 1.0),
    (T["end0"], 1.0), (T["end0"] + 0.9, 0.0),
)
PANEL_G = Track(
    (0.0, P_SPLIT), (T["maze"] + 0.3, P_SPLIT), (T["maze"] + 1.6, P_CENTER),
    (T["exec0"] - 1.6, P_CENTER), (T["exec0"] - 0.4, P_SPLIT),
    (T["rrt0"] - 0.1, P_CENTER),
)
SCAN = Track((T["scan0"], 0.0), (T["scan1"], 1.0), fn=lambda x: x)
COBS_A = Track((0.0, 0.0), (T["scan0"] - 0.1, 0.0), (T["scan0"], 1.0))
MAZE = Track((T["maze"] + 0.6, 0.0), (T["maze"] + 1.8, 1.0), (T["exec0"] - 1.6, 1.0), (T["exec0"] - 0.4, 0.0),
             (T["rrt0"], 1.0))
D_WAVE = Track((T["wave0"], 0.0), (T["wrap"] + 0.2, 59.0), (T["goal"], float(D["goal_dist"])),
               (T["goal"] + 2.6, 232.0), fn=lambda x: x)
WAVE_A = Track((T["wave0"] - 0.1, 0.0), (T["wave0"], 1.0), (T["path1"], 1.0), (T["path1"] + 1.2, 0.35),
               (T["exec0"] - 0.6, 0.35), (T["exec0"] + 0.4, 0.0))


# ====================================================================== sfx timeline
sfx(0.4, "riser", dur=1.4, gain=0.25)
sfx(T["title0"] + 0.25, "whoosh", dur=1.1, gain=0.5)
sfx(T["title0"] + 0.95, "boom", gain=0.55)
sfx(T["place1"] + 0.05, "click", gain=0.5)
sfx(T["hit1"], "clank", gain=0.8)
sfx(at("prob1", "零件"), "blip", gain=0.35, pitch=1.0)
sfx(at("prob1", "左边的架子上"), "blip", gain=0.35, pitch=1.25)
sfx(at("ang2", "舵机") + 0.1, "pop", gain=0.4)
sfx(at("cs1", "画一张图"), "draw", dur=1.2, gain=0.35)
sfx(at("cs4", "构型空间"), "chime", gain=0.45)
sfx(T["w180"] + 0.05, "blip", gain=0.4, pitch=1.5)
sfx(T["fold"], "whoosh", dur=1.6, gain=0.5)
sfx(T["bend"], "whoosh", dur=2.0, gain=0.5)
sfx(T["bend"] + 2.2, "bloom", gain=0.5)
sfx(T["unroll"], "whoosh", dur=1.4, gain=0.35, rev=True)
sfx(s("obs1") + 0.2, "drop", gain=0.45)
sfx(T["scan0"], "scan", dur=T["scan1"] - T["scan0"], gain=0.3)
sfx(T["scan1"], "chime", gain=0.4)
sfx(T["hit2"], "clank", gain=0.55)
sfx(at("plan1", "起点"), "blip", gain=0.35, pitch=1.0)
sfx(at("plan1", "终点"), "blip", gain=0.35, pitch=1.5)
sfx(T["hit3"], "clank", gain=0.7)
sfx(T["maze"] + 0.4, "whoosh", dur=1.3, gain=0.35)
sfx(T["wave0"], "ripple", dur=T["goal"] - T["wave0"], gain=0.28)
sfx(T["goal"], "chime", gain=0.6)
sfx(T["path0"], "draw", dur=1.4, gain=0.35)
sfx(T["place2"], "click", gain=0.5)
sfx(T["place2"] + 0.25, "success", gain=0.5)
sfx(T["dim0"] + 0.4, "whoosh", dur=1.3, gain=0.4)
sfx(at("dim3", "一万亿个") - 0.4, "riser", dur=1.4, gain=0.3)
sfx(T["rrt0"] + 0.3, "whoosh", dur=1.2, gain=0.35)
sfx(T["end0"] + 0.3, "whoosh", dur=1.2, gain=0.35)
sfx(T["card"] + 0.2, "boom", gain=0.4)


# ====================================================================== helpers
def shake(t):
    dx = dy = 0.0
    for key, amp in (("hit1", 14), ("hit2", 8), ("hit3", 12)):
        th = T.get(key)
        if th is None or t < th:
            continue
        u = t - th
        if u < 0.9:
            k = amp * math.exp(-u * 7)
            dx += k * math.sin(u * 63)
            dy += k * math.cos(u * 51)
    return dx, dy


def hit_state(q, t):
    """which links touch which *visible* obstacle (real geometry)"""
    contacts = ARM.link_contacts(q[0], q[1])
    vis = OBS_HIDE(t)
    l1 = l2 = False
    kinds = set()
    for k, h in enumerate(contacts):
        kind = ARM.obstacles[k].kind
        if kind in ("box", "shelf", "lamp", "wall") and vis < 0.5:
            continue
        if any(h):
            kinds.add(kind)
            l1 |= bool(h[0])
            l2 |= bool(h[1])
    return l1, l2, kinds


def sparks(ctx, x, y, t0, t, color=None, n=18):
    u = t - t0
    if u < 0 or u > 0.9:
        return
    color = color or hexc("#FFD166")
    for k in range(n):
        ang = (k * 2.39996) % TAU
        sp = 140 + (k * 37) % 160
        px = x + math.cos(ang) * sp * u
        py = y + math.sin(ang) * sp * u + 260 * u * u
        set_color(ctx, color, max(0.0, 1 - u / 0.9))
        circle(ctx, px, py, 3.2 * (1 - u / 0.9) + 0.8)
        ctx.fill()
    g = cairo.RadialGradient(x, y, 0, x, y, 90)
    g.add_color_stop_rgba(0, 1, 0.95, 0.85, 0.9 * max(0, 1 - u / 0.35))
    g.add_color_stop_rgba(1, 1, 0.4, 0.3, 0)
    ctx.set_source(g)
    circle(ctx, x, y, 90)
    ctx.fill()


def trail_q(t, length, n=70, t_min=None):
    ts = np.linspace(t - length, t, n)
    if t_min is not None:
        ts = ts[ts >= t_min]
    if len(ts) < 2:
        return None
    return np.array([M(x) for x in ts])


def card_frame(ctx, card, alpha, title=None, title_a=0.0):
    x, y, w, h, r = card
    if r < 0.5:
        return
    a = ramp(r, 0, 18)
    rounded_rect(ctx, x, y, w, h, r)
    set_color(ctx, hexc("#9FB2D6"), 0.35 * a * alpha)
    ctx.set_line_width(1.5)
    ctx.stroke()
    if title and title_a > 0:
        text(ctx, title, x + 24, y + 44, 28, SANS_MED, C["muted"], title_a * a * alpha)


# ====================================================================== workspace layer
def draw_workspace(ctx, t):
    wa = WS_ALPHA(t)
    if wa <= 0.01:
        return
    v = VIEW(t)
    sx, sy = shake(t)
    v = v.shifted(sx, sy)
    card = CARD(t)
    q = M(t)
    ctx.save()
    x, y, w, h, r = card
    rounded_rect(ctx, x, y, w, h, r)
    ctx.clip()
    ctx.push_group()
    if r > 0.5:
        rounded_rect(ctx, x, y, w, h, r)
        set_color(ctx, hexc("#08101C"), 0.65 * ramp(r, 0, 18))
        ctx.fill()

    oh = OBS_HIDE(t)
    l1, l2, kinds = hit_state(q, t)
    # obstacle alphas (+ drop-in animation when they come back)
    alpha = {k: oh for k in ("box", "shelf", "lamp", "wall")}
    alpha.update(floor=1.0, pedestal=1.0)
    glow, flash = {}, {}
    # highlights in scene 5
    hl = obstacle_highlight(t)
    for k, val in hl.items():
        if k == "_dim":
            continue
        glow[k] = val
    dim = hl.get("_dim", 0.0)
    for k in alpha:
        if dim > 0 and hl.get(k, 0) < 0.5 and k not in ("wall",):
            alpha[k] *= 1 - 0.65 * dim
    for k in kinds:
        flash[k] = 1.0
    drop = 1 - ease_out(ramp(t, s("obs1") - 0.1, s("obs1") + 1.4))
    if 0 < drop < 1 and t > s("obs1") - 0.2:
        ctx.save()
        ctx.translate(0, -drop * 120)
        WD.draw_environment(ctx, v, {**alpha, "floor": 0, "pedestal": 0}, glow, flash)
        ctx.restore()
        WD.draw_obstacle(ctx, v, "floor", 1.0, glow.get("floor", 0), flash.get("floor", 0))
        WD.draw_obstacle(ctx, v, "pedestal", 1.0, glow.get("pedestal", 0), flash.get("pedestal", 0))
    else:
        WD.draw_environment(ctx, v, alpha, glow, flash, light=oh)

    # --- scene-specific overlays under the arm
    ws_overlays_under(ctx, v, t, q)

    # --- the arm
    arm_a = 1.0 - window(t, T["scan0"] - 0.3, T["scan0"] + 0.2, T["scan1"] + 0.3, T["scan1"] + 0.9)
    placed = part_placed(t)
    rings = (window(t, at("prob1", "两个关节") - 0.1, at("prob1", "两个关节") + 0.3, at("prob1", "两个关节") + 1.8,
                    at("prob1", "两个关节") + 2.4)
             + window(t, at("ang2", "每个关节") - 0.1, at("ang2", "每个关节") + 0.3, e("ang2"), e("ang2") + 0.6)
             + window(t, t31 - 0.2, t31 + 0.3, 1e9, 1e9 + 1) * (t < s("tor1")),
             window(t, at("prob1", "两个关节") - 0.1, at("prob1", "两个关节") + 0.3, at("prob1", "两个关节") + 1.8,
                    at("prob1", "两个关节") + 2.4)
             + window(t, at("ang2", "每个关节") - 0.1, at("ang2", "每个关节") + 0.3, e("ang2"), e("ang2") + 0.6)
             + window(t, t32 - 0.2, t32 + 0.3, 1e9, 1e9 + 1) * (t < s("tor1")))
    hit = (1.0 if l1 else 0.0, 1.0 if l2 else 0.0)
    if arm_a > 0.01:
        WD.draw_arm(ctx, v, q, alpha=arm_a, hit=hit, part=not placed,
                    rings=(min(1, rings[0]), min(1, rings[1])), grip_open=grip_open(t))
    if placed:
        WD.draw_part(ctx, v, R.GOAL_TIP, math.pi, 1.0)
    ws_overlays_over(ctx, v, t, q)
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(wa)
    ctx.restore()
    card_frame(ctx, card, wa, "真实世界", ramp(t, at("cs1", "画一张图") + 0.6, at("cs1", "画一张图") + 1.4))


def obstacle_highlight(t):
    out = {}
    tb = at("obs4", "方方正正的箱子")
    t_end = e("obs5") + 0.3
    if tb - 0.3 < t < t_end + 0.6:
        dim = window(t, tb - 0.3, tb + 0.2, t_end, t_end + 0.6)
        out["_dim"] = dim
        out["box"] = window(t, tb - 0.2, tb + 0.3, at("obs5", "地面") - 0.3, at("obs5", "地面"))
        for k, word in (("floor", "地面"), ("shelf", "架子"), ("lamp", "吊灯")):
            tk = at("obs5", word)
            out[k] = window(t, tk - 0.15, tk + 0.25, tk + 1.1, tk + 1.6)
        ta = at("obs5", "奇形怪状")
        for k in ("floor", "pedestal", "box", "shelf", "lamp"):
            out[k] = max(out.get(k, 0), window(t, ta - 0.2, ta + 0.3, t_end, t_end + 0.6))
    return out


def ws_overlays_under(ctx, v, t, q):
    # cold open: stroboscopic ghosts of the motion
    if t < T["title0"] + 0.5:
        ga = window(t, 1.3, 2.0, 10.2, 12.5)
        if ga > 0.01:
            for k in range(14, 0, -1):
                tq = t - k * 0.32
                if tq < 1.3:
                    continue
                WD.draw_arm(ctx, v, M(tq), alpha=0.11 * ga * (1 - k / 15), ghost=True, color=C["t2"])
    # scene 6: path execution ghosts
    if T["exec0"] - 0.2 < t < T["dim0"]:
        ga = window(t, T["exec0"], T["exec0"] + 0.5, T["exec1"] + 1.5, T["exec1"] + 2.5)
        for k in range(16, 0, -1):
            tq = t - k * 0.28
            if tq < T["exec0"]:
                continue
            WD.draw_arm(ctx, v, M(tq), alpha=0.10 * ga * (1 - k / 17), ghost=True, color=C["path"])
    # scene 1: target ghost + straight line
    if T["title1"] - 0.5 < t < s("ang1") + 1.0:
        a = window(t, at("prob1", "左边的架子上") - 0.2, at("prob1", "左边的架子上") + 0.4, s("ang1"), s("ang1") + 0.8)
        WD.draw_part(ctx, v, R.GOAL_TIP, math.pi, a, dashed=True)
        if a > 0.01:
            text(ctx, "目标", *v.p(R.GOAL_TIP[0], R.GOAL_TIP[1] + 0.17), 26, SANS_MED, C["part"], a,
                 align="center")
        la = window(t, at("prob2", "一条直线") - 0.2, at("prob2", "一条直线") + 0.6, s("prob4"), s("prob4") + 0.6)
        if la > 0.01:
            p0 = v.p(*R.START_TIP)
            p1 = v.p(*R.GOAL_TIP)
            pr = ease_out(ramp(t, at("prob2", "一条直线") - 0.2, at("prob2", "一条直线") + 0.8))
            dashed_line(ctx, p0, (p0[0] + (p1[0] - p0[0]) * pr, p0[1] + (p1[1] - p0[1]) * pr),
                        C["text"], 2.5, (12, 9), 0.75 * la, offset=-t * 40)
    # scene 5: the scanning fan
    if T["scan0"] - 0.3 < t < T["scan1"] + 0.9:
        fa = window(t, T["scan0"] - 0.3, T["scan0"] + 0.2, T["scan1"] + 0.1, T["scan1"] + 0.8)
        sc = SCAN(t)
        t1 = -math.pi + sc * TAU
        lab = D["lab"]
        n = lab.shape[0]
        i1 = int(min(n - 1, max(0, (t1 + math.pi) / TAU * n)))
        e1 = v.p(ARM.L1 * math.cos(t1), ARM.L1 * math.sin(t1))
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for hit_pass in (False, True):
            for k in range(0, n, 6):
                hitk = lab[k, i1] > 0
                if hitk != hit_pass:
                    continue
                t2 = R.cell_angle(k, n)
                ex, ey = ARM.L1 * math.cos(t1), ARM.L1 * math.sin(t1)
                tip = v.p(ex + ARM.L2 * math.cos(t1 + t2), ey + ARM.L2 * math.sin(t1 + t2))
                ctx.move_to(*e1)
                ctx.line_to(*tip)
            ctx.set_line_width(3.0 if hit_pass else 2.0)
            set_color(ctx, C["hit"] if hit_pass else C["t2"], (0.42 if hit_pass else 0.22) * fa)
            ctx.stroke()
        ctx.move_to(*v.p(0, 0))
        ctx.line_to(*e1)
        ctx.set_line_width(2 * ARM.r1 * v.s)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        set_color(ctx, C["t1"], 0.75 * fa)
        ctx.stroke()


def ws_overlays_over(ctx, v, t, q):
    # labels in scene 1
    a = window(t, at("prob1", "零件") - 0.2, at("prob1", "零件") + 0.4, s("prob2"), s("prob2") + 0.5)
    if a > 0.01:
        px, py = v.p(R.START_TIP[0] + 0.30, R.START_TIP[1] + 0.12)
        label_box(ctx, "零件", px, py, 26, C["part"], a)
    # collision callouts
    if T["hit1"] - 0.05 < t < s("prob4") + 0.6:
        a = window(t, T["hit1"], T["hit1"] + 0.15, s("prob4"), s("prob4") + 0.5)
        cx, cy = v.p(*WD.contact_point(M(T["hit1"]), kinds=("shelf",)))
        sparks(ctx, cx, cy, T["hit1"], t)
        pulse = 0.5 + 0.5 * math.sin(t * 10)
        circle(ctx, cx, cy, 26 + 6 * pulse)
        ctx.set_line_width(3)
        set_color(ctx, C["hit"], a)
        ctx.stroke()
        label_box(ctx, "碰撞！", cx - 90, cy + 70, 28, C["hit"], a)
        # the hand has not reached the target yet
        a2 = window(t, at("prob3", "手还没到") - 0.1, at("prob3", "手还没到") + 0.3, s("prob4"), s("prob4") + 0.5)
        if a2 > 0.01:
            _, _, tip, _ = WD.arm_points(M(T["hit1"]))
            p0 = v.p(*tip)
            p1 = v.p(*R.GOAL_TIP)
            dashed_line(ctx, p0, p1, C["part"], 2, (6, 6), a2)
            text(ctx, "手还没到", (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 - 18, 24, SANS_MED, C["part"], a2,
                 align="center")
    for key, kind in (("hit2", "box"), ("hit3", "lamp")):
        th = T[key]
        if th - 0.05 < t < th + 1.6:
            cx, cy = v.p(*WD.contact_point(M(th), kinds=(kind,)))
            sparks(ctx, cx, cy, th, t)
    # prob4: whole arm envelope highlight
    tp = at("prob4", "而是整条手臂")
    a = window(t, tp - 0.2, tp + 0.4, e("prob4") + 0.4, e("prob4") + 1.1)
    if a > 0.01:
        e_, wrist, tip, d = WD.arm_points(q)
        sweep = ramp(t, tp - 0.2, tp + 1.0)
        for p0, p1, r, k in (((0, 0), e_, ARM.r1, 0), (e_, tip, ARM.r2, 1)):
            if sweep < k * 0.45:
                continue
            capsule(ctx, v.p(*p0), v.p(*p1), (r + 0.035) * v.s)
            ctx.save()
            ctx.set_dash([8, 6], -t * 30)
            ctx.set_line_width(2.5)
            set_color(ctx, C["hit"], a)
            ctx.stroke()
            ctx.restore()
    ta = at("prob4", "不只是手")
    a = window(t, ta - 0.2, ta + 0.3, tp - 0.1, tp + 0.4)
    if a > 0.01:
        _, _, tip, _ = WD.arm_points(q)
        x, y = v.p(*tip)
        circle(ctx, x, y, 0.16 * v.s)
        ctx.set_line_width(3)
        set_color(ctx, C["part"], a)
        ctx.stroke()
    # scene 2 & 3: joint angles
    a1 = window(t, t31 - 0.3, t31 + 0.3, s("tor1"), s("tor1") + 0.6)
    a2 = window(t, t32 - 0.3, t32 + 0.3, s("tor1"), s("tor1") + 0.6)
    if a1 > 0.01 or a2 > 0.01:
        WD.angle_arcs(ctx, v, q, a1, a2, size=v.s / 300)
    # torus scene: theta1 = +-180 callout
    a = window(t, T["w180"] - 0.4, T["w180"], T["wm180"] + 0.8, T["wm180"] + 1.4)
    if a > 0.01:
        x, y = v.p(-0.55, 0.32)
        label_box(ctx, "θ₁ = ±180°", x, y, 28, C["t1"], a, family=LATIN)


# ====================================================================== info panels (scene 2)
def draw_servo_card(ctx, t):
    a = window(t, at("ang2", "舵机") - 0.3, at("ang2", "舵机") + 0.3, e("ang2") + 0.3, e("ang2") + 0.9)
    if a <= 0.01:
        return
    x, y, w, h = 1240, 210, 600, 460
    k = ease_out(ramp(t, at("ang2", "舵机") - 0.3, at("ang2", "舵机") + 0.5))
    x += (1 - k) * 60
    rounded_rect(ctx, x, y, w, h, 18)
    set_color(ctx, hexc("#0B1424"), 0.92 * a)
    ctx.fill_preserve()
    set_color(ctx, hexc("#9FB2D6"), 0.4 * a)
    ctx.set_line_width(1.5)
    ctx.stroke()
    text(ctx, "舵机", x + 30, y + 52, 32, SANS_BLACK, C["text"], a)
    text(ctx, "PWM 脉冲宽度  →  转动角度", x + 112, y + 50, 24, SANS_MED, C["muted"], a)
    # MCU chip
    cx, cy = x + 80, y + 150
    rounded_rect(ctx, cx - 45, cy - 35, 90, 70, 8)
    set_color(ctx, hexc("#1F2B40"), a)
    ctx.fill()
    for k_ in range(4):
        for side in (-1, 1):
            ctx.rectangle(cx - 30 + k_ * 18, cy + side * 35 - (6 if side < 0 else 0), 6, 6)
    set_color(ctx, C["muted"], a)
    ctx.fill()
    text(ctx, "MCU", cx, cy + 9, 22, MONO, C["t2"], a, align="center")
    # waveform
    ms = pwm_ms(t)
    gx, gy, gw, gh = x + 150, y + 105, 420, 90
    period = 210.0

    def wave():
        ctx.new_path()
        ctx.move_to(gx, gy + gh)
        xx = gx
        while xx < gx + gw - 1:
            pw = ms / 20.0 * period * 3.2
            ctx.line_to(xx, gy + gh)
            ctx.line_to(xx, gy)
            ctx.line_to(min(xx + pw, gx + gw), gy)
            ctx.line_to(min(xx + pw, gx + gw), gy + gh)
            xx += period
        ctx.line_to(gx + gw, gy + gh)
    stroke_glow(ctx, wave, C["t2"], 3, 0.8, a, core=False)
    text_mix(ctx, f"脉宽 {ms:.2f} ms", gx + gw, gy + gh + 34, 24, C["t2"], a, align="right")
    # servo with horn
    sx, sy = x + 170, y + 340
    rounded_rect(ctx, sx - 95, sy - 50, 190, 100, 12)
    set_color(ctx, hexc("#24324A"), a)
    ctx.fill()
    ang = math.radians(servo_deg(t))
    hx, hy = sx + 40, sy
    ctx.save()
    ctx.translate(hx, hy)
    ctx.rotate(-ang + math.pi / 2)
    rounded_rect(ctx, -12, -78, 24, 92, 12)
    set_color(ctx, hexc("#EAF0F7"), a)
    ctx.fill()
    ctx.restore()
    circle(ctx, hx, hy, 16)
    set_color(ctx, C["t2"], a)
    ctx.fill()
    text(ctx, f"{servo_deg(t):5.1f}°", x + 440, y + 355, 46, MONO, C["text"], a, align="center")
    text(ctx, "舵机转角", x + 440, y + 395, 22, SANS_MED, C["muted"], a, align="center")


def draw_readouts(ctx, t):
    a = window(t, s("ang4") - 0.3, s("ang4") + 0.3, at("cs1", "画一张图") - 0.4, at("cs1", "画一张图") + 0.4)
    if a <= 0.01:
        return
    q = M(t)
    x, y = 1270, 300
    d1, d2 = math.degrees(R.wrap(q[0])), math.degrees(R.wrap(q[1]))
    text(ctx, "θ₁", x, y, 54, LATIN, C["t1"], a, italic=True)
    text(ctx, f"= {d1:7.1f}°", x + 70, y, 54, MONO, C["text"], a)
    text(ctx, "θ₂", x, y + 84, 54, LATIN, C["t2"], a, italic=True)
    text(ctx, f"= {d2:7.1f}°", x + 70, y + 84, 54, MONO, C["text"], a)
    b = window(t, at("ang4", "完全确定了") - 0.2, at("ang4", "完全确定了") + 0.3, 1e9, 1e9)
    if b > 0.01:
        ctx.move_to(x - 30, y - 50)
        ctx.line_to(x - 44, y - 50)
        ctx.line_to(x - 44, y + 104)
        ctx.line_to(x - 30, y + 104)
        ctx.set_line_width(3)
        set_color(ctx, C["muted"], a * b)
        ctx.stroke()
        text(ctx, "两个数  =  一个姿态", x + 40, y + 160, 32, SANS_MED, C["part"], a * b)
    # forward kinematics
    f = window(t, at("ang5", "三角函数") - 0.2, at("ang5", "三角函数") + 0.5, 1e9, 1e9)
    if f > 0.01:
        fy = y + 260
        sz = 38
        for k, (fn, col) in enumerate((("cos", None), ("sin", None))):
            yy = fy + k * 66
            runs = [mv("x" if k == 0 else "y"), mo(" = "), mv("l"), msub("1"), mo(f" {fn} "),
                    mv("θ", C["t1"]), msub("1", C["t1"]), mo(" + "), mv("l"), msub("2"), mo(f" {fn}("),
                    mv("θ", C["t1"]), msub("1", C["t1"]), mo(" + "), mv("θ", C["t2"]), msub("2", C["t2"]),
                    mo(")")]
            rich(ctx, runs, x - 40, yy, sz, alpha=a * ease_out(ramp(t, at("ang5", "三角函数") - 0.2 + 0.25 * k,
                                                                     at("ang5", "三角函数") + 0.6 + 0.25 * k)))
        g = window(t, at("ang5", "正运动学") - 0.2, at("ang5", "正运动学") + 0.4, 1e9, 1e9)
        if g > 0.01:
            label_box(ctx, "正运动学  Forward Kinematics", x + 210, fy + 140, 26, C["t2"], a * g)


def draw_hand_marker(ctx, t):
    a = window(t, at("ang5", "手的位置") - 0.2, at("ang5", "手的位置") + 0.3,
               at("cs1", "画一张图") - 0.4, at("cs1", "画一张图") + 0.2)
    if a <= 0.01:
        return
    v = VIEW(t)
    q = M(t)
    _, _, tip, _ = WD.arm_points(q)
    x, y = v.p(*tip)
    ctx.set_line_width(2)
    set_color(ctx, C["part"], a)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ctx.move_to(x + dx * 14, y + dy * 14)
        ctx.line_to(x + dx * 30, y + dy * 30)
    ctx.stroke()
    circle(ctx, x, y, 8)
    ctx.stroke()
    text(ctx, f"({tip[0]:.2f}, {tip[1]:.2f})", x + 36, y - 22, 24, MONO, C["part"], a)


# ====================================================================== C-space panel (2D)
def k2d(t):
    """visibility of the flat 2D panel (it hands over to the 3D sheet)"""
    if t < T["fold"] + 0.2:
        return 1 - ramp(t, T["fold"] - 0.3, T["fold"] + 0.2)
    return ramp(t, T["unroll"] + 1.45, T["unroll"] + 1.75)


def k3d(t):
    return ramp(t, T["fold"] - 0.3, T["fold"] + 0.2) * (1 - ramp(t, T["unroll"] + 1.45, T["unroll"] + 1.75))


def draw_panel(ctx, t):
    pa = PANEL_A(t) * k2d(t)
    if pa <= 0.01:
        return
    P = PANEL_G(t)
    if T["fold"] - 1.3 < t < T["fold"]:
        P = P.lerp(P_TORUS_FLAT, ease_in_out(ramp(t, T["fold"] - 1.3, T["fold"] - 0.3)))
    if T["unroll"] + 1.4 <= t < T["unroll"] + 2.8:
        P = P_TORUS_FLAT.lerp(P_SPLIT, ease_in_out(ramp(t, T["unroll"] + 1.75, T["unroll"] + 2.75)))
    tdraw = at("cs1", "画一张图")
    draw = ease_in_out(ramp(t, tdraw - 0.2, tdraw + 1.2))
    ticks = ramp(t, at("cs1", "负一百八十度") - 0.3, at("cs1", "负一百八十度") + 0.3)
    labels1 = ramp(t, at("cs1", "横轴是西塔一") - 0.1, at("cs1", "横轴是西塔一") + 0.4)
    labels2 = ramp(t, at("cs1", "纵轴是西塔二") - 0.1, at("cs1", "纵轴是西塔二") + 0.4)
    CV.draw_frame(ctx, P, pa, grid=draw, ticks=ticks, labels=0, draw=draw)
    x, y, sz = P.x, P.y, P.size
    text(ctx, "θ₁", x + sz / 2, y + sz + 78, 40, LATIN, C["t1"], labels1 * pa, align="center", italic=True)
    text(ctx, "θ₂", x - 96, y + sz / 2, 40, LATIN, C["t2"], labels2 * pa, align="center", valign="middle",
         italic=True)
    # emphasise the +-180 ticks while they are named
    for word, xx in (("负一百八十度", x), ("正一百八十度", x + sz)):
        k = window(t, at("cs1", word) - 0.1, at("cs1", word) + 0.2, at("cs1", word) + 0.9, at("cs1", word) + 1.4)
        if k > 0.01:
            circle(ctx, xx, y + sz + 26, 30 + 6 * k)
            ctx.set_line_width(2)
            set_color(ctx, C["t1"], k * pa)
            ctx.stroke()
    # panel title
    ta = ramp(t, at("cs4", "构型空间") - 0.2, at("cs4", "构型空间") + 0.5)
    if ta > 0.01:
        prog = ramp(t, at("cs4", "构型空间") - 0.2, at("cs4", "构型空间") + 0.9)
        text_reveal(ctx, "构型空间", x, y - 28, prog, 34, SANS_BLACK, C["text"], pa * MAZE_TITLE(t))
        text(ctx, "Configuration Space", x + 150, y - 30, 24, LATIN_DISP, C["t2"],
             pa * ta * MAZE_TITLE(t))
        if t < at("cs4", "构型空间") + 2.0:
            g = window(t, at("cs4", "构型空间"), at("cs4", "构型空间") + 0.3, at("cs4", "构型空间") + 0.8,
                       at("cs4", "构型空间") + 1.8)
            stroke_glow(ctx, lambda: (ctx.new_path(), rounded_rect(ctx, x - 6, y - 6, sz + 12, sz + 12, 10)),
                        C["t2"], 2.5, 1.0, g * pa, core=False)

    # C-obstacles
    ca = COBS_A(t)
    if ca > 0.01:
        sc = SCAN(t) if t < T["scan1"] + 0.01 else None
        hl = obstacle_highlight(t)
        dim = hl.get("_dim", 0.0)
        mz = MAZE(t) if t > T["maze"] else 0.0
        alphas = {}
        for k in CV.KINDS:
            a = 1.0
            if dim > 0 and hl.get(k, 0) < 0.5:
                a *= 1 - 0.7 * dim
            alphas[k] = a * ca * pa * (1 - mz)
        CV.draw_cobs(ctx, P, alphas, reveal=sc, fill_all=(hexc("#5C6B86"), mz * ca * pa))
        for k in CV.KINDS:
            g = hl.get(k, 0)
            if g > 0.01:
                pulse = 0.65 + 0.35 * math.sin(t * 6)
                draw_image(ctx, CV.kind_surface(k), P.x, P.y, P.size, P.size, g * pulse * pa * 0.9)
        if sc is not None and t > T["scan0"]:
            xx = P.x + sc * P.size
            stroke_glow(ctx, lambda: (ctx.new_path(), ctx.move_to(xx, P.y), ctx.line_to(xx, P.y + P.size)),
                        C["t1"], 2.5, 1.0, pa)
        # counter
        ka = window(t, T["scan0"] - 0.2, T["scan0"] + 0.3, e("obs3") + 0.3, e("obs3") + 0.9)
        if ka > 0.01:
            n = int(D["n_configs"] * min(1.0, SCAN(t)))
            msg = f"已检查 {n:,} / {D['n_configs']:,} 个姿态"
            text_mix(ctx, msg, P.x, P.y - 28, 26, C["t1"], ka * pa)
            if t > T["scan1"]:
                ok = ramp(t, T["scan1"], T["scan1"] + 0.4)
                text_mix(ctx, f"✓ 用时 {D['cspace_seconds']:.2f} 秒", P.x + P.size, P.y - 28, 28, C["part"],
                         ok * ka * pa, align="right")
        # C-obstacle naming
        g = window(t, at("obs5", "构型空间障碍物") - 0.2, at("obs5", "构型空间障碍物") + 0.4, e("obs6") + 0.2, e("obs6") + 0.8)
        if g > 0.01:
            label_box(ctx, "构型空间障碍物  C-obstacles", P.x + P.size / 2, P.y + P.size + 120, 26, C["hit"], g * pa)
        # label per highlighted obstacle (positions picked inside each region)
        for k, (lx, ly) in (("box", (-20, -40)), ("floor", (-100, 60)), ("shelf", (160, -60)), ("lamp", (78, 10))):
            g = hl.get(k, 0)
            if g > 0.01:
                px, py = P.p(math.radians(lx), math.radians(ly))
                label_box(ctx, WD.KIND_NAME[k], px, py, 24, C["text"], g * pa,
                          bg=hexc("#05080E", 0.85), border=CV_COL[k])

    # wavefront
    wa = WAVE_A(t)
    if wa > 0.01 and t > T["wave0"]:
        CV.draw_wave(ctx, P, D_WAVE(t), wa * pa)
        for word, top in (("下边缘消失", False), ("上边缘冒了出来", True)):
            k = window(t, at("plan5", word) - 0.2, at("plan5", word) + 0.2, at("plan5", word) + 1.6,
                       at("plan5", word) + 2.2)
            if k > 0.01:
                yy = P.y if top else P.y + P.size
                stroke_glow(ctx, lambda yy=yy: (ctx.new_path(), ctx.move_to(P.x, yy), ctx.line_to(P.x + P.size, yy)),
                            C["t2"], 4, 1.0, k * pa)
    # start / goal markers
    sa = ramp(t, at("plan1", "起点") - 0.2, at("plan1", "起点") + 0.3) * (t < T["dim0"] + 1) \
        + ramp(t, T["rrt0"], T["rrt0"] + 0.8) * (t > T["rrt0"])
    ga = ramp(t, at("plan1", "终点") - 0.2, at("plan1", "终点") + 0.3) * (t < T["dim0"] + 1) \
        + ramp(t, T["rrt0"], T["rrt0"] + 0.8) * (t > T["rrt0"])
    # straight line in joint space
    la = window(t, at("plan2", "一条直线") - 0.3, at("plan2", "一条直线") + 0.3, s("plan3"), s("plan3") + 0.6)
    if la > 0.01:
        jq_ = D["joint_q"]
        CV.draw_curve(ctx, P, jq_, C["text"], 2.5, 0.7 * la * pa, glow=0, dash=[10, 8])
    # grid path (backtrack) and the smoothed path
    if t > T["path0"] - 0.1 and t < T["dim0"] + 1:
        pr = ease_in_out(ramp(t, T["path0"], T["path0"] + 1.6))
        gp = D["grid_path"]
        n = max(2, int(len(gp) * pr))
        ga_ = window(t, T["path0"], T["path0"] + 0.2, T["path1"] + 0.3, T["path1"] + 1.2)
        if ga_ > 0.01:
            CV.draw_curve(ctx, P, gp[::-1][:n], hexc("#FFFFFF"), 3, ga_ * pa, glow=0.8)
        sa_ = ramp(t, T["path1"] - 0.1, T["path1"] + 0.9) * (1 - ramp(t, T["dim0"], T["dim0"] + 0.8))
        if sa_ > 0.01:
            CV.draw_curve(ctx, P, PATH, C["path"], 4, sa_ * pa, glow=1.0)
    # RRT
    draw_rrt_layer(ctx, t, P, pa)
    if sa > 0.01:
        CV.draw_marker(ctx, P, QS, "起点", C["t1"], min(1, sa) * pa)
    if ga > 0.01:
        pulse = ramp(t, T["goal"], T["goal"] + 0.9) if T["goal"] < t < T["goal"] + 0.9 else 0.0
        CV.draw_marker(ctx, P, QG, "终点", C["part"], min(1, ga) * pa, pulse=pulse)
    # moving configuration dot + trail
    da = dot_alpha(t)
    if da > 0.01:
        q = M(t)
        tr = trail_window(t)
        if tr:
            qs = trail_q(t, tr[0], t_min=tr[1])
            if qs is not None:
                CV.draw_trail(ctx, P, qs, hexc("#BFF6FF"), 3, da * pa * 0.9)
        l1, l2, kinds = hit_state(q, t)
        col = C["hit"] if (l1 or l2) else hexc("#BFF6FF")
        cross = window(t, at("cs2", "一个点") - 0.2, at("cs2", "一个点") + 0.4, s("cs3"), s("cs3") + 0.5)
        CV.draw_dot(ctx, P, q, da * pa, col, cross=cross)
        # wrap flash on the edges in scene 4
        for tw in (T["w180"],):
            k = window(t, tw - 0.1, tw + 0.05, tw + 0.4, tw + 1.2)
            if k > 0.01:
                for xx in (P.x, P.x + P.size):
                    yy = P.p(0, -0.698)[1]
                    glow_dot(ctx, xx, yy, 12, C["t1"], k * pa)
    # cursor (scene 3)
    ca = window(t, T["drag0"] - 0.6, T["drag0"] - 0.1, T["drag1"], T["drag1"] + 0.5)
    if ca > 0.01:
        q = M(max(t, T["drag0"]))
        x, y = P.p(*CV.wrapped(q))
        x, y = x + 6, y + 6
        if t < T["drag0"]:
            k = ease_out(ramp(t, T["drag0"] - 0.6, T["drag0"] - 0.1))
            x, y = x + (1 - k) * 80, y + (1 - k) * 60
        ctx.save()
        ctx.translate(x, y)
        ctx.move_to(0, 0)
        ctx.line_to(0, 34)
        ctx.line_to(9, 26)
        ctx.line_to(16, 40)
        ctx.line_to(22, 37)
        ctx.line_to(15, 24)
        ctx.line_to(26, 24)
        ctx.close_path()
        set_color(ctx, C["white"], ca * pa)
        ctx.fill_preserve()
        ctx.set_line_width(1.5)
        set_color(ctx, C["bg0"], ca * pa)
        ctx.stroke()
        ctx.restore()
    # edge identification arrows (scene 4)
    lr = ramp(t, at("tor3", "左边缘和右边缘") - 0.2, at("tor3", "左边缘和右边缘") + 0.4)
    tb = ramp(t, at("tor3", "上边缘和下边缘") - 0.2, at("tor3", "上边缘和下边缘") + 0.4)
    if t < T["fold"] + 0.5:
        CV.edge_arrows(ctx, P, lr * pa, tb * pa, t)
    # maze label
    mz = window(t, at("plan3", "迷宫") - 0.2, at("plan3", "迷宫") + 0.4, T["wave0"] + 1.0, T["wave0"] + 1.8)
    if mz > 0.01:
        label_box(ctx, "避障问题  →  点穿过迷宫", P.x + P.size / 2, P.y - 30, 28, C["text"], mz * pa)


CV_COL = dict(floor=C["floor"], pedestal=C["pedestal"], box=C["box"], shelf=C["shelf"], lamp=C["lamp"])
MAZE_TITLE = Track((0.0, 1.0), (T["scan0"] - 0.6, 1.0), (T["scan0"] - 0.1, 0.0), (e("obs3") + 0.9, 0.0),
                   (e("obs3") + 1.5, 1.0),
                   (T["maze"] + 0.2, 1.0), (T["maze"] + 0.8, 0.0), (T["exec0"] - 1.0, 0.0),
                   (T["exec0"], 1.0), (T["rrt0"] - 0.1, 0.0))


def dot_alpha(t):
    a = ramp(t, at("cs2", "一个点") - 0.3, at("cs2", "一个点") + 0.2)
    a *= 1 - window(t, T["scan0"] - 0.4, T["scan0"], T["scan1"] + 0.6, T["scan1"] + 1.2)
    a *= 1 - window(t, T["maze"] + 0.3, T["maze"] + 0.9, T["exec0"] - 0.8, T["exec0"] - 0.2)
    a *= 1 - ramp(t, T["dim0"], T["dim0"] + 0.6)
    return a


def trail_window(t):
    """(length, earliest time) of the trail behind the dot, or None"""
    if s("cs2") < t < s("tor4"):
        return (2.6, at("cs2", "一个点"))
    if T["unroll"] + 2.0 < t < T["scan0"]:
        return None
    if T["probe0"] - 0.3 < t < s("plan1"):
        return (1.5, T["probe0"] - 0.3)
    if T["jl0"] - 0.1 < t < s("plan3"):
        return (4.0, T["jl0"])
    if T["exec0"] < t < T["dim0"]:
        return (30.0, T["exec0"])
    return None


# ====================================================================== RRT layer
RRT_N = len(D["rrt_nodes"])
T["rrt_s1"] = at("rrt2", "随便撒一个点")
T["rrt_g1"] = at("rrt2", "生长一小步")
T["rrt_k1"] = at("rrt2", "保留下来")
T["rrt_fast0"] = s("rrt3") + 0.2
T["rrt_fast1"] = at("rrt3", "通往终点的路") - 0.2


def rrt_count(t):
    """number of tree edges shown (float: the last one is growing)"""
    if t < T["rrt_g1"]:
        return 0.0
    if t < T["rrt_k1"]:
        return ease_out(ramp(t, T["rrt_g1"], T["rrt_g1"] + 0.8))
    # a few more slow steps, then fast growth
    slow_end = T["rrt_fast0"]
    if t < slow_end:
        return 1.0 + 5.0 * ramp(t, T["rrt_k1"] + 0.6, slow_end)
    return 6.0 + (RRT_N - 7) * ease_in(ramp(t, slow_end, T["rrt_fast1"])) ** 0.8


def draw_rrt_layer(ctx, t, P, pa):
    if t < T["rrt0"]:
        return
    a = pa
    n = rrt_count(t)
    nodes = D["rrt_nodes"]
    samples = D["rrt_samples"]
    CV.draw_rrt(ctx, P, n + 1, a)
    # step-by-step explanation for the first node
    if t < T["rrt_fast0"] + 0.4:
        k = 1 if t < T["rrt_k1"] + 0.6 else min(RRT_N - 1, int(n) + 1)
        smp = samples[k]
        sa = ramp(t, T["rrt_s1"] - 0.15, T["rrt_s1"] + 0.25) if k == 1 else 0.9
        if sa > 0.01:
            x, y = P.p(*CV.wrapped(smp))
            pop = back_out(ramp(t, T["rrt_s1"] - 0.15, T["rrt_s1"] + 0.35)) if k == 1 else 1.0
            _star(ctx, x, y, 14 * pop, C["t1"], sa * a)
            if k == 1:
                text(ctx, "随机点", x + 18, y - 16, 22, SANS_MED, C["t1"], sa * a)
        if k == 1:
            par = nodes[D["rrt_parent"][1]]
            na = window(t, T["rrt_g1"] - 0.4, T["rrt_g1"], T["rrt_k1"] + 0.4, T["rrt_k1"] + 0.9)
            if na > 0.01:
                x, y = P.p(*CV.wrapped(par))
                circle(ctx, x, y, 16)
                ctx.set_line_width(2.5)
                set_color(ctx, C["part"], na * a)
                ctx.stroke()
                text(ctx, "最近的节点", x - 20, y + 40, 22, SANS_MED, C["part"], na * a, align="right")
            ka = window(t, T["rrt_k1"] - 0.2, T["rrt_k1"] + 0.2, T["rrt_k1"] + 1.2, T["rrt_k1"] + 1.7)
            if ka > 0.01:
                x, y = P.p(*CV.wrapped(nodes[1]))
                label_box(ctx, "✓ 不碰撞，保留", x + 90, y + 40, 22, C["part"], ka * a)
    # nodes as small dots
    m = int(n)
    if m > 0:
        pts = nodes[1:m + 1]
        set_color(ctx, hexc("#BFF6FF"), 0.8 * a)
        ctx.save()
        P.clip(ctx)
        for p in pts:
            x, y = P.p(*CV.wrapped(p))
            ctx.rectangle(x - 1.6, y - 1.6, 3.2, 3.2)
        ctx.fill()
        ctx.restore()
    # found path
    fa = ramp(t, T["rrt_fast1"], T["rrt_fast1"] + 0.8)
    if fa > 0.01:
        CV.draw_curve(ctx, P, D["rrt_path"], C["path"], 3.5, fa * a * (1 - ramp(t, T["rrt_fast1"] + 1.2, T["rrt_fast1"] + 2.2)) + 0.0, glow=0.8)
        sm = ramp(t, T["rrt_fast1"] + 1.2, T["rrt_fast1"] + 2.2)
        if sm > 0.01:
            CV.draw_curve(ctx, P, D["rrt_smooth"], C["path"], 4.5, sm * a, glow=1.0)
    ta = window(t, T["rrt0"] + 0.3, T["rrt0"] + 1.0, T["end0"] - 0.5, T["end0"] + 0.3)
    if ta > 0.01:
        text(ctx, "随机采样", P.x, P.y - 28, 34, SANS_BLACK, C["text"], ta)
        tb = ramp(t, at("rrt2", "快速扩展随机树") - 0.2, at("rrt2", "快速扩展随机树") + 0.4)
        text(ctx, "RRT · 快速扩展随机树", P.x + 160, P.y - 30, 24, SANS_MED, C["t2"], ta * tb)


def _star(ctx, x, y, r, col, a):
    ctx.new_path()
    for k in range(10):
        rr = r if k % 2 == 0 else r * 0.45
        ang = -math.pi / 2 + k * math.pi / 5
        if k == 0:
            ctx.move_to(x + rr * math.cos(ang), y + rr * math.sin(ang))
        else:
            ctx.line_to(x + rr * math.cos(ang), y + rr * math.sin(ang))
    ctx.close_path()
    set_color(ctx, col, a)
    ctx.fill()


# ====================================================================== 3D torus scene
P_TORUS_FLAT = CV.Panel(960 - 330, 540 - 330 - 20, 660)
SURF = T3.Surface(144, 66)
SURF_HI = T3.Surface(216, 100)
TEX_GRID = SURF.texture_grid(base=hexc("#1C2E4D"), line=hexc("#5878B0"))
_KC = dict(floor=C["floor"], pedestal=C["pedestal"], box=C["box"], shelf=C["shelf"], lamp=C["lamp"])
TEX_CS_HI = SURF_HI.texture_cspace(D["cov"], _KC, base=hexc("#1C2E4D"))


def torus_params(t):
    """(roll, bend, cam) during the morph and the unroll"""
    if t < T["unroll"]:
        roll = ease_in_out(ramp(t, T["fold"] + 0.1, T["fold"] + 1.9))
        bend = ease_in_out(ramp(t, T["bend"] + 0.1, T["bend"] + 2.9))
    else:
        u = ramp(t, T["unroll"], T["unroll"] + 1.7)
        roll = 1 - ease_in_out(ramp(u, 0.45, 1.0))
        bend = 1 - ease_in_out(ramp(u, 0.0, 0.55))
    # camera: top-down -> 3/4 view, one full orbit that ends aligned again
    tilt = _tilt(t)
    pitch = math.radians(89.9 - 52 * tilt)
    yaw = math.radians(-90) + float(np.interp(t, _YAW_T, _YAW))
    return roll, bend, pitch, yaw


def _tilt(t):
    return ease_in_out(ramp(t, T["fold"], T["fold"] + 2.2)) * \
        (1 - ease_in_out(ramp(t, T["unroll"] + 0.2, T["unroll"] + 1.7)))


_YAW_T = np.linspace(T["fold"] - 0.5, T["unroll"] + 2.0, 3000)
_w = np.array([_tilt(x) for x in _YAW_T]) ** 2
_YAW = np.concatenate([[0.0], np.cumsum((_w[1:] + _w[:-1]) / 2 * np.diff(_YAW_T))])
_YAW = _YAW / _YAW[-1] * TAU


def flat_cam(P):
    """camera that makes the flat sheet land exactly on panel P"""
    side = TAU * 1.45
    dist = 16.0
    focal = P.size * dist / side
    return dist, focal, P.x + P.size / 2, P.y + P.size / 2


def draw_torus_scene(ctx, t):
    if k3d(t) <= 0.001:
        return
    roll, bend, pitch, yaw = torus_params(t)
    dist, focal, cx, cy = flat_cam(P_TORUS_FLAT)
    tilt = 1 - (pitch - math.radians(37.9)) / math.radians(52)
    focal *= 1 + 0.55 * bend * (1 - 0.0) + 0.1 * tilt
    P = T3.morph(SURF.U, SURF.V, roll, bend)
    ctr = (P.reshape(-1, 3).max(0) + P.reshape(-1, 3).min(0)) / 2
    P = P - ctr
    cam = T3.Cam(yaw=yaw, pitch=pitch, dist=dist, focal=focal, cx=cx, cy=cy + 10 * tilt)
    a = k3d(t)
    extra = []
    # seams: theta1 = +-pi (amber) and theta2 = +-pi (cyan), grid lines every 90 deg
    lines = []
    for uu, col, w in ((-math.pi, C["t1"], 5), (math.pi - 1e-4, C["t1"], 5)):
        vv = np.linspace(-math.pi, math.pi, 67)
        lines.append((np.full_like(vv, uu), vv, col, w))
    for vv0, col, w in ((-math.pi, C["t2"], 5), (math.pi - 1e-4, C["t2"], 5)):
        uu = np.linspace(-math.pi, math.pi, 145)
        lines.append((uu, np.full_like(uu, vv0), col, w))
    for g in (-90, 0, 90):
        vv = np.linspace(-math.pi, math.pi, 67)
        lines.append((np.full_like(vv, math.radians(g)), vv, hexc("#9FB8E8"), 1.6))
        uu = np.linspace(-math.pi, math.pi, 145)
        lines.append((uu, np.full_like(uu, math.radians(g)), hexc("#9FB8E8"), 1.6))
    for uu, vv, col, w in lines:
        pts, nrm = T3.surface_point(uu, vv, roll, bend, lift=0.02)
        pts = pts - ctr
        pc = cam.to_cam(pts)
        sx, sy, z = cam.project(pc)
        for k in range(len(sx) - 1):
            dpt = (z[k] + z[k + 1]) / 2 - 0.05

            def fn(k=k, sx=sx, sy=sy, col=col, w=w):
                ctx.move_to(sx[k], sy[k])
                ctx.line_to(sx[k + 1], sy[k + 1])
                ctx.set_line_width(w)
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                set_color(ctx, col, a * 0.95)
                ctx.stroke()
            extra.append((dpt, fn))
    # the configuration point + trail on the surface (scene tor5)
    da = window(t, T["wind0"], T["wind0"] + 0.6, T["unroll"] - 0.4, T["unroll"])
    if da > 0.01:
        ts = np.linspace(max(T["wind0"], t - 5.0), t, 90)
        qs = np.array([M(x) for x in ts])
        pts, nrm = T3.surface_point(qs[:, 0], qs[:, 1], roll, bend, lift=0.05)
        pts = pts - ctr
        pc = cam.to_cam(pts)
        sx, sy, z = cam.project(pc)
        n = len(sx)
        for k in range(n - 1):
            f = (k + 1) / n

            def fn(k=k, f=f, sx=sx, sy=sy):
                ctx.move_to(sx[k], sy[k])
                ctx.line_to(sx[k + 1], sy[k + 1])
                ctx.set_line_width(2 + 3 * f)
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                set_color(ctx, hexc("#BFF6FF"), da * a * f)
                ctx.stroke()
            extra.append(((z[k] + z[k + 1]) / 2 - 0.08, fn))

        def dot(sx=sx, sy=sy):
            glow_dot(ctx, sx[-1], sy[-1], 10, hexc("#BFF6FF"), da * a)
        extra.append((z[-1] - 0.1, dot))
    ctx.save()
    ctx.push_group()
    T3.render_surface(ctx, cam, SURF, P, TEX_GRID, extra=extra, cull_closed=bend > 0.999)
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(a)
    ctx.restore()
    # labels
    la = window(t, at("tor5", "环面") - 0.2, at("tor5", "环面") + 0.4, T["unroll"] - 0.3, T["unroll"] + 0.2)
    if la > 0.01:
        text(ctx, "环面", 960, 930, 56, SANS_BLACK, C["text"], la, align="center")
        text(ctx, "TORUS  ·  T² = S¹ × S¹", 960, 972, 24, LATIN, C["t2"], la, align="center", spacing=2)
    for word, lab, col in (("先卷成一个圆筒", "θ₂ 的上下边缘粘合 → 圆筒", C["t2"]),
                           ("再把圆筒弯成一个圈", "θ₁ 的左右边缘粘合 → 环面", C["t1"])):
        k = window(t, at("tor4", word) - 0.1, at("tor4", word) + 0.4, at("tor4", word) + 2.6, at("tor4", word) + 3.2)
        if k > 0.01:
            label_box(ctx, lab, 960, 110, 30, col, k)
    # mini arm inset during the winding
    ia = window(t, T["wind0"], T["wind0"] + 0.6, T["unroll"] - 0.4, T["unroll"])
    if ia > 0.01:
        x, y, w, h = 70, 560, 380, 340
        rounded_rect(ctx, x, y, w, h, 16)
        set_color(ctx, hexc("#08101C"), 0.85 * ia)
        ctx.fill_preserve()
        set_color(ctx, hexc("#9FB2D6"), 0.35 * ia)
        ctx.set_line_width(1.5)
        ctx.stroke()
        v = WD.View(x + w / 2, y + h / 2 + 20, 82)
        ctx.save()
        rounded_rect(ctx, x, y, w, h, 16)
        ctx.clip()
        WD.draw_obstacle(ctx, v, "floor", ia)
        WD.draw_obstacle(ctx, v, "pedestal", ia)
        WD.draw_arm(ctx, v, M(t), alpha=ia)
        ctx.restore()


# ====================================================================== title card
TITLE_SURF = T3.Surface(96, 44)
TITLE_TEX = TITLE_SURF.texture_grid(base=hexc("#13213A"), line=hexc("#3F5F99"))


def draw_title(ctx, t):
    t0, t1 = T["title0"], T["title1"]
    if not (t0 < t < t1 + 0.3):
        return
    a = ramp(t, t0 + 0.3, t0 + 1.0) * (1 - ramp(t, t1 - 0.5, t1 + 0.2))
    if a <= 0.01:
        return
    u = t - t0
    P = T3.morph(TITLE_SURF.U, TITLE_SURF.V, 1.0, 1.0)
    P = P - (P.reshape(-1, 3).max(0) + P.reshape(-1, 3).min(0)) / 2
    cam = T3.Cam(yaw=math.radians(-90) + 0.12 * u, pitch=math.radians(28 + 3 * math.sin(u * 0.4)), dist=16,
                 focal=1500, cx=960, cy=560)
    ctx.save()
    ctx.push_group()
    T3.render_surface(ctx, cam, TITLE_SURF, P, TITLE_TEX, cull_closed=True)
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(0.42 * a)
    ctx.restore()
    g = cairo.RadialGradient(960, 540, 100, 960, 540, 900)
    g.add_color_stop_rgba(0, 0.02, 0.03, 0.06, 0.55 * a)
    g.add_color_stop_rgba(1, 0.02, 0.03, 0.06, 0.0)
    ctx.set_source(g)
    ctx.paint()
    pr = ramp(t, t0 + 0.7, t0 + 1.9)
    text(ctx, "ROBOTICS  ·  MOTION PLANNING", 960, 340, 22, LATIN, C["muted"],
         a * ramp(t, t0 + 0.5, t0 + 1.2), align="center", spacing=6)
    text_reveal(ctx, "构型空间", 960, 520, pr, 170, SANS_BLACK, C["text"], a, align="center", spacing=18)
    lw = 520 * ease_in_out(ramp(t, t0 + 1.2, t0 + 2.2))
    ctx.move_to(960 - lw / 2, 572)
    ctx.line_to(960 + lw / 2, 572)
    ctx.set_line_width(2)
    set_color(ctx, C["t2"], a)
    ctx.stroke()
    text(ctx, "CONFIGURATION SPACE", 960, 620, 28, LATIN_DISP, C["t2"], a * ramp(t, t0 + 1.5, t0 + 2.2),
         align="center", spacing=8, bold=True)
    text(ctx, "机械臂如何找到一条不碰撞的路？", 960, 700, 44, SANS_LIGHT, C["text"],
         a * ramp(t, t0 + 1.9, t0 + 2.7), align="center")


# ====================================================================== dimensions (scene 7)
def draw_robot6(ctx, t):
    a = window(t, T["dim0"], T["dim0"] + 0.9, at("dim2", "画不出来") + 1.0, at("dim2", "画不出来") + 1.8)
    if a <= 0.01:
        return
    slide = ease_in_out(ramp(t, at("dim2", "六维") - 0.6, at("dim2", "六维") + 0.6))
    cx = 960 - 440 * slide
    q = RB3.pose_at(t * 0.9)
    polys, cols, joints, tip = RB3.robot_polys(q)
    fpolys, fcols = RB3.floor_polys(3.0, 10)
    cam = T3.Cam(yaw=math.radians(-62) + 0.05 * (t - T["dim0"]), pitch=math.radians(18), dist=9.0,
                 target=(0.5, 0, 1.55), focal=1380 - 220 * slide, cx=cx, cy=600)
    ctx.save()
    ctx.push_group()
    T3.render_polys(ctx, cam, fpolys, fcols)
    T3.render_polys(ctx, cam, polys, cols)
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(a)
    ctx.restore()
    # joint labels
    t6 = at("dim1", "六个关节")
    for k, j in enumerate(joints):
        la = ramp(t, t6 - 0.3 + 0.22 * k, t6 + 0.1 + 0.22 * k) * a
        if la <= 0.01:
            continue
        pc = cam.to_cam(j[None])
        sx, sy, z = cam.project(pc)
        x, y = float(sx[0]), float(sy[0])
        lx, ly = x + (-120 if k % 2 == 0 else 110), y - 40 - 6 * k
        ctx.move_to(x, y)
        ctx.line_to(lx, ly)
        ctx.set_line_width(1.5)
        set_color(ctx, C["t1"], la * 0.8)
        ctx.stroke()
        circle(ctx, x, y, 7)
        set_color(ctx, C["t1"], la)
        ctx.fill()
        label_box(ctx, f"J{k + 1}", lx, ly, 24, C["t1"], la, family=LATIN)
    ta = window(t, s("dim1") - 0.2, s("dim1") + 0.6, at("dim2", "六维") - 0.4, at("dim2", "六维") + 0.4)
    text(ctx, "六轴工业机械臂", 960, 140, 40, SANS_BLACK, C["text"], ta * a, align="center")


def hypercube(dim=6):
    import itertools
    V = np.array(list(itertools.product([-1, 1], repeat=dim)), float)
    E = [(i, j) for i in range(len(V)) for j in range(i + 1, len(V)) if np.sum(V[i] != V[j]) == 1]
    axis = [int(np.argmax(V[i] != V[j])) for i, j in E]
    return V, E, axis


HC_V, HC_E, HC_AX = hypercube(6)
HC_COL = [C["t1"], C["t2"], C["part"], C["shelf"], C["lamp"], C["box"]]


def draw_hypercube(ctx, t):
    a = window(t, at("dim2", "六维") - 0.2, at("dim2", "六维") + 0.6, at("dim3", "一百份") - 0.3,
               at("dim3", "一百份") + 0.4)
    if a <= 0.01:
        return
    u = t * 0.35
    Rm = np.eye(6)
    for (i, j), w in zip([(0, 3), (1, 4), (2, 5), (0, 1), (3, 5), (2, 4)], [1.0, 0.7, 0.85, 0.3, 0.55, 0.45]):
        c, s_ = math.cos(u * w), math.sin(u * w)
        G = np.eye(6)
        G[i, i], G[j, j], G[i, j], G[j, i] = c, c, -s_, s_
        Rm = Rm @ G
    P6 = HC_V @ Rm.T
    # 6D -> 3D perspective, 3D -> 2D
    w6 = 4.0 / (4.0 - 0.45 * (P6[:, 3] + 0.6 * P6[:, 4] + 0.35 * P6[:, 5]))
    P3 = P6[:, :3] * w6[:, None]
    cx, cy, sc = 1350, 520, 115
    X = cx + sc * (P3[:, 0] + 0.35 * P3[:, 2])
    Y = cy - sc * (P3[:, 1] + 0.2 * P3[:, 2])
    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for (i, j), ax in zip(HC_E, HC_AX):
        ctx.move_to(X[i], Y[i])
        ctx.line_to(X[j], Y[j])
        ctx.set_line_width(1.6)
        set_color(ctx, HC_COL[ax], 0.55 * a)
        ctx.stroke()
    for x, y in zip(X, Y):
        circle(ctx, x, y, 3)
    set_color(ctx, C["white"], 0.8 * a)
    ctx.fill()
    ctx.restore()
    text(ctx, "六维构型空间", cx, 145, 40, SANS_BLACK, C["text"], a, align="center")
    text(ctx, "(θ₁, θ₂, θ₃, θ₄, θ₅, θ₆)", cx, 190, 26, LATIN, C["t2"], a, align="center", italic=True)
    q = window(t, at("dim2", "画不出来") - 0.2, at("dim2", "画不出来") + 0.3, 1e9, 1e9)
    if q > 0.01:
        label_box(ctx, "这只是一个六维立方体的影子", cx, 900, 26, C["muted"], a * q)


def draw_counts(ctx, t):
    a = window(t, at("dim3", "一百份") - 0.2, at("dim3", "一百份") + 0.5, e("dim3") + 1.2, s("rrt1") - 0.4)
    if a <= 0.01:
        return
    text(ctx, "每个关节分成 100 份", 960, 170, 40, SANS_BLACK, C["text"], a, align="center")
    # left: two joints
    la = ramp(t, at("dim3", "两个关节") - 0.2, at("dim3", "两个关节") + 0.4)
    x0, y0, sz = 330, 300, 380
    if la > 0.01:
        n = int(100 * ease_out(ramp(t, at("dim3", "两个关节"), at("dim3", "一万个姿态", end=True))))
        if n > 0:
            step = sz / 100
            ctx.rectangle(x0, y0, step * n, sz)
            set_color(ctx, C["t2"], 0.10 * a * la)
            ctx.fill()
            for i in range(0, n + 1, 4):
                ctx.move_to(x0 + i * step, y0)
                ctx.line_to(x0 + i * step, y0 + sz)
            for j in range(0, 101, 4):
                ctx.move_to(x0, y0 + j * step)
                ctx.line_to(x0 + n * step, y0 + j * step)
            ctx.set_line_width(0.8)
            set_color(ctx, C["t2"], 0.45 * a * la)
            ctx.stroke()
        text(ctx, "2 个关节", x0 + sz / 2, y0 + sz + 60, 34, SANS_MED, C["t2"], a * la, align="center")
        text(ctx, f"100² = {n * 100:,}", x0 + sz / 2, y0 + sz + 112, 40, MONO, C["text"], a * la, align="center")
    ra = ramp(t, at("dim3", "六个关节") - 0.2, at("dim3", "六个关节") + 0.4)
    if ra > 0.01:
        u = ease_in(ramp(t, at("dim3", "六个关节"), at("dim3", "一万亿个", end=True) + 0.3))
        val = int(round(10 ** (4 + 8 * u))) if u > 0 else 0
        val = min(val, 10 ** 12)
        if u >= 1:
            val = 10 ** 12
        cx = 1390
        text(ctx, "6 个关节", cx, y0 + sz + 60, 34, SANS_MED, C["t1"], a * ra, align="center")
        text(ctx, "100⁶ =", cx, y0 + 150, 44, MONO, C["muted"], a * ra, align="center")
        text(ctx, f"{val:,}", cx, y0 + 240, 64 if val < 10 ** 10 else 58, MONO, C["t1"], a * ra, align="center")
        k = ramp(t, at("dim3", "一万亿个", end=True), at("dim3", "一万亿个", end=True) + 0.5)
        if k > 0.01:
            text(ctx, "一万亿", cx, y0 + 312, 40, SANS_BLACK, C["hit"], a * k, align="center")
            days = 10 ** 12 / 1e6 / 86400
            text(ctx, f"即使每秒检查一百万个，也要 {days:.1f} 天", cx, y0 + sz + 112, 28, SANS_MED, C["muted"],
                 a * k, align="center")


# ====================================================================== outro
def draw_outro(ctx, t):
    if t < T["end0"]:
        return
    a = window(t, T["end0"] + 0.3, T["end0"] + 1.0, s("end2") - 1.0, s("end2") - 0.25)
    if a > 0.01:
        items = (("焊接机器人", "工厂", IC.welding_robot, at("end1", "焊接机器人")),
                 ("手术机器人", "医院", IC.surgical_robot, at("end1", "手术室里的机械臂")),
                 ("火星车机械臂", "太空", IC.mars_rover, at("end1", "火星车上的机械手")))
        for k, (name, place, fn, tk) in enumerate(items):
            ka = ramp(t, tk - 0.35, tk + 0.35) * a
            if ka <= 0.01:
                continue
            x = 330 + k * 630
            y = 520 + (1 - ease_out(ramp(t, tk - 0.35, tk + 0.45))) * 40
            rounded_rect(ctx, x - 270, y - 230, 540, 470, 22)
            set_color(ctx, hexc("#0B1424"), 0.9 * ka)
            ctx.fill_preserve()
            set_color(ctx, hexc("#9FB2D6"), 0.3 * ka)
            ctx.set_line_width(1.5)
            ctx.stroke()
            ctx.save()
            ctx.push_group()
            fn(ctx, x, y - 30, 1.65, t, C["t2"])
            ctx.pop_group_to_source()
            ctx.paint_with_alpha(ka)
            ctx.restore()
            text(ctx, name, x, y + 180, 36, SANS_BLACK, C["text"], ka, align="center")
            text(ctx, place, x, y - 186, 22, SANS_MED, C["muted"], ka, align="center", spacing=4)
        ka = ramp(t, at("end1", "核心思想") - 0.3, at("end1", "核心思想") + 0.3) * a
        if ka > 0.01:
            text(ctx, "同一个核心思想", 960, 900, 34, SANS_MED, C["part"], ka, align="center")
    # end2: the torus with the path
    b = window(t, s("end2") - 0.2, s("end2") + 0.7, s("end3") - 0.2, s("end3") + 0.8)
    if b > 0.01:
        u = t - s("end2")
        P = T3.morph(SURF_HI.U, SURF_HI.V, 1.0, 1.0)
        ctr = (P.reshape(-1, 3).max(0) + P.reshape(-1, 3).min(0)) / 2
        P = P - ctr
        cam = T3.Cam(yaw=math.radians(-100) + 0.11 * u, pitch=math.radians(38), dist=16, focal=1650, cx=960,
                     cy=440)
        extra = []
        pts, _ = T3.surface_point(PATH[:, 0], PATH[:, 1], 1.0, 1.0, lift=0.06)
        pts = pts - ctr
        pc = cam.to_cam(pts)
        sx, sy, z = cam.project(pc)
        pr = ease_in_out(ramp(t, s("end2") + 0.3, s("end2") + 3.0))
        n = int(len(sx) * pr)
        for k in range(max(0, n - 1)):
            def fn(k=k):
                ctx.move_to(sx[k], sy[k])
                ctx.line_to(sx[k + 1], sy[k + 1])
                ctx.set_line_width(5)
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                set_color(ctx, C["path"], b)
                ctx.stroke()
            extra.append(((z[k] + z[k + 1]) / 2 - 0.06, fn))
        ctx.save()
        ctx.push_group()
        T3.render_surface(ctx, cam, SURF_HI, P, TEX_CS_HI, extra=extra, cull_closed=True)
        ctx.pop_group_to_source()
        ctx.paint_with_alpha(b)
        ctx.restore()
        k1 = ramp(t, at("end2", "不在我们看到的世界里思考") - 0.2, at("end2", "不在我们看到的世界里思考") + 0.5)
        k2 = ramp(t, at("end2", "构型空间里") - 0.2, at("end2", "构型空间里") + 0.5)
        text(ctx, "不在我们看到的世界里思考", 960, 860, 34, SANS_LIGHT, C["muted"], b * k1, align="center")
        text(ctx, "而是在构型空间里，寻找道路", 960, 920, 46, SANS_BLACK, C["text"], b * k2, align="center")
    # end3: cup + the arm reaching
    c = window(t, s("end3") - 0.2, s("end3") + 0.8, T["card"] - 0.6, T["card"])
    if c > 0.01:
        draw_reach(ctx, t, c)


def draw_reach(ctx, t, a):
    """a person reaching for a cup; their 'C-space' glows in a thought bubble"""
    line = hexc("#C9D6EA")
    skin = hexc("#F2C6A0")
    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    # table + cup
    ctx.move_to(760, 790)
    ctx.line_to(1250, 790)
    ctx.set_line_width(4)
    set_color(ctx, line, 0.6 * a)
    ctx.stroke()
    cx, cy = 1030, 788
    ctx.move_to(cx - 40, cy - 92)
    ctx.line_to(cx - 33, cy)
    ctx.line_to(cx + 33, cy)
    ctx.line_to(cx + 40, cy - 92)
    ctx.close_path()
    set_color(ctx, hexc("#EAF0F7"), 0.92 * a)
    ctx.fill()
    ctx.new_path()
    ctx.arc(cx + 44, cy - 50, 20, -math.pi / 2, math.pi / 2)
    ctx.set_line_width(8)
    ctx.stroke()
    for k in range(3):
        ph = (t * 0.55 + k * 0.33) % 1
        x0 = cx - 18 + k * 18
        ctx.move_to(x0, cy - 104 - ph * 46)
        ctx.curve_to(x0 + 10, cy - 117 - ph * 46, x0 - 10, cy - 132 - ph * 46, x0, cy - 147 - ph * 46)
        ctx.set_line_width(3)
        set_color(ctx, C["muted"], a * (1 - ph) * 0.6)
        ctx.stroke()
    # person: head, shoulders
    hx, hy = 430, 400
    glow = ramp(t, at("end3", "你的大脑") - 0.3, at("end3", "你的大脑") + 0.6)
    if glow > 0.01:
        g = cairo.RadialGradient(hx, hy - 10, 10, hx, hy - 10, 150)
        g.add_color_stop_rgba(0, 0.42, 1.0, 0.72, 0.45 * glow * a)
        g.add_color_stop_rgba(1, 0.42, 1.0, 0.72, 0)
        ctx.set_source(g)
        circle(ctx, hx, hy - 10, 150)
        ctx.fill()
    circle(ctx, hx, hy, 72)
    set_color(ctx, hexc("#0B1424"), a)
    ctx.fill_preserve()
    ctx.set_line_width(5)
    set_color(ctx, line, a)
    ctx.stroke()
    ctx.move_to(300, 1080)
    ctx.curve_to(300, 640, 330, 560, 430, 548)
    ctx.curve_to(530, 560, 560, 640, 560, 1080)
    set_color(ctx, hexc("#0B1424"), a)
    ctx.fill_preserve()
    set_color(ctx, line, a)
    ctx.stroke()
    # the arm: two links + hand, reaching from relaxed to the cup handle
    u = ease_in_out(ramp(t, s("end3") + 0.2, at("end3", "拿杯子", end=True) + 0.9))
    v = WD.View(520, 600, 250)
    q0 = np.array([math.radians(-80), math.radians(25)])
    goal = v.inv(cx - 58, cy - 46)
    q1 = np.array(ARM.ik(goal[0], goal[1], elbow=-1))
    q = q0 + R.wrap(q1 - q0) * u
    e1 = (ARM.L1 * math.cos(q[0]), ARM.L1 * math.sin(q[0]))
    tip = (e1[0] + ARM.L2 * math.cos(q[0] + q[1]), e1[1] + ARM.L2 * math.sin(q[0] + q[1]))
    for p0, p1, w in (((0, 0), e1, 0.20), (e1, tip, 0.16)):
        ctx.move_to(*v.p(*p0))
        ctx.line_to(*v.p(*p1))
        ctx.set_line_width(w * v.s)
        set_color(ctx, skin, 0.95 * a)
        ctx.stroke()
    hxp, hyp = v.p(*tip)
    circle(ctx, hxp, hyp, 0.10 * v.s)
    set_color(ctx, skin, a)
    ctx.fill()
    ctx.restore()
    # thought bubble with the C-space and a path being planned
    ba = ramp(t, at("end3", "你的大脑") - 0.3, at("end3", "你的大脑") + 0.5) * a
    if ba > 0.01:
        for k, r in enumerate((12, 18, 26)):
            circle(ctx, 560 + k * 95, 300 - k * 55, r)
            set_color(ctx, hexc("#9FB2D6"), 0.45 * ba)
            ctx.fill()
        P = CV.Panel(1000, 70, 470)
        CV.draw_frame(ctx, P, ba, ticks=0, labels=0)
        CV.draw_cobs(ctx, P, {k: 0.85 for k in CV.KINDS})
        pr = ease_in_out(ramp(t, at("end3", "看不见的空间") - 0.2, at("end3", "规划着路径", end=True)))
        n = max(2, int(len(PATH) * pr))
        CV.draw_curve(ctx, P, PATH[:n], C["path"], 4, ba)
        CV.draw_dot(ctx, P, PATH[n - 1], ba)


def draw_end_card(ctx, t):
    a = ramp(t, T["card"], T["card"] + 1.0) * (1 - ramp(t, DUR - 1.2, DUR - 0.2))
    if a <= 0.01:
        return
    background(ctx, t)
    text(ctx, "构型空间", 960, 420, 120, SANS_BLACK, C["text"], a, align="center", spacing=12)
    text(ctx, "CONFIGURATION SPACE", 960, 486, 26, LATIN_DISP, C["t2"], a, align="center", spacing=8, bold=True)
    b = ramp(t, T["card"] + 0.6, T["card"] + 1.6) * a
    text(ctx, "本视频的每一帧画面、每一句配音、每一个音符，都由代码生成", 960, 610, 34, SANS_MED, C["text"], b,
         align="center")
    text_mix(ctx, f"Python · NumPy · Cairo · FastSpeech2 + MelGAN · FFmpeg  —  {CODE_LINES:,} 行代码", 960, 668,
             24, C["muted"], b, align="center", latin=LATIN)
    c = ramp(t, T["card"] + 1.4, T["card"] + 2.4) * a
    text_mix(ctx, f"C-space {D['n_configs']:,} 个姿态 · Dijkstra 波前 · RRT {RRT_N} 个节点", 960, 760, 24,
             C["t2"], c, align="center")


def _count_lines():
    import pathlib
    root = pathlib.Path(__file__).parent
    return sum(len(p.read_text(encoding="utf-8").splitlines()) for p in root.glob("*.py"))


CODE_LINES = _count_lines()


# ====================================================================== master render
def render(ctx, t):
    background(ctx, t)
    draw_workspace(ctx, t)
    draw_servo_card(ctx, t)
    draw_readouts(ctx, t)
    draw_hand_marker(ctx, t)
    draw_panel(ctx, t)
    draw_torus_scene(ctx, t)
    draw_title(ctx, t)
    draw_robot6(ctx, t)
    draw_hypercube(ctx, t)
    draw_counts(ctx, t)
    draw_outro(ctx, t)
    draw_end_card(ctx, t)
    vignette(ctx, 0.5)
    txt, sa = TL.subtitle(t)
    sa *= 1 - window(t, s("end2") - 0.2, s("end2") + 0.2, e("end2") + 0.2, e("end2") + 0.5)
    if t < T["card"]:
        subtitle(ctx, txt, sa)
    # fade from / to black
    fade = max(1 - ramp(t, 0.0, 0.8), ramp(t, DUR - 0.8, DUR))
    if fade > 0:
        ctx.set_source_rgba(0, 0, 0, fade)
        ctx.paint()


if __name__ == "__main__":
    import json
    from pathlib import Path
    Path(DATA.BUILD / "sfx.json").write_text(json.dumps(SFX, indent=1))
    cues = {k: float(v) for k, v in T.items()}
    cues.update({f"s:{k}": TL.s(k) for k in TL.order})
    cues.update({f"e:{k}": TL.e(k) for k in TL.order})
    cues["duration"] = DUR
    Path(DATA.BUILD / "cues.json").write_text(json.dumps(cues, indent=1))
    print(len(SFX), "sfx events;", f"{DUR:.1f}s;", "key times:")
    for k, v in T.items():
        print(f"  {k:10s} {v:7.2f}")
