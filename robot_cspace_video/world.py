"""
Drawing of the physical workshop: the arm, the obstacles, the part.
"""
import math

import cairo
import numpy as np

import robot as R
from engine import (C, set_color, capsule, circle, rounded_rect, mix, hexc, with_alpha,
                    text, SANS_MED, LATIN, dashed_line, stroke_glow, glow_dot)

ARM = R.make_scene()
FLOOR_Y = -0.92
PART = 0.12               # side of the cube that is carried
GRIP_BACK = 0.105         # palm sits this far behind the tip
KIND_COLOR = dict(floor=C["floor"], pedestal=C["pedestal"], box=C["box"], shelf=C["shelf"],
                  lamp=C["lamp"], wall=C["wall"])
KIND_NAME = dict(floor="地面", pedestal="底座", box="箱子", shelf="架子", lamp="吊灯")


class View:
    """world (metres, y up) -> screen (pixels, y down)"""

    def __init__(self, cx, cy, s):
        self.cx, self.cy, self.s = cx, cy, s

    def p(self, x, y):
        return (self.cx + self.s * x, self.cy - self.s * y)

    def inv(self, sx, sy):
        return ((sx - self.cx) / self.s, (self.cy - sy) / self.s)

    def lerp(self, other, t):
        return View(self.cx + (other.cx - self.cx) * t, self.cy + (other.cy - self.cy) * t,
                    self.s + (other.s - self.s) * t)

    def shifted(self, dx, dy):
        return View(self.cx + dx, self.cy + dy, self.s)


# ----------------------------------------------------------------- environment
def _hatch(ctx, x0, y0, x1, y1, step, color, alpha, width=1.2, angle=1.0):
    ctx.save()
    ctx.rectangle(x0, y0, x1 - x0, y1 - y0)
    ctx.clip()
    ctx.set_line_width(width)
    set_color(ctx, color, alpha)
    span = (x1 - x0) + (y1 - y0)
    k = x0 - (y1 - y0)
    while k < x1:
        ctx.move_to(k, y1)
        ctx.line_to(k + (y1 - y0) * angle, y0)
        k += step
    ctx.stroke()
    ctx.restore()


def draw_light_cone(ctx, v, alpha=1.0):
    if alpha <= 0.01:
        return
    bx, by = v.p(0.42, 1.10)
    fl, fr = v.p(-0.35, FLOOR_Y), v.p(1.25, FLOOR_Y)
    g = cairo.LinearGradient(bx, by, bx, fl[1])
    g.add_color_stop_rgba(0, 1.0, 0.86, 0.62, 0.16 * alpha)
    g.add_color_stop_rgba(1, 1.0, 0.86, 0.62, 0.0)
    ctx.move_to(bx - 6, by)
    ctx.line_to(bx + 6, by)
    ctx.line_to(*fr)
    ctx.line_to(*fl)
    ctx.close_path()
    ctx.set_source(g)
    ctx.fill()
    # pool of light on the floor
    cx, cy = v.p(0.42, FLOOR_Y)
    ctx.save()
    ctx.translate(cx, cy)
    ctx.scale(1, 0.12)
    g2 = cairo.RadialGradient(0, 0, 0, 0, 0, v.s * 0.9)
    g2.add_color_stop_rgba(0, 1.0, 0.86, 0.62, 0.12 * alpha)
    g2.add_color_stop_rgba(1, 1.0, 0.86, 0.62, 0)
    ctx.set_source(g2)
    ctx.arc(0, 0, v.s * 0.9, 0, 2 * math.pi)
    ctx.fill()
    ctx.restore()


def draw_obstacle(ctx, v, kind, alpha=1.0, glow=0.0, flash=0.0, outline_only=False):
    """draw one obstacle kind.  glow: highlight ring; flash: red hit flash"""
    if alpha <= 0.01:
        return
    col = KIND_COLOR[kind]
    if flash > 0:
        col = mix(col, C["hit"], min(1, flash))
    ctx.save()
    if kind == "floor":
        x0, y0 = v.p(-4, FLOOR_Y)
        x1, y1 = v.p(4, FLOOR_Y - 1.2)
        g = cairo.LinearGradient(0, y0, 0, y0 + 0.5 * v.s)
        g.add_color_stop_rgba(0, *mix(col, C["bg0"], 0.55)[:3], 0.95 * alpha)
        g.add_color_stop_rgba(1, *C["bg0"][:3], 0.0)
        ctx.rectangle(x0, y0, x1 - x0, y1 - y0)
        ctx.set_source(g)
        ctx.fill()
        _hatch(ctx, x0, y0, x1, y0 + 0.11 * v.s, 0.07 * v.s, col, 0.35 * alpha)
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y0)
        ctx.set_line_width(max(2, 0.012 * v.s))
        set_color(ctx, col, alpha)
        ctx.stroke()
    elif kind == "wall":
        x0, y0 = v.p(-4, 3.2)
        x1, y1 = v.p(-1.95, FLOOR_Y)
        g = cairo.LinearGradient(x1 - 0.5 * v.s, 0, x1, 0)
        g.add_color_stop_rgba(0, *C["bg0"][:3], 0)
        g.add_color_stop_rgba(1, *mix(col, C["bg0"], 0.3)[:3], 0.9 * alpha)
        ctx.rectangle(x0, y0, x1 - x0, y1 - y0)
        ctx.set_source(g)
        ctx.fill()
        _hatch(ctx, x1 - 0.1 * v.s, y0, x1, y1, 0.07 * v.s, col, 0.5 * alpha)
        ctx.move_to(x1, y0)
        ctx.line_to(x1, y1)
        ctx.set_line_width(max(2, 0.01 * v.s))
        set_color(ctx, mix(col, C["white"], 0.2), alpha)
        ctx.stroke()
    elif kind == "pedestal":
        x0, y0 = v.p(-0.17, -0.10)
        x1, y1 = v.p(0.17, FLOOR_Y)
        g = cairo.LinearGradient(x0, 0, x1, 0)
        g.add_color_stop_rgba(0, *mix(col, C["white"], 0.10)[:3], alpha)
        g.add_color_stop_rgba(0.5, *col[:3], alpha)
        g.add_color_stop_rgba(1, *mix(col, C["bg0"], 0.35)[:3], alpha)
        ctx.rectangle(x0, y0, x1 - x0, y1 - y0)
        ctx.set_source(g)
        ctx.fill()
        # base plate & panel lines
        bx0, by0 = v.p(-0.25, FLOOR_Y + 0.05)
        bx1, by1 = v.p(0.25, FLOOR_Y)
        rounded_rect(ctx, bx0, by0, bx1 - bx0, by1 - by0, 0.012 * v.s)
        set_color(ctx, mix(col, C["bg0"], 0.2), alpha)
        ctx.fill()
        for yy in (-0.35, -0.62):
            a, b = v.p(-0.12, yy), v.p(0.12, yy)
            ctx.move_to(*a)
            ctx.line_to(*b)
        ctx.set_line_width(max(1, 0.006 * v.s))
        set_color(ctx, mix(col, C["bg0"], 0.5), alpha)
        ctx.stroke()
    elif kind == "box":
        x0, y0 = v.p(0.62, -0.30)
        x1, y1 = v.p(1.12, FLOOR_Y)
        rounded_rect(ctx, x0, y0, x1 - x0, y1 - y0, 0.015 * v.s)
        g = cairo.LinearGradient(x0, y0, x1, y1)
        g.add_color_stop_rgba(0, *mix(col, C["white"], 0.12)[:3], alpha)
        g.add_color_stop_rgba(1, *mix(col, C["bg0"], 0.25)[:3], alpha)
        ctx.set_source(g)
        ctx.fill()
        # packing tape + flap line
        tx0, _ = v.p(0.83, 0)
        tx1, _ = v.p(0.91, 0)
        ctx.rectangle(tx0, y0, tx1 - tx0, 0.22 * v.s)
        set_color(ctx, mix(col, C["white"], 0.35), 0.55 * alpha)
        ctx.fill()
        a, b = v.p(0.62, -0.40), v.p(1.12, -0.40)
        ctx.move_to(*a)
        ctx.line_to(*b)
        ctx.set_line_width(max(1, 0.005 * v.s))
        set_color(ctx, mix(col, C["bg0"], 0.45), 0.8 * alpha)
        ctx.stroke()
    elif kind == "shelf":
        x0, y0 = v.p(-1.95, 0.72)
        x1, y1 = v.p(-0.85, 0.60)
        rounded_rect(ctx, x0, y0, x1 - x0, y1 - y0, 0.012 * v.s)
        g = cairo.LinearGradient(0, y0, 0, y1)
        g.add_color_stop_rgba(0, *mix(col, C["white"], 0.18)[:3], alpha)
        g.add_color_stop_rgba(1, *mix(col, C["bg0"], 0.3)[:3], alpha)
        ctx.set_source(g)
        ctx.fill()
        for bxw in (-1.90, -1.84):
            circle(ctx, *v.p(bxw, 0.66), 0.012 * v.s)
        set_color(ctx, mix(col, C["bg0"], 0.6), alpha)
        ctx.fill()
    elif kind == "lamp":
        cx, cy = 0.42, 1.22
        # cord
        a, b = v.p(cx, 3.2), v.p(cx, cy + 0.12)
        ctx.move_to(*a)
        ctx.line_to(*b)
        ctx.set_line_width(max(1.5, 0.012 * v.s))
        set_color(ctx, mix(col, C["muted"], 0.5), alpha)
        ctx.stroke()
        # bulb glow
        bx, by = v.p(cx, cy - 0.10)
        g = cairo.RadialGradient(bx, by, 0, bx, by, 0.32 * v.s)
        g.add_color_stop_rgba(0, 1, 0.9, 0.7, 0.55 * alpha * (1 - flash))
        g.add_color_stop_rgba(1, 1, 0.9, 0.7, 0)
        ctx.set_source(g)
        circle(ctx, bx, by, 0.32 * v.s)
        ctx.fill()
        circle(ctx, bx, by, 0.05 * v.s)
        set_color(ctx, hexc("#FFF4DD"), alpha)
        ctx.fill()
        # dome shade
        sx, sy = v.p(cx, cy - 0.06)
        ctx.new_path()
        ctx.arc(sx, sy, 0.16 * v.s, math.pi, 2 * math.pi)
        ctx.close_path()
        g = cairo.LinearGradient(sx - 0.16 * v.s, 0, sx + 0.16 * v.s, 0)
        g.add_color_stop_rgba(0, *mix(col, C["white"], 0.15)[:3], alpha)
        g.add_color_stop_rgba(1, *mix(col, C["bg0"], 0.35)[:3], alpha)
        ctx.set_source(g)
        ctx.fill()
        rounded_rect(ctx, sx - 0.17 * v.s, sy - 0.012 * v.s, 0.34 * v.s, 0.03 * v.s, 0.01 * v.s)
        set_color(ctx, mix(col, C["bg0"], 0.2), alpha)
        ctx.fill()
    ctx.restore()
    if glow > 0.01:
        _obstacle_glow(ctx, v, kind, col, glow * alpha)


def _obstacle_outline(ctx, v, kind):
    if kind == "box":
        x0, y0 = v.p(0.62, -0.30)
        x1, y1 = v.p(1.12, FLOOR_Y)
        rounded_rect(ctx, x0, y0, x1 - x0, y1 - y0, 0.015 * v.s)
    elif kind == "shelf":
        x0, y0 = v.p(-1.95, 0.72)
        x1, y1 = v.p(-0.85, 0.60)
        rounded_rect(ctx, x0, y0, x1 - x0, y1 - y0, 0.012 * v.s)
    elif kind == "lamp":
        circle(ctx, *v.p(0.42, 1.20), 0.19 * v.s)
    elif kind == "pedestal":
        x0, y0 = v.p(-0.17, -0.10)
        x1, y1 = v.p(0.17, FLOOR_Y)
        ctx.rectangle(x0, y0, x1 - x0, y1 - y0)
    elif kind == "floor":
        a, b = v.p(-2.4, FLOOR_Y), v.p(2.4, FLOOR_Y)
        ctx.move_to(*a)
        ctx.line_to(*b)


def _obstacle_glow(ctx, v, kind, col, a):
    stroke_glow(ctx, lambda: _obstacle_outline(ctx, v, kind), mix(col, C["white"], 0.25),
                max(2.0, 0.008 * v.s), glow=1.0, alpha=a, core=False)


def draw_environment(ctx, v, alpha=None, glow=None, flash=None, light=1.0):
    alpha = alpha or {}
    glow = glow or {}
    flash = flash or {}
    draw_light_cone(ctx, v, light * alpha.get("lamp", 1.0))
    for k in ("wall", "floor", "pedestal", "box", "shelf", "lamp"):
        draw_obstacle(ctx, v, k, alpha.get(k, 1.0), glow.get(k, 0.0), flash.get(k, 0.0))


# ----------------------------------------------------------------- arm
def arm_points(q):
    t1, t2 = q
    e = (ARM.L1 * math.cos(t1), ARM.L1 * math.sin(t1))
    d = (math.cos(t1 + t2), math.sin(t1 + t2))
    tip = (e[0] + ARM.L2 * d[0], e[1] + ARM.L2 * d[1])
    wrist = (tip[0] - GRIP_BACK * d[0], tip[1] - GRIP_BACK * d[1])
    return e, wrist, tip, d


def _link(ctx, v, p0, p1, r, base, alpha, hit=0.0, accent=None, accent_a=0.0):
    a0, a1 = v.p(*p0), v.p(*p1)
    rr = r * v.s
    ang = math.atan2(a1[1] - a0[1], a1[0] - a0[0])
    nx, ny = -math.sin(ang), math.cos(ang)
    col = mix(base, C["hit"], min(1.0, hit))
    capsule(ctx, a0, a1, rr)
    g = cairo.LinearGradient(a0[0] + nx * rr, a0[1] + ny * rr, a0[0] - nx * rr, a0[1] - ny * rr)
    g.add_color_stop_rgba(0, *mix(col, C["white"], 0.35)[:3], alpha)
    g.add_color_stop_rgba(0.45, *col[:3], alpha)
    g.add_color_stop_rgba(1, *mix(col, C["bg0"], 0.45)[:3], alpha)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_line_width(max(1.0, 0.006 * v.s))
    set_color(ctx, mix(col, C["bg0"], 0.6), alpha)
    ctx.stroke()
    # panel line
    m0 = (a0[0] + (a1[0] - a0[0]) * 0.18, a0[1] + (a1[1] - a0[1]) * 0.18)
    m1 = (a0[0] + (a1[0] - a0[0]) * 0.82, a0[1] + (a1[1] - a0[1]) * 0.82)
    ctx.move_to(m0[0] - nx * rr * 0.35, m0[1] - ny * rr * 0.35)
    ctx.line_to(m1[0] - nx * rr * 0.35, m1[1] - ny * rr * 0.35)
    ctx.set_line_width(max(1.0, 0.004 * v.s))
    set_color(ctx, mix(col, C["bg0"], 0.35), 0.6 * alpha)
    ctx.stroke()
    if accent is not None and accent_a > 0.01:
        ctx.move_to(m0[0] + nx * rr * 0.25, m0[1] + ny * rr * 0.25)
        ctx.line_to(m1[0] + nx * rr * 0.25, m1[1] + ny * rr * 0.25)
        ctx.set_line_width(max(1.5, 0.012 * v.s))
        set_color(ctx, accent, alpha * accent_a)
        ctx.stroke()


def _joint(ctx, v, p, r, alpha, ring=None, ring_a=0.0, spin=0.0):
    x, y = v.p(*p)
    rr = r * v.s
    circle(ctx, x, y, rr)
    g = cairo.RadialGradient(x - rr * 0.3, y - rr * 0.3, rr * 0.1, x, y, rr)
    g.add_color_stop_rgba(0, *mix(C["joint"], C["white"], 0.25)[:3], alpha)
    g.add_color_stop_rgba(1, *C["joint"][:3], alpha)
    ctx.set_source(g)
    ctx.fill()
    circle(ctx, x, y, rr * 0.82)
    ctx.set_line_width(max(1.0, 0.008 * v.s))
    set_color(ctx, mix(C["arm"], C["bg0"], 0.3), alpha)
    ctx.stroke()
    # bolts
    for k in range(6):
        a = spin + k * math.pi / 3
        circle(ctx, x + math.cos(a) * rr * 0.6, y + math.sin(a) * rr * 0.6, rr * 0.07)
    set_color(ctx, mix(C["arm"], C["bg0"], 0.4), alpha)
    ctx.fill()
    circle(ctx, x, y, rr * 0.22)
    set_color(ctx, mix(C["arm"], C["white"], 0.2), alpha)
    ctx.fill()
    if ring is not None and ring_a > 0.01:
        circle(ctx, x, y, rr * 1.18)
        ctx.set_line_width(max(2.0, 0.014 * v.s))
        set_color(ctx, ring, alpha * ring_a)
        ctx.stroke()


def draw_part(ctx, v, center, ang, alpha=1.0, dashed=False, glow=0.0):
    """the carried cube, centred at `center`, rotated with the gripper"""
    x, y = v.p(*center)
    s = PART * v.s
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(-ang + math.pi / 2)
    rounded_rect(ctx, -s / 2, -s / 2, s, s, s * 0.12)
    if dashed:
        ctx.set_dash([6, 5])
        ctx.set_line_width(2.2)
        set_color(ctx, C["part"], 0.8 * alpha)
        ctx.stroke()
    else:
        g = cairo.LinearGradient(-s / 2, -s / 2, s / 2, s / 2)
        g.add_color_stop_rgba(0, *mix(C["part"], C["white"], 0.4)[:3], alpha)
        g.add_color_stop_rgba(1, *mix(C["part"], C["bg0"], 0.25)[:3], alpha)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_line_width(1.5)
        set_color(ctx, mix(C["part"], C["bg0"], 0.5), alpha)
        ctx.stroke()
    ctx.restore()
    if glow > 0.01:
        glow_dot(ctx, x, y, s * 0.4, C["part"], glow * 0.5, halo=3.5)


def draw_gripper(ctx, v, wrist, d, alpha, hit=0.0, open_=0.0):
    col = mix(C["arm_dark"], C["hit"], min(1.0, hit))
    nx, ny = -d[1], d[0]
    half = 0.085 + 0.03 * open_
    pa = (wrist[0] + nx * half, wrist[1] + ny * half)
    pb = (wrist[0] - nx * half, wrist[1] - ny * half)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    # palm
    ctx.move_to(*v.p(*pa))
    ctx.line_to(*v.p(*pb))
    ctx.set_line_width(max(2.0, 0.036 * v.s))
    set_color(ctx, col, alpha)
    ctx.stroke()
    # fingers
    L = GRIP_BACK + 0.05
    for p in (pa, pb):
        q = (p[0] + d[0] * L, p[1] + d[1] * L)
        ctx.move_to(*v.p(*p))
        ctx.line_to(*v.p(*q))
    ctx.set_line_width(max(1.5, 0.024 * v.s))
    set_color(ctx, mix(col, C["white"], 0.15), alpha)
    ctx.stroke()


def draw_arm(ctx, v, q, alpha=1.0, hit=(0.0, 0.0), part=True, part_alpha=1.0,
             rings=(0.0, 0.0), accents=(0.0, 0.0), ghost=False, color=None, grip_open=0.0):
    t1, t2 = q
    e, wrist, tip, d = arm_points(q)
    if ghost:
        col = color or C["arm"]
        ctx.save()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(*v.p(0, 0))
        ctx.line_to(*v.p(*e))
        ctx.set_line_width(2 * ARM.r1 * v.s * 0.85)
        set_color(ctx, col, alpha)
        ctx.stroke()
        ctx.move_to(*v.p(*e))
        ctx.line_to(*v.p(*tip))
        ctx.set_line_width(2 * ARM.r2 * v.s * 0.85)
        ctx.stroke()
        ctx.restore()
        return
    _link(ctx, v, (0, 0), e, ARM.r1, C["arm"], alpha, hit[0], C["t1"], accents[0])
    _joint(ctx, v, (0, 0), 0.105, alpha, C["t1"], rings[0], spin=t1)
    _link(ctx, v, e, wrist, ARM.r2, mix(C["arm"], C["arm_dark"], 0.15), alpha, hit[1], C["t2"],
          accents[1])
    draw_gripper(ctx, v, wrist, d, alpha, hit[1], grip_open)
    if part:
        draw_part(ctx, v, tip, math.atan2(d[1], d[0]), alpha * part_alpha)
    _joint(ctx, v, e, 0.085, alpha, C["t2"], rings[1], spin=t1 + t2)


def contact_point(q, kinds=None):
    """approximate contact point between the arm and the nearest obstacle"""
    t1, t2 = q
    e, wrist, tip, d = arm_points(q)
    pts = np.concatenate([np.linspace([0, 0], e, 40)[6:], np.linspace(e, tip, 40)])
    best, bp = 1e9, (0, 0)
    for ob in ARM.obstacles:
        if kinds and ob.kind not in kinds:
            continue
        s = ob.sdf(pts[:, 0], pts[:, 1])
        k = int(np.argmin(s))
        if s[k] < best:
            best, bp = s[k], pts[k]
    return tuple(bp)


def angle_arcs(ctx, v, q, a1=1.0, a2=1.0, label=True, size=1.0):
    """theta1 measured from +x at the shoulder, theta2 from link 1's
    extension at the elbow"""
    t1, t2 = q
    e, wrist, tip, d = arm_points(q)
    if a1 > 0.01:
        x, y = v.p(0, 0)
        dashed_line(ctx, (x, y), v.p(0.55, 0), C["t1"], 2, (8, 6), 0.7 * a1)
        r = 0.34 * v.s * size
        ctx.new_path()
        if t1 >= 0:
            ctx.arc_negative(x, y, r, 0, -t1)
        else:
            ctx.arc(x, y, r, 0, -t1)
        ctx.set_line_width(4)
        set_color(ctx, C["t1"], a1)
        ctx.stroke()
        if label:
            m = -t1 / 2
            text(ctx, "θ₁", x + math.cos(m) * (r + 34), y + math.sin(m) * (r + 34), 38 * size,
                 LATIN, C["t1"], a1, align="center", valign="middle", italic=True)
    if a2 > 0.01:
        ex, ey = v.p(*e)
        ext = (e[0] + math.cos(t1) * 0.42, e[1] + math.sin(t1) * 0.42)
        dashed_line(ctx, (ex, ey), v.p(*ext), C["t2"], 2, (8, 6), 0.7 * a2)
        r = 0.26 * v.s * size
        ctx.new_path()
        if t2 >= 0:
            ctx.arc_negative(ex, ey, r, -t1, -(t1 + t2))
        else:
            ctx.arc(ex, ey, r, -t1, -(t1 + t2))
        ctx.set_line_width(4)
        set_color(ctx, C["t2"], a2)
        ctx.stroke()
        if label:
            m = -(t1 + t2 / 2)
            text(ctx, "θ₂", ex + math.cos(m) * (r + 34), ey + math.sin(m) * (r + 34), 38 * size,
                 LATIN, C["t2"], a2, align="center", valign="middle", italic=True)
