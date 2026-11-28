"""
Drawing of the configuration-space panel (the theta1/theta2 square).
"""
import math

import cairo
import numpy as np

from engine import (C, set_color, rounded_rect, text, MONO, LATIN, SANS_MED, mix, with_alpha,
                    surface_from_rgba, draw_image, glow_dot, stroke_glow, arrow_head, hexc,
                    circle)
import data as DATA

TAU = 2 * math.pi
KINDS = DATA.KINDS


class Panel:
    def __init__(self, x, y, size):
        self.x, self.y, self.size = x, y, size

    def p(self, t1, t2):
        return (self.x + (t1 + math.pi) / TAU * self.size,
                self.y + (math.pi - t2) / TAU * self.size)

    def inv(self, sx, sy):
        return ((sx - self.x) / self.size * TAU - math.pi, math.pi - (sy - self.y) / self.size * TAU)

    def lerp(self, o, t):
        return Panel(self.x + (o.x - self.x) * t, self.y + (o.y - self.y) * t,
                     self.size + (o.size - self.size) * t)

    def clip(self, ctx):
        ctx.rectangle(self.x, self.y, self.size, self.size)
        ctx.clip()


# ----------------------------------------------------------------- cached images
_IMG = {}


def _edge(cov):
    gy, gx = np.gradient(cov)
    e = np.clip(np.hypot(gx, gy) * 2.2, 0, 1)
    return e


def kind_surface(kind, fill=0.80):
    key = ("kind", kind, fill)
    if key not in _IMG:
        D = DATA.load()
        cov = D["cov"][kind][::-1]           # row 0 = theta2 = +pi at the top
        col = {"floor": C["floor"], "pedestal": C["pedestal"], "box": C["box"],
               "shelf": C["shelf"], "lamp": C["lamp"]}[kind]
        if kind in ("floor", "pedestal"):
            col = mix(col, C["white"], 0.18)
        e = _edge(cov)
        rgb = np.empty(cov.shape + (3,), np.float32)
        hi = np.array(mix(col, C["white"], 0.45)[:3], np.float32)
        base = np.array(col[:3], np.float32)
        rgb[:] = base
        rgb = rgb * (1 - e[..., None]) + hi * e[..., None]
        a = np.clip(cov * fill + e * 0.6, 0, 1)
        _IMG[key] = surface_from_rgba(np.dstack([rgb, a]))
    return _IMG[key]


def all_surface(color=None, fill=0.85):
    key = ("all", color, fill)
    if key not in _IMG:
        D = DATA.load()
        cov = np.zeros_like(D["cov"]["box"])
        for k in KINDS:
            cov = np.maximum(cov, D["cov"][k])
        cov = cov[::-1]
        col = color or C["hit"]
        e = _edge(cov)
        rgb = np.empty(cov.shape + (3,), np.float32)
        rgb[:] = np.array(col[:3], np.float32)
        hi = np.array(mix(col, C["white"], 0.5)[:3], np.float32)
        rgb = rgb * (1 - e[..., None]) + hi * e[..., None]
        _IMG[key] = surface_from_rgba(np.dstack([rgb, np.clip(cov * fill + e * 0.5, 0, 1)]))
    return _IMG[key]


# ----------------------------------------------------------------- frame / axes
def deg_label(d):
    if d == 0:
        return "0°"
    return ("−" if d < 0 else "+") + f"{abs(d)}°"


def draw_frame(ctx, P, alpha=1.0, grid=1.0, ticks=1.0, labels=1.0, draw=1.0, bg=1.0):
    if alpha <= 0.01:
        return
    x, y, s = P.x, P.y, P.size
    ctx.save()
    # background
    if bg > 0:
        rounded_rect(ctx, x - 6, y - 6, s + 12, s + 12, 10)
        set_color(ctx, hexc("#070C16", 0.92), alpha * bg)
        ctx.fill()
    # grid every 30 deg
    if grid > 0:
        for k in range(1, 12):
            gx = x + s * k / 12
            gy = y + s * k / 12
            major = k == 6
            a = (0.16 if major else 0.07) * grid * alpha
            ctx.move_to(gx, y)
            ctx.line_to(gx, y + s * draw)
            ctx.move_to(x, gy)
            ctx.line_to(x + s * draw, gy)
            ctx.set_line_width(1.6 if major else 1.0)
            set_color(ctx, hexc("#A9BEE6"), a)
            ctx.stroke()
    # border, drawn progressively
    ctx.set_line_width(2)
    set_color(ctx, hexc("#9FB2D6"), 0.55 * alpha)
    per = draw * 4
    pts = [(x, y + s), (x + s, y + s), (x + s, y), (x, y), (x, y + s)]
    ctx.move_to(*pts[0])
    for k in range(4):
        f = min(1.0, max(0.0, per - k))
        if f <= 0:
            break
        a, b = pts[k], pts[k + 1]
        ctx.line_to(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
    ctx.stroke()
    # ticks & tick labels
    if ticks > 0:
        for d in (-180, -90, 0, 90, 180):
            tx = x + s * (d + 180) / 360
            ty = y + s * (180 - d) / 360
            text(ctx, deg_label(d), tx, y + s + 34, 20, MONO, C["t1"], 0.85 * ticks * alpha,
                 align="center")
            text(ctx, deg_label(d), x - 14, ty, 20, MONO, C["t2"], 0.85 * ticks * alpha,
                 align="right", valign="middle")
    if labels > 0:
        text(ctx, "θ₁", x + s / 2, y + s + 78, 40, LATIN, C["t1"], labels * alpha, align="center",
             italic=True)
        text(ctx, "θ₂", x - 96, y + s / 2, 40, LATIN, C["t2"], labels * alpha, align="center",
             valign="middle", italic=True)
    ctx.restore()


def draw_cobs(ctx, P, alphas, reveal=None, fill_all=None):
    """alphas: kind -> alpha.  reveal: fraction of theta1 range revealed (scan)."""
    ctx.save()
    if reveal is not None:
        ctx.rectangle(P.x, P.y, P.size * reveal, P.size)
        ctx.clip()
    if fill_all is not None and fill_all[1] > 0:
        draw_image(ctx, all_surface(fill_all[0]), P.x, P.y, P.size, P.size, fill_all[1])
    for k in KINDS:
        a = alphas.get(k, 0.0)
        if a > 0.01:
            draw_image(ctx, kind_surface(k), P.x, P.y, P.size, P.size, a)
    ctx.restore()


# ----------------------------------------------------------------- points & curves
def wrapped(q):
    return ((q[0] + math.pi) % TAU - math.pi, (q[1] + math.pi) % TAU - math.pi)


def draw_dot(ctx, P, q, alpha=1.0, color=None, r=9, cross=0.0):
    if alpha <= 0.01:
        return
    t1, t2 = wrapped(q)
    x, y = P.p(t1, t2)
    if cross > 0.01:   # projection lines to the axes
        ctx.save()
        ctx.set_dash([5, 5])
        ctx.set_line_width(1.5)
        set_color(ctx, C["t1"], 0.6 * cross * alpha)
        ctx.move_to(x, y)
        ctx.line_to(x, P.y + P.size)
        ctx.stroke()
        set_color(ctx, C["t2"], 0.6 * cross * alpha)
        ctx.move_to(x, y)
        ctx.line_to(P.x, y)
        ctx.stroke()
        ctx.restore()
    glow_dot(ctx, x, y, r, color or hexc("#BFF6FF"), alpha)


def _poly_offsets(ctx, P, qs, offsets, fn):
    for ox, oy in offsets:
        ctx.new_path()
        for k, (a, b) in enumerate(qs):
            x, y = P.p(a + ox, b + oy)
            if k == 0:
                ctx.move_to(x, y)
            else:
                ctx.line_to(x, y)
        fn()


def _needed_offsets(qs):
    lo = qs.min(0)
    hi = qs.max(0)
    offs = []
    for kx in range(-3, 4):
        for ky in range(-3, 4):
            ox, oy = kx * TAU, ky * TAU
            if hi[0] + ox < -math.pi or lo[0] + ox > math.pi:
                continue
            if hi[1] + oy < -math.pi or lo[1] + oy > math.pi:
                continue
            offs.append((ox, oy))
    return offs


def draw_curve(ctx, P, qs, color, width=3.0, alpha=1.0, glow=1.0, dash=None, core=True):
    """continuous (unwrapped) joint-space curve, drawn on the torus square
    (wraps through the edges)."""
    qs = np.asarray(qs, float)
    if len(qs) < 2 or alpha <= 0.01:
        return
    ctx.save()
    P.clip(ctx)
    offs = _needed_offsets(qs)
    for ox, oy in offs:
        def path():
            ctx.new_path()
            for k, (a, b) in enumerate(qs):
                x, y = P.p(a + ox, b + oy)
                if k == 0:
                    ctx.move_to(x, y)
                else:
                    ctx.line_to(x, y)
        if dash:
            ctx.set_dash(dash)
            path()
            ctx.set_line_width(width)
            set_color(ctx, color, alpha)
            ctx.stroke()
        else:
            stroke_glow(ctx, path, color, width, glow, alpha, core)
    ctx.restore()


def draw_trail(ctx, P, qs, color, width=3.0, alpha=1.0, segments=24):
    """fading trail: older parts more transparent"""
    qs = np.asarray(qs, float)
    n = len(qs)
    if n < 2:
        return
    edges = np.linspace(0, n - 1, segments + 1).astype(int)
    for k in range(segments):
        a, b = edges[k], edges[k + 1] + 1
        f = (k + 1) / segments
        draw_curve(ctx, P, qs[a:b], color, width * (0.5 + 0.5 * f), alpha * f ** 1.5, glow=0.6,
                   core=False)


def draw_marker(ctx, P, q, label, color, alpha=1.0, pulse=0.0, r=13):
    if alpha <= 0.01:
        return
    x, y = P.p(*wrapped(q))
    ctx.save()
    if pulse > 0:
        circle(ctx, x, y, r * (1.5 + 2.5 * pulse))
        ctx.set_line_width(2)
        set_color(ctx, color, alpha * (1 - pulse) * 0.8)
        ctx.stroke()
    circle(ctx, x, y, r)
    set_color(ctx, hexc("#05080E"), alpha * 0.85)
    ctx.fill_preserve()
    ctx.set_line_width(3)
    set_color(ctx, color, alpha)
    ctx.stroke()
    circle(ctx, x, y, r * 0.42)
    set_color(ctx, color, alpha)
    ctx.fill()
    text(ctx, label, x + r + 10, y - r - 4, 26, SANS_MED, color, alpha)
    ctx.restore()


def edge_arrows(ctx, P, a_lr=0.0, a_tb=0.0, t=0.0):
    """topology-diagram style edge identification arrows"""
    x, y, s = P.x, P.y, P.size
    ctx.save()
    if a_lr > 0.01:
        for ex in (x, x + s):
            stroke_glow(ctx, lambda ex=ex: (ctx.new_path(), ctx.move_to(ex, y + s), ctx.line_to(ex, y)),
                        C["t1"], 4, 1.0, a_lr, core=False)
            for f in (0.42, 0.58):
                arrow_head(ctx, ex, y + s * (1 - f) - 6, -math.pi / 2, 22, C["t1"], a_lr)
    if a_tb > 0.01:
        for ey in (y, y + s):
            stroke_glow(ctx, lambda ey=ey: (ctx.new_path(), ctx.move_to(x, ey), ctx.line_to(x + s, ey)),
                        C["t2"], 4, 1.0, a_tb, core=False)
            for f in (0.40, 0.47, 0.60, 0.67):
                pass
            for f in (0.44, 0.50):
                arrow_head(ctx, x + s * f + 8, ey, 0, 22, C["t2"], a_tb)
            for f in (0.56, 0.62):
                arrow_head(ctx, x + s * f + 8, ey, 0, 22, C["t2"], a_tb)
    ctx.restore()


# ----------------------------------------------------------------- wavefront
_WAVE = {}


def wave_surface(D_now, alpha=1.0, band=9.0, front=6.0):
    """Dijkstra distance field revealed up to D_now (cells)."""
    D = DATA.load()
    dist = D["dist"][::-1]
    finite = np.isfinite(dist)
    dmax = float(np.nanmax(np.where(finite, dist, np.nan)))
    m = finite & (dist <= D_now)
    u = np.where(finite, dist / dmax, 0)
    c0 = np.array(C["wave0"][:3])
    c1 = np.array(C["wave1"][:3])
    c2 = np.array(C["wave2"][:3])
    uu = u[..., None]
    col = np.where(uu < 0.5, c0 * (1 - uu * 2) + c1 * (uu * 2), c1 * (2 - uu * 2) + c2 * (uu * 2 - 1))
    # contour bands (ripples)
    rip = 0.5 + 0.5 * np.cos(np.where(finite, dist, 0) / band * TAU)
    a = (0.30 + 0.22 * rip) * m
    # bright front
    fr = np.exp(-((D_now - np.where(finite, dist, -1e9)) / front) ** 2) * m
    col = col * (1 - fr[..., None] * 0.7) + fr[..., None] * 0.7
    a = np.clip(a + fr * 0.8, 0, 1) * alpha
    return surface_from_rgba(np.dstack([col, a]).astype(np.float32))


def draw_wave(ctx, P, D_now, alpha=1.0):
    if alpha <= 0.01 or D_now <= 0:
        return
    surf = wave_surface(D_now, alpha)
    draw_image(ctx, surf, P.x, P.y, P.size, P.size, 1.0, cairo.FILTER_BILINEAR)


# ----------------------------------------------------------------- RRT
def rrt_edges(n):
    D = DATA.load()
    nodes, parent = D["rrt_nodes"], D["rrt_parent"]
    out = []
    for k in range(1, min(n, len(nodes))):
        p = nodes[parent[k]]
        d = (nodes[k] - p + math.pi) % TAU - math.pi
        out.append((p, p + d))
    return out


def draw_rrt(ctx, P, n, alpha=1.0, color=None, width=1.8, newest_glow=8, grow=1.0):
    """draw the first n RRT edges; the last one can be partially grown"""
    if alpha <= 0.01 or n < 1:
        return
    color = color or C["t2"]
    edges = rrt_edges(int(math.ceil(n)) + 1)
    ctx.save()
    P.clip(ctx)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    full = int(n)
    for idx, (a, b) in enumerate(edges[: full]):
        for ox, oy in _needed_offsets(np.array([a, b])):
            ctx.move_to(*P.p(a[0] + ox, a[1] + oy))
            ctx.line_to(*P.p(b[0] + ox, b[1] + oy))
    ctx.set_line_width(width)
    set_color(ctx, color, 0.85 * alpha)
    ctx.stroke()
    # recent edges glow
    lo = max(0, full - newest_glow)
    for idx in range(lo, min(full, len(edges))):
        a, b = edges[idx]
        f = (idx - lo + 1) / max(1, full - lo)
        for ox, oy in _needed_offsets(np.array([a, b])):
            stroke_glow(ctx, lambda: (ctx.new_path(), ctx.move_to(*P.p(a[0] + ox, a[1] + oy)),
                                      ctx.line_to(*P.p(b[0] + ox, b[1] + oy))),
                        mix(color, C["white"], 0.4), width * 1.3, 0.8, alpha * f, core=False)
    ctx.restore()
