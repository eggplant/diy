"""
A tiny motion-graphics engine on top of cairo: easing, colour, text with
real subscripts, glowing strokes, numpy <-> cairo images and subtitles.
"""
import math

import cairo
import numpy as np

W, H = 1920, 1080

SANS = "Noto Sans CJK SC"
SANS_MED = "Noto Sans CJK SC Medium"
SANS_BLACK = "Noto Sans CJK SC Black"
SANS_LIGHT = "Noto Sans CJK SC Light"
LATIN = "Inter"
LATIN_DISP = "Inter Display"
MONO = "JetBrains Mono"


# ----------------------------------------------------------------- colour
def hexc(h, a=1.0):
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a)


def mix(c1, c2, t):
    return tuple(a + (b - a) * t for a, b in zip(c1, c2))


def with_alpha(c, a):
    return (c[0], c[1], c[2], c[3] * a if len(c) > 3 else a)


C = dict(
    bg0=hexc("#05080E"), bg1=hexc("#0C1320"), panel=hexc("#0A111D"),
    grid=hexc("#8CA6D8", 0.07), text=hexc("#EAF0F7"), muted=hexc("#8A97AB"),
    dim=hexc("#4A5568"),
    t1=hexc("#FFD166"), t2=hexc("#4CC9F0"),
    arm=hexc("#DCE4EE"), arm_dark=hexc("#8E9BB0"), joint=hexc("#1A2333"),
    part=hexc("#6BFFB8"), path=hexc("#6BFFB8"), hit=hexc("#FF3B4E"),
    floor=hexc("#6C7A93"), pedestal=hexc("#4A566D"), box=hexc("#E9875E"),
    shelf=hexc("#B388FF"), lamp=hexc("#FF6B9A"), wall=hexc("#3A4559"),
    wave0=hexc("#2EC4FF"), wave1=hexc("#7B61FF"), wave2=hexc("#FF61D2"),
    white=hexc("#FFFFFF"), black=hexc("#000000"),
)


# ----------------------------------------------------------------- time helpers
def clamp01(x):
    return 0.0 if x <= 0 else 1.0 if x >= 1 else x


def lerp(a, b, t):
    return a + (b - a) * t


def ramp(t, a, b):
    if b <= a:
        return 1.0 if t >= b else 0.0
    return clamp01((t - a) / (b - a))


def smooth(x):            # smootherstep
    x = clamp01(x)
    return x * x * x * (x * (x * 6 - 15) + 10)


def ease_in_out(x):
    x = clamp01(x)
    return 4 * x * x * x if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def ease_in(x):
    x = clamp01(x)
    return x * x * x


def back_out(x, s=1.70158):
    x = clamp01(x)
    return 1 + (s + 1) * (x - 1) ** 3 + s * (x - 1) ** 2


def elastic_out(x):
    x = clamp01(x)
    if x in (0.0, 1.0):
        return x
    return 2 ** (-10 * x) * math.sin((x * 10 - 0.75) * (2 * math.pi / 3)) + 1


def ease(t, a, b, fn=smooth):
    return fn(ramp(t, a, b))


def window(t, a, b, c, d, fn=smooth):
    """0 before a, rises to 1 at b, stays, falls back to 0 between c and d"""
    return fn(ramp(t, a, b)) * (1 - fn(ramp(t, c, d)))


# ----------------------------------------------------------------- paths & shapes
def set_color(ctx, c, alpha=1.0):
    ctx.set_source_rgba(c[0], c[1], c[2], (c[3] if len(c) > 3 else 1.0) * alpha)


def rounded_rect(ctx, x, y, w, h, r):
    r = max(0.0, min(r, w / 2, h / 2))
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def circle(ctx, x, y, r):
    ctx.new_sub_path()
    ctx.arc(x, y, max(r, 0.01), 0, 2 * math.pi)


def capsule(ctx, p0, p1, r):
    (x0, y0), (x1, y1) = p0, p1
    a = math.atan2(y1 - y0, x1 - x0)
    ctx.new_sub_path()
    ctx.arc(x1, y1, r, a - math.pi / 2, a + math.pi / 2)
    ctx.arc(x0, y0, r, a + math.pi / 2, a + 3 * math.pi / 2)
    ctx.close_path()


def polyline(ctx, pts):
    ctx.new_path()
    first = True
    for x, y in pts:
        if first:
            ctx.move_to(x, y)
            first = False
        else:
            ctx.line_to(x, y)


def stroke_glow(ctx, path_fn, color, width, glow=1.0, alpha=1.0, core=True):
    """stroke a path with a soft glow (stack of wider, fainter strokes)"""
    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    if glow > 0:
        for k, (wmul, a) in enumerate(((7.0, 0.05), (4.2, 0.08), (2.4, 0.14))):
            path_fn()
            ctx.set_line_width(width * wmul * (0.6 + 0.4 * glow))
            set_color(ctx, color, a * glow * alpha)
            ctx.stroke()
    path_fn()
    ctx.set_line_width(width)
    set_color(ctx, color, alpha)
    ctx.stroke()
    if core:
        path_fn()
        ctx.set_line_width(max(1.0, width * 0.35))
        set_color(ctx, mix(color, C["white"], 0.65), alpha * 0.9)
        ctx.stroke()
    ctx.restore()


def glow_dot(ctx, x, y, r, color, alpha=1.0, halo=3.2):
    g = cairo.RadialGradient(x, y, 0, x, y, r * halo)
    g.add_color_stop_rgba(0, color[0], color[1], color[2], 0.55 * alpha)
    g.add_color_stop_rgba(0.35, color[0], color[1], color[2], 0.18 * alpha)
    g.add_color_stop_rgba(1, color[0], color[1], color[2], 0)
    ctx.set_source(g)
    circle(ctx, x, y, r * halo)
    ctx.fill()
    set_color(ctx, color, alpha)
    circle(ctx, x, y, r)
    ctx.fill()
    set_color(ctx, C["white"], 0.85 * alpha)
    circle(ctx, x, y, r * 0.45)
    ctx.fill()


def arrow_head(ctx, x, y, ang, size, color, alpha=1.0):
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(ang)
    ctx.move_to(0, 0)
    ctx.line_to(-size, size * 0.55)
    ctx.line_to(-size * 0.72, 0)
    ctx.line_to(-size, -size * 0.55)
    ctx.close_path()
    set_color(ctx, color, alpha)
    ctx.fill()
    ctx.restore()


def arrow(ctx, p0, p1, color, width=3, head=14, alpha=1.0, progress=1.0):
    x0, y0 = p0
    x1, y1 = p1
    x1, y1 = x0 + (x1 - x0) * progress, y0 + (y1 - y0) * progress
    ang = math.atan2(y1 - y0, x1 - x0)
    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(x0, y0)
    ctx.line_to(x1 - math.cos(ang) * head * 0.6, y1 - math.sin(ang) * head * 0.6)
    ctx.set_line_width(width)
    set_color(ctx, color, alpha)
    ctx.stroke()
    ctx.restore()
    if progress > 0.05:
        arrow_head(ctx, x1, y1, ang, head, color, alpha)


def dashed_line(ctx, p0, p1, color, width=2, dash=(10, 8), alpha=1.0, offset=0.0):
    ctx.save()
    ctx.set_dash(list(dash), offset)
    ctx.move_to(*p0)
    ctx.line_to(*p1)
    ctx.set_line_width(width)
    set_color(ctx, color, alpha)
    ctx.stroke()
    ctx.restore()


# ----------------------------------------------------------------- text
_SUB = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9"}
_SUP = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}


def _face(ctx, family, size, bold=False, italic=False):
    ctx.select_font_face(family,
                         cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)


def _runs(s):
    """split into (text, kind) runs; kind: n=normal, sub, sup"""
    out = []
    for ch in s:
        kind = "sub" if ch in _SUB else "sup" if ch in _SUP else "n"
        ch2 = _SUB.get(ch) or _SUP.get(ch) or ch
        if out and out[-1][1] == kind:
            out[-1][0] += ch2
        else:
            out.append([ch2, kind])
    return out


def text_width(ctx, s, size=36, family=SANS, bold=False, italic=False, spacing=0.0):
    w = 0.0
    for part, kind in _runs(s):
        sz = size * (0.62 if kind != "n" else 1.0)
        _face(ctx, family, sz, bold, italic)
        w += ctx.text_extents(part).x_advance + spacing * len(part)
    return w


def text(ctx, s, x, y, size=36, family=SANS, color=None, alpha=1.0, align="left",
         bold=False, italic=False, spacing=0.0, valign="baseline", outline=None):
    """draw text; handles unicode sub/superscript digits.  returns width"""
    if alpha <= 0.002:
        return 0.0
    color = color or C["text"]
    w = text_width(ctx, s, size, family, bold, italic, spacing)
    if align == "center":
        x -= w / 2
    elif align == "right":
        x -= w
    if valign == "middle":
        y += size * 0.36
    elif valign == "top":
        y += size * 0.88
    ctx.save()
    for part, kind in _runs(s):
        sz = size * (0.62 if kind != "n" else 1.0)
        dy = size * 0.22 if kind == "sub" else -size * 0.42 if kind == "sup" else 0
        _face(ctx, family, sz, bold, italic)
        if spacing:
            for ch in part:
                ctx.move_to(x, y + dy)
                ctx.text_path(ch)
                x += ctx.text_extents(ch).x_advance + spacing
        else:
            ctx.move_to(x, y + dy)
            ctx.text_path(part)
            x += ctx.text_extents(part).x_advance
    if outline:
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        set_color(ctx, outline[0], alpha * outline[2] if len(outline) > 2 else alpha)
        ctx.set_line_width(outline[1])
        ctx.stroke_preserve()
    set_color(ctx, color, alpha)
    ctx.fill()
    ctx.restore()
    return w


def text_reveal(ctx, s, x, y, prog, size=36, family=SANS, color=None, alpha=1.0, align="left",
                bold=False, stagger=0.6, rise=0.35, spacing=0.0):
    """per-character fade-up reveal; prog in [0,1]"""
    color = color or C["text"]
    w = text_width(ctx, s, size, family, bold, False, spacing)
    if align == "center":
        x -= w / 2
    elif align == "right":
        x -= w
    n = max(1, len(s))
    for i, ch in enumerate(s):
        a0 = (i / n) * stagger
        p = ease_out(ramp(prog, a0, a0 + (1 - stagger)))
        cw = text_width(ctx, ch, size, family, bold, False) + spacing
        if p > 0:
            text(ctx, ch, x, y + (1 - p) * size * rise, size, family, color, alpha * p, bold=bold)
        x += cw
    return w


def rich(ctx, runs, x, y, size=40, align="left", alpha=1.0, measure=False):
    """runs: list of (text, style) where style keys: f(amily), i(talic),
    b(old), c(olor), s(cale), dy.  Used for formulas."""
    def width():
        w = 0.0
        for t, st in runs:
            sz = size * st.get("s", 1.0)
            _face(ctx, st.get("f", LATIN), sz, st.get("b", False), st.get("i", False))
            w += ctx.text_extents(t).x_advance + st.get("pad", 0) * size
        return w
    w = width()
    if measure:
        return w
    if align == "center":
        x -= w / 2
    elif align == "right":
        x -= w
    for t, st in runs:
        sz = size * st.get("s", 1.0)
        _face(ctx, st.get("f", LATIN), sz, st.get("b", False), st.get("i", False))
        ctx.move_to(x + st.get("padl", 0) * size, y + st.get("dy", 0) * size)
        set_color(ctx, st.get("c", C["text"]), alpha * st.get("a", 1.0))
        ctx.show_text(t)
        x += ctx.text_extents(t).x_advance + st.get("pad", 0) * size
    return w


# math styling helpers for rich()
def mv(s, c=None):               # math variable (italic)
    return (s, dict(f=LATIN, i=True, c=c or C["text"]))


def mo(s, c=None, pad=0.0):      # math operator / upright
    return (s, dict(f=LATIN, c=c or C["text"], pad=pad))


def msub(s, c=None):
    return (s, dict(f=LATIN, s=0.62, dy=0.24, c=c or C["text"], pad=0.04))


# ----------------------------------------------------------------- images
def surface_from_rgba(rgba):
    """float or uint8 array [h, w, 4] with straight alpha -> cairo surface"""
    a = np.asarray(rgba)
    if a.dtype != np.uint8:
        a = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
    h, w = a.shape[:2]
    alpha = a[..., 3:4].astype(np.uint16)
    pm = (a[..., :3].astype(np.uint16) * alpha // 255).astype(np.uint8)
    bgra = np.empty((h, w, 4), np.uint8)
    bgra[..., 0] = pm[..., 2]
    bgra[..., 1] = pm[..., 1]
    bgra[..., 2] = pm[..., 0]
    bgra[..., 3] = a[..., 3]
    stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, w)
    if stride != w * 4:
        buf = np.zeros((h, stride), np.uint8)
        buf[:, : w * 4] = bgra.reshape(h, w * 4)
    else:
        buf = np.ascontiguousarray(bgra.reshape(h, w * 4))
    # pycairo keeps a reference to the buffer for the surface's lifetime
    return cairo.ImageSurface.create_for_data(memoryview(buf), cairo.FORMAT_ARGB32, w, h, stride)


def draw_image(ctx, surf, x, y, w, h, alpha=1.0, filt=cairo.FILTER_GOOD):
    if alpha <= 0.002:
        return
    sw, sh = surf.get_width(), surf.get_height()
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(w / sw, h / sh)
    ctx.set_source_surface(surf, 0, 0)
    ctx.get_source().set_filter(filt)
    ctx.rectangle(0, 0, sw, sh)
    ctx.clip()
    ctx.paint_with_alpha(alpha)
    ctx.restore()


# ----------------------------------------------------------------- background
_BG_CACHE = {}


def background(ctx, t, grid_alpha=1.0, tint=None):
    key = ("bg", tint)
    if key not in _BG_CACHE:
        s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        c = cairo.Context(s)
        g = cairo.RadialGradient(W * 0.5, H * 0.42, 50, W * 0.5, H * 0.5, W * 0.75)
        top = tint or C["bg1"]
        g.add_color_stop_rgb(0, *top[:3])
        g.add_color_stop_rgb(1, *C["bg0"][:3])
        c.set_source(g)
        c.paint()
        # faint dot grid
        for gx in range(0, W + 1, 48):
            for gy in range(0, H + 1, 48):
                c.rectangle(gx - 1, gy - 1, 2, 2)
        set_color(c, hexc("#9FB4DA", 0.05))
        c.fill()
        _BG_CACHE[key] = s
    ctx.set_source_surface(_BG_CACHE[key], 0, 0)
    ctx.paint()


_VIG = {}


def vignette(ctx, strength=0.55):
    if "v" not in _VIG:
        s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        c = cairo.Context(s)
        g = cairo.RadialGradient(W / 2, H / 2, H * 0.45, W / 2, H / 2, W * 0.72)
        g.add_color_stop_rgba(0, 0, 0, 0, 0)
        g.add_color_stop_rgba(1, 0, 0, 0, 1)
        c.set_source(g)
        c.paint()
        _VIG["v"] = s
    ctx.set_source_surface(_VIG["v"], 0, 0)
    ctx.paint_with_alpha(strength)


# ----------------------------------------------------------------- subtitles
def subtitle(ctx, s, alpha, y=H - 74, size=40):
    if alpha <= 0.01 or not s:
        return
    w = text_width(ctx, s, size, SANS_MED)
    pad_x, pad_y = 28, 14
    ctx.save()
    rounded_rect(ctx, W / 2 - w / 2 - pad_x, y - size - pad_y + 6, w + 2 * pad_x, size + 2 * pad_y, 14)
    set_color(ctx, hexc("#03060B", 0.62), alpha)
    ctx.fill()
    text(ctx, s, W / 2, y, size, SANS_MED, C["text"], alpha, align="center")
    ctx.restore()


def label_box(ctx, s, x, y, size=26, color=None, alpha=1.0, family=SANS_MED, align="center",
              bg=hexc("#05080E", 0.78), pad=(12, 7), border=None):
    color = color or C["text"]
    if alpha <= 0.01:
        return
    w = text_width(ctx, s, size, family)
    if align == "center":
        x0 = x - w / 2
    elif align == "right":
        x0 = x - w
    else:
        x0 = x
    rounded_rect(ctx, x0 - pad[0], y - size * 0.5 - pad[1], w + 2 * pad[0], size + 2 * pad[1], 8)
    set_color(ctx, bg, alpha)
    ctx.fill_preserve()
    set_color(ctx, border or with_alpha(color, 0.55), alpha)
    ctx.set_line_width(1.5)
    ctx.stroke()
    text(ctx, s, x0, y, size, family, color, alpha, valign="middle")


_CJK = __import__("re").compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef✓]+")


def text_mix(ctx, s, x, y, size=24, color=None, alpha=1.0, align="left", latin=MONO, cjk=SANS_MED,
             valign="baseline"):
    """text whose CJK runs use a CJK font and everything else `latin`"""
    runs, pos = [], 0
    for m in _CJK.finditer(s):
        if m.start() > pos:
            runs.append((s[pos:m.start()], latin))
        runs.append((m.group(), cjk))
        pos = m.end()
    if pos < len(s):
        runs.append((s[pos:], latin))
    w = sum(text_width(ctx, r, size, f) for r, f in runs)
    if align == "center":
        x -= w / 2
    elif align == "right":
        x -= w
    for r, f in runs:
        x += text(ctx, r, x, y, size, f, color, alpha, valign=valign)
    return w
