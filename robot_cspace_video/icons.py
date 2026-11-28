"""
Line-art illustrations for the outro (all drawn with cairo paths).
"""
import math

import cairo

from engine import C, set_color, mix, hexc, rounded_rect, circle, stroke_glow


def _seg(ctx, pts):
    ctx.new_path()
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)


def welding_robot(ctx, x, y, s, t, color, alpha=1.0):
    """articulated arm welding a car body, sparks flying"""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(s, s)
    w = 3.0 / s
    # car body being welded
    car = [(-20, 60), (-20, 30), (10, 30), (30, 8), (85, 8), (105, 30), (130, 34), (130, 60)]
    stroke_glow(ctx, lambda: _seg(ctx, car + [car[0]]), mix(color, C["white"], 0.1), w, 0.6,
                alpha * 0.55, core=False)
    for wx in (10, 100):
        stroke_glow(ctx, lambda wx=wx: (ctx.new_path(), ctx.arc(wx, 62, 13, 0, 2 * math.pi)),
                    color, w, 0.5, alpha * 0.55, core=False)
    # robot
    a1 = -1.95 + 0.12 * math.sin(t * 1.3)
    a2 = 1.35 + 0.15 * math.sin(t * 1.7 + 1)
    base = (-95, 70)
    sh = (-95, 20)
    el = (sh[0] + 70 * math.cos(a1 + math.pi), sh[1] + 70 * math.sin(a1 + math.pi))
    el = (sh[0] + 70 * math.cos(-1.2), sh[1] + 70 * math.sin(-1.2))
    th = -1.2 + a2
    tip = (el[0] + 75 * math.cos(th), el[1] + 75 * math.sin(th))
    stroke_glow(ctx, lambda: (ctx.new_path(), rounded_rect(ctx, -120, 58, 50, 14, 4)), color, w, 0.6,
                alpha, core=False)
    stroke_glow(ctx, lambda: _seg(ctx, [base, sh, el, tip]), color, w * 2.2, 0.9, alpha)
    for p, r in ((sh, 9), (el, 7)):
        ctx.new_path()
        circle(ctx, p[0], p[1], r)
        set_color(ctx, C["bg0"], alpha)
        ctx.fill_preserve()
        ctx.set_line_width(w)
        set_color(ctx, color, alpha)
        ctx.stroke()
    # sparks
    for k in range(14):
        ph = (t * 2.3 + k * 0.137) % 1.0
        ang = -math.pi / 2 + (k * 2.399) % 3.0 - 1.5
        r = 6 + ph * 40
        sx, sy = tip[0] + math.cos(ang) * r, tip[1] + math.sin(ang) * r + ph * ph * 25
        set_color(ctx, hexc("#FFD166"), alpha * (1 - ph))
        ctx.new_path()
        circle(ctx, sx, sy, 2.2 * (1 - ph) + 0.6)
        ctx.fill()
    g = cairo.RadialGradient(tip[0], tip[1], 0, tip[0], tip[1], 26)
    g.add_color_stop_rgba(0, 1, 0.95, 0.7, 0.9 * alpha)
    g.add_color_stop_rgba(1, 1, 0.8, 0.4, 0)
    ctx.set_source(g)
    ctx.new_path()
    circle(ctx, tip[0], tip[1], 26)
    ctx.fill()
    ctx.restore()


def surgical_robot(ctx, x, y, s, t, color, alpha=1.0):
    """patient-side cart with three slender arms over an operating table"""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(s, s)
    w = 3.0 / s
    # table + patient silhouette
    stroke_glow(ctx, lambda: _seg(ctx, [(-120, 52), (60, 52)]), color, w * 1.3, 0.6, alpha * 0.6,
                core=False)
    stroke_glow(ctx, lambda: _seg(ctx, [(-30, 52), (-30, 75)]), color, w, 0.5, alpha * 0.6, core=False)
    stroke_glow(ctx, lambda: (ctx.new_path(), rounded_rect(ctx, -110, 34, 150, 18, 9)), color, w, 0.5,
                alpha * 0.5, core=False)
    # tower
    stroke_glow(ctx, lambda: _seg(ctx, [(100, 75), (100, -70), (40, -70)]), color, w * 2, 0.8, alpha)
    stroke_glow(ctx, lambda: (ctx.new_path(), rounded_rect(ctx, 80, 62, 45, 14, 4)), color, w, 0.6,
                alpha, core=False)
    for k, off in enumerate((-60, -25, 10)):
        wob = 3 * math.sin(t * 1.6 + k)
        j1 = (40, -70)
        j2 = (off + 20, -40 + wob)
        j3 = (off, 25 + wob * 0.5)
        stroke_glow(ctx, lambda j2=j2, j3=j3: _seg(ctx, [j1, j2, j3]), color, w * 1.3, 0.8, alpha)
        ctx.new_path()
        circle(ctx, j2[0], j2[1], 4)
        set_color(ctx, color, alpha)
        ctx.fill()
    ctx.restore()


def mars_rover(ctx, x, y, s, t, color, alpha=1.0):
    """six-wheeled rover with a mast camera and an extended robotic arm"""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(s, s)
    w = 3.0 / s
    # ground
    stroke_glow(ctx, lambda: _seg(ctx, [(-130, 72), (-60, 70), (20, 74), (130, 71)]),
                hexc("#E9875E"), w, 0.4, alpha * 0.5, core=False)
    # wheels and rocker-bogie
    for wx in (-70, -15, 45):
        stroke_glow(ctx, lambda wx=wx: (ctx.new_path(), ctx.arc(wx, 56, 14, 0, 2 * math.pi)), color,
                    w, 0.6, alpha, core=False)
    stroke_glow(ctx, lambda: _seg(ctx, [(-70, 56), (-45, 25), (-15, 56)]), color, w, 0.5, alpha,
                core=False)
    stroke_glow(ctx, lambda: _seg(ctx, [(-45, 25), (10, 22), (45, 56)]), color, w, 0.5, alpha, core=False)
    # body
    stroke_glow(ctx, lambda: (ctx.new_path(), rounded_rect(ctx, -60, -5, 105, 28, 5)), color, w * 1.2,
                0.8, alpha)
    # mast with camera head
    stroke_glow(ctx, lambda: _seg(ctx, [(-40, -5), (-40, -60)]), color, w * 1.2, 0.6, alpha, core=False)
    stroke_glow(ctx, lambda: (ctx.new_path(), rounded_rect(ctx, -55, -76, 32, 16, 4)), color, w, 0.6,
                alpha, core=False)
    # arm reaching to a rock
    a = 0.25 * math.sin(t * 1.2)
    p0 = (45, 5)
    p1 = (95, -25 + 6 * a)
    p2 = (118, 35 + 4 * a)
    stroke_glow(ctx, lambda: _seg(ctx, [p0, p1, p2]), C["part"], w * 1.6, 0.9, alpha)
    stroke_glow(ctx, lambda: (ctx.new_path(), ctx.arc(126, 62, 9, math.pi, 2 * math.pi)),
                hexc("#E9875E"), w, 0.5, alpha, core=False)
    ctx.restore()
