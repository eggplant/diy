"""
A generic six-axis industrial arm built from boxes and cylinders, posed with
a real kinematic chain (4x4 transforms) and drawn by three_d.render_polys.
"""
import math

import numpy as np

import three_d as T3
from engine import hexc, C

BODY = hexc("#D5DCE6")
DARK = hexc("#3B4658")
ACC = hexc("#FFB547")
TOOL = hexc("#9AA6B8")


def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    if axis == "x":
        M[1:3, 1:3] = [[c, -s], [s, c]]
    elif axis == "y":
        M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s, -s, c
    else:
        M[0:2, 0:2] = [[c, -s], [s, c]]
    return M


def trans(x, y, z):
    M = np.eye(4)
    M[:3, 3] = (x, y, z)
    return M


def _apply(M, polys):
    out = []
    for p in polys:
        h = np.c_[p, np.ones(len(p))] @ M.T
        out.append(h[:, :3])
    return out


def _box(sx, sy, sz, off=(0, 0, 0)):
    return [q + np.asarray(off) for q in T3.box_mesh(sx, sy, sz)]


def _cyl(r, h, axis="z", off=(0, 0, 0), n=20):
    return [p + np.asarray(off) for p in T3.cyl_mesh(r, h, n, axis)]


def robot_polys(q):
    """q: six joint angles (rad).  returns polys, colours, joint world positions"""
    polys, cols, joints = [], [], []

    def add(M, ps, col):
        ps = _apply(M, ps)
        polys.extend(ps)
        cols.extend([col] * len(ps))

    M = np.eye(4)
    add(M, _cyl(0.62, 0.16, off=(0, 0, 0.08), n=28), DARK)
    add(M, _cyl(0.50, 0.30, off=(0, 0, 0.31), n=28), BODY)
    # J1: base yaw
    M1 = M @ trans(0, 0, 0.46) @ rot("z", q[0])
    joints.append(M1[:3, 3].copy())
    add(M1, _cyl(0.44, 0.14, off=(0, 0, 0.07), n=28), ACC)
    add(M1, _box(0.62, 0.70, 0.62, off=(0.05, 0, 0.45)), BODY)
    # J2: shoulder pitch (axis y)
    M2 = M1 @ trans(0.12, 0, 0.78) @ rot("y", -q[1])
    joints.append(M2[:3, 3].copy())
    add(M2, _cyl(0.30, 0.86, axis="y", n=24), ACC)
    add(M2, _box(0.34, 0.40, 1.50, off=(0, 0, 0.72)), BODY)
    # J3: elbow pitch
    M3 = M2 @ trans(0, 0, 1.45) @ rot("y", -q[2])
    joints.append(M3[:3, 3].copy())
    add(M3, _cyl(0.24, 0.62, axis="y", n=24), ACC)
    add(M3, _box(0.40, 0.36, 0.36, off=(0.12, 0, 0)), BODY)
    # J4: forearm roll (axis x)
    M4 = M3 @ trans(0.32, 0, 0) @ rot("x", q[3])
    joints.append(M4[:3, 3].copy())
    add(M4, _cyl(0.17, 0.10, axis="x", off=(0.02, 0, 0), n=20), ACC)
    add(M4, _cyl(0.15, 0.95, axis="x", off=(0.55, 0, 0), n=20), BODY)
    # J5: wrist pitch
    M5 = M4 @ trans(1.08, 0, 0) @ rot("y", -q[4])
    joints.append(M5[:3, 3].copy())
    add(M5, _cyl(0.13, 0.34, axis="y", n=20), ACC)
    add(M5, _box(0.26, 0.22, 0.22, off=(0.12, 0, 0)), BODY)
    # J6: flange roll
    M6 = M5 @ trans(0.28, 0, 0) @ rot("x", q[5])
    joints.append(M6[:3, 3].copy())
    add(M6, _cyl(0.10, 0.08, axis="x", off=(0.02, 0, 0), n=18), ACC)
    add(M6, _box(0.10, 0.30, 0.08, off=(0.09, 0, 0)), TOOL)
    add(M6, _box(0.20, 0.04, 0.06, off=(0.22, 0.12, 0)), TOOL)
    add(M6, _box(0.20, 0.04, 0.06, off=(0.22, -0.12, 0)), TOOL)
    tip = (M6 @ np.array([0.34, 0, 0, 1]))[:3]
    return polys, cols, joints, tip


def pose_at(t):
    """a smooth, busy-looking motion for the six joints"""
    return [
        0.55 * math.sin(0.42 * t) - 0.2,
        0.30 + 0.18 * math.sin(0.55 * t + 0.7),
        0.10 + 0.28 * math.sin(0.61 * t + 1.9),
        0.9 * math.sin(0.83 * t + 0.4),
        -0.55 + 0.40 * math.sin(0.77 * t + 2.5),
        1.4 * math.sin(0.5 * t + 1.1),
    ]


def floor_polys(size=2.6, n=8, z=0.0):
    """grid of floor tiles (checker) -> polys, colours"""
    polys, cols = [], []
    step = 2 * size / n
    for i in range(n):
        for j in range(n):
            x0, y0 = -size + i * step, -size + j * step
            polys.append(np.array([[x0, y0, z], [x0 + step, y0, z], [x0 + step, y0 + step, z],
                                   [x0, y0 + step, z]]))
            cols.append(hexc("#2A3A57") if (i + j) % 2 else hexc("#1E2A40"))
    return polys, cols
