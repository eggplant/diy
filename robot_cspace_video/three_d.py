"""
A small software 3D renderer for cairo (painter's algorithm, per-face
Lambert + Blinn-Phong + rim lighting) used for
  * the square -> cylinder -> torus morph of the configuration space
  * a six-axis industrial robot
"""
import math

import cairo
import numpy as np

from engine import C, mix, set_color, hexc

TAU = 2 * math.pi


# ----------------------------------------------------------------- camera
class Cam:
    def __init__(self, yaw=0.0, pitch=math.pi / 2 - 1e-3, dist=12.0, target=(0, 0, 0),
                 focal=1400.0, cx=960, cy=540, roll=0.0):
        self.cx, self.cy, self.focal = cx, cy, focal
        t = np.asarray(target, float)
        cp, sp = math.cos(pitch), math.sin(pitch)
        pos = t + dist * np.array([cp * math.cos(yaw), cp * math.sin(yaw), sp])
        f = t - pos
        f /= np.linalg.norm(f)
        up = np.array([0, 0, 1.0])
        if abs(f @ up) > 0.999:          # looking straight down: use +y as up
            up = np.array([-math.cos(yaw), -math.sin(yaw), 0.0])
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        if roll:
            cr, sr = math.cos(roll), math.sin(roll)
            r, u = r * cr + u * sr, -r * sr + u * cr
        self.pos, self.R = pos, np.stack([r, u, f])     # rows: right, up, forward

    def to_cam(self, P):
        return (np.asarray(P) - self.pos) @ self.R.T

    def project(self, Pc):
        z = np.maximum(Pc[..., 2], 1e-3)
        sx = self.cx + self.focal * Pc[..., 0] / z
        sy = self.cy - self.focal * Pc[..., 1] / z
        return sx, sy, z


LIGHT = np.array([-0.45, 0.65, -0.62])
LIGHT /= np.linalg.norm(LIGHT)
HALF = LIGHT + np.array([0, 0, -1.0])
HALF /= np.linalg.norm(HALF)


def shade(base, n_cam, ambient=0.36, diffuse=0.70, spec=0.45, shin=36, rim=0.28,
          rim_col=(0.45, 0.75, 1.0)):
    """base [...,3], n_cam unit normals [...,3] pointing towards the viewer"""
    ndl = np.clip(n_cam @ LIGHT, 0, 1)[..., None]
    ndh = np.clip(n_cam @ HALF, 0, 1)[..., None]
    facing = np.clip(-n_cam[..., 2], 0, 1)[..., None]
    col = base * (ambient + diffuse * ndl) + spec * ndh ** shin
    col = col + rim * (1 - facing) ** 2.5 * np.asarray(rim_col)
    return np.clip(col, 0, 1)


# ----------------------------------------------------------------- the C-space surface
def morph(u, v, roll, bend, R=2.0, r=0.9, flat_side=None):
    """u (theta1), v (theta2) in [-pi, pi].
    roll: 0 = flat sheet, 1 = closed tube along x (theta2 glued)
    bend: 0 = straight tube, 1 = torus (theta1 glued)
    The flat sheet is `flat_side` wide/high at roll=bend=0 (square), and is
    stretched to 2piR x 2pir as the morph proceeds."""
    s = flat_side or TAU * 1.45
    stretch = min(1.0, roll * 1.6 + bend)
    Lx = s + (TAU * R - s) * stretch
    Ly = s + (TAU * r - s) * stretch
    X = Lx * u / TAU
    Y = Ly * v / TAU
    rr = Ly / TAU
    if roll < 1e-4:
        y1, z1 = Y, np.zeros_like(Y)
    else:
        k = roll / rr
        phi = Y * k
        y1 = np.sin(phi) / k
        z1 = -(1 - np.cos(phi)) / k
    RR = Lx / TAU
    if bend < 1e-4:
        P = np.stack([X, y1, z1], -1)
    else:
        Pc = RR / bend
        psi = X / Pc
        rad = Pc + y1
        P = np.stack([rad * np.sin(psi), -Pc + rad * np.cos(psi), z1], -1)
    return P


class Surface:
    """a (nv x nu) quad mesh over the (theta1, theta2) square"""

    def __init__(self, nu=144, nv=72):
        self.nu, self.nv = nu, nv
        self.u = np.linspace(-math.pi, math.pi, nu + 1)
        self.v = np.linspace(-math.pi, math.pi, nv + 1)
        self.U, self.V = np.meshgrid(self.u, self.v)        # [nv+1, nu+1]
        uc = (self.u[:-1] + self.u[1:]) / 2
        vc = (self.v[:-1] + self.v[1:]) / 2
        self.Uc, self.Vc = np.meshgrid(uc, vc)

    def texture_grid(self, base=hexc("#14223A"), line=hexc("#33507E"), every=30):
        """base colours [nv, nu, 3]: navy + lighter cells on a checker-ish grid"""
        col = np.empty((self.nv, self.nu, 3), np.float32)
        col[:] = base[:3]
        cu = ((np.degrees(self.Uc) + 180) // every).astype(int)
        cv = ((np.degrees(self.Vc) + 180) // every).astype(int)
        chk = ((cu + cv) % 2 == 0)
        col[chk] = mix(base, line, 0.22)[:3]
        return col

    def texture_cspace(self, cov, kinds_colors, base=hexc("#14223A")):
        col = self.texture_grid(base)
        n = cov[next(iter(cov))].shape[0]
        iu = ((self.Uc + math.pi) / TAU * n).astype(int).clip(0, n - 1)
        iv = ((self.Vc + math.pi) / TAU * n).astype(int).clip(0, n - 1)
        for k, c in kinds_colors.items():
            a = cov[k][iv, iu][..., None]
            col = col * (1 - a * 0.9) + np.array(c[:3]) * a * 0.9
        return col


def render_surface(ctx, cam, S, P, base, extra=(), backface=hexc("#0A1222"), alpha=1.0,
                   outline=0.0, cull_closed=False, center=None):
    """P: vertices [nv+1, nu+1, 3] (world).  base: face colours [nv, nu, 3].
    extra: list of (depth, draw_fn) primitives that are depth sorted with the
    faces (lines/dots on the surface).  returns projected vertex arrays."""
    Pc = cam.to_cam(P)
    sx, sy, z = cam.project(Pc)
    a = Pc[:-1, :-1]
    b = Pc[:-1, 1:]
    c = Pc[1:, 1:]
    d = Pc[1:, :-1]
    n = np.cross(c - a, b - d)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(nn, 1e-9)
    center_c = (a + b + c + d) / 4
    view = center_c / np.linalg.norm(center_c, axis=-1, keepdims=True)
    front = (n * view).sum(-1) < 0                 # normal points to the viewer
    n_view = np.where(front[..., None], n, -n)
    col = shade(base, n_view)
    back_col = shade(np.broadcast_to(np.asarray(backface[:3]), base.shape), n_view, 0.5, 0.4, 0.1)
    col = np.where(front[..., None], col, back_col)
    depth = center_c[..., 2]
    nv, nu = base.shape[:2]
    X = np.stack([sx[:-1, :-1], sx[:-1, 1:], sx[1:, 1:], sx[1:, :-1]], -1)
    Y = np.stack([sy[:-1, :-1], sy[:-1, 1:], sy[1:, 1:], sy[1:, :-1]], -1)
    # tiny expansion of each quad hides anti-aliasing seams
    mx, my = X.mean(-1, keepdims=True), Y.mean(-1, keepdims=True)
    ex = 0.6
    dx, dy = X - mx, Y - my
    dl = np.maximum(np.hypot(dx, dy), 1e-6)
    X = X + dx / dl * ex
    Y = Y + dy / dl * ex
    keep = np.ones((nv, nu), bool)
    if cull_closed:
        keep = front
    idx = np.flatnonzero(keep.ravel())
    dflat = depth.ravel()[idx]
    prims = [(float(dflat[k]), 0, int(idx[k])) for k in range(len(idx))]
    for e_depth, fn in extra:
        prims.append((float(e_depth), 1, fn))
    prims.sort(key=lambda p: -p[0])
    Xf, Yf, Cf = X.reshape(-1, 4), Y.reshape(-1, 4), col.reshape(-1, 3)
    for dpt, kind, item in prims:
        if kind == 0:
            k = item
            xs, ys = Xf[k], Yf[k]
            ctx.move_to(xs[0], ys[0])
            ctx.line_to(xs[1], ys[1])
            ctx.line_to(xs[2], ys[2])
            ctx.line_to(xs[3], ys[3])
            ctx.close_path()
            cc = Cf[k]
            ctx.set_source_rgba(cc[0], cc[1], cc[2], alpha)
            ctx.fill()
        else:
            item()
    return sx, sy, z, Pc, n


def surface_point(u, v, roll, bend, lift=0.03, **kw):
    """point on the morphing surface + its outward normal (finite differences)"""
    e = 1e-3
    p = morph(np.array(u), np.array(v), roll, bend, **kw)
    pu = morph(np.array(u) + e, np.array(v), roll, bend, **kw)
    pv = morph(np.array(u), np.array(v) + e, roll, bend, **kw)
    n = np.cross(pu - p, pv - p)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return p + n * lift, n


# ----------------------------------------------------------------- primitive meshes
def box_mesh(sx, sy, sz):
    """axis-aligned box centred at origin -> list of quads [6,4,3]"""
    x, y, z = sx / 2, sy / 2, sz / 2
    v = np.array([[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z],
                  [-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]])
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 4, 7, 3]]
    return v[np.array(faces)]


def cyl_mesh(r, h, n=24, axis="z"):
    """capped cylinder centred at origin along `axis` -> list of polygons"""
    a = np.linspace(0, TAU, n + 1)[:-1]
    ring0 = np.stack([r * np.cos(a), r * np.sin(a), np.full(n, -h / 2)], -1)
    ring1 = ring0.copy()
    ring1[:, 2] = h / 2
    polys = []
    for k in range(n):
        j = (k + 1) % n
        polys.append(np.array([ring0[k], ring0[j], ring1[j], ring1[k]]))
    polys.append(ring1[::1])
    polys.append(ring0[::-1])
    # even permutations only (a swap would mirror the mesh and flip normals)
    if axis == "x":
        polys = [p[:, [2, 0, 1]] for p in polys]
    elif axis == "y":
        polys = [p[:, [1, 2, 0]] for p in polys]
    return polys


def render_polys(ctx, cam, polys, colors, alpha=1.0, edge=None, extra=()):
    """generic painter's renderer for closed meshes made of convex polygons"""
    prims = []
    for k, (poly, col) in enumerate(zip(polys, colors)):
        Pc = cam.to_cam(poly)
        cen = Pc.mean(0)
        # outward normal from the world-space winding, then rotated into the
        # camera frame (the camera basis is a reflection, so a cross product
        # taken in camera space would point the wrong way)
        n = cam.R @ np.cross(poly[1] - poly[0], poly[2] - poly[0])
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n = n / ln
        if n @ cen >= 0:          # back face
            continue
        prims.append((float(cen[2]), 0, (Pc, n, col)))
    for d, fn in extra:
        prims.append((float(d), 1, fn))
    prims.sort(key=lambda p: -p[0])
    for d, kind, item in prims:
        if kind == 1:
            item()
            continue
        Pc, n, col = item
        sx, sy, _ = cam.project(Pc)
        c = shade(np.asarray(col[:3]), n, ambient=0.32, diffuse=0.72, spec=0.35, shin=28, rim=0.2)
        ctx.move_to(sx[0], sy[0])
        for x, y in zip(sx[1:], sy[1:]):
            ctx.line_to(x, y)
        ctx.close_path()
        ctx.set_source_rgba(c[0], c[1], c[2], alpha)
        ctx.fill_preserve()
        ctx.set_line_width(0.8)
        if edge is not None:
            set_color(ctx, edge, alpha * 0.5)
        else:
            ctx.set_source_rgba(c[0], c[1], c[2], alpha)
        ctx.stroke()
