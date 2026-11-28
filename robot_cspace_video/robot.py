"""
The robotics core of the video: a planar two-link arm, its obstacles, the
configuration space (C-space), and two motion planners.

Everything the viewer sees in the C-space panels is computed here for real:
  * forward / inverse kinematics of the arm
  * collision checking of the two links (modelled as capsules) against the
    obstacles, vectorised with signed-distance functions
  * the 360 x 360 C-space obstacle map (one cell per degree, on a torus)
  * a Dijkstra "wavefront" planner on the torus grid (8-connected, wraps
    around at +-180 deg) + path smoothing
  * an RRT planner (Rapidly-exploring Random Tree) on the torus
"""
import heapq
import math
from dataclasses import dataclass, field

import numpy as np

TAU = 2 * math.pi


def wrap(a):
    """wrap angle(s) to [-pi, pi)"""
    return (np.asarray(a) + math.pi) % TAU - math.pi


# --------------------------------------------------------------------- obstacles
@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float
    kind: str = "box"          # drawing style
    links: tuple = (1, 2)      # which links collide with it

    def sdf(self, x, y):
        cx, cy = (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2
        hx, hy = (self.x1 - self.x0) / 2, (self.y1 - self.y0) / 2
        dx, dy = np.abs(x - cx) - hx, np.abs(y - cy) - hy
        out = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
        ins = np.minimum(np.maximum(dx, dy), 0)
        return out + ins


@dataclass
class Circle:
    cx: float
    cy: float
    r: float
    kind: str = "ball"
    links: tuple = (1, 2)

    def sdf(self, x, y):
        return np.hypot(x - self.cx, y - self.cy) - self.r


@dataclass
class Floor:
    y: float
    kind: str = "floor"
    links: tuple = (1, 2)

    def sdf(self, x, y):
        return y - self.y


# --------------------------------------------------------------------- the arm
@dataclass
class Arm:
    L1: float = 1.0
    L2: float = 0.82
    r1: float = 0.075        # capsule radius of link 1 (collision)
    r2: float = 0.06         # capsule radius of link 2 (incl. gripper)
    obstacles: list = field(default_factory=list)

    def fk(self, t1, t2):
        """returns (elbow, tip) arrays of shape (...,2)"""
        t1 = np.asarray(t1, float)
        t2 = np.asarray(t2, float)
        ex, ey = self.L1 * np.cos(t1), self.L1 * np.sin(t1)
        tx, ty = ex + self.L2 * np.cos(t1 + t2), ey + self.L2 * np.sin(t1 + t2)
        return np.stack([ex, ey], -1), np.stack([tx, ty], -1)

    def ik(self, x, y, elbow=+1):
        """analytic IK (law of cosines). elbow=+1 / -1 picks the branch."""
        d2 = x * x + y * y
        c2 = (d2 - self.L1 ** 2 - self.L2 ** 2) / (2 * self.L1 * self.L2)
        c2 = np.clip(c2, -1, 1)
        t2 = elbow * np.arccos(c2)
        t1 = np.arctan2(y, x) - np.arctan2(self.L2 * np.sin(t2), self.L1 + self.L2 * np.cos(t2))
        return wrap(t1), wrap(t2)

    def clearance(self, t1, t2, samples=28, start1=0.18):
        """signed clearance of the whole arm (min over obstacles and links of
        sdf - capsule radius).  Vectorised over any shape of t1/t2.
        `start1`: fraction of link 1 next to the shoulder that is ignored
        (it sits inside the base mount)."""
        t1 = np.asarray(t1, float)
        t2 = np.asarray(t2, float)
        (e, tip) = self.fk(t1, t2)
        s1 = np.linspace(start1, 1, samples)
        s2 = np.linspace(0, 1, samples)
        # points along the links  [..., samples]
        p1x = e[..., 0, None] * s1
        p1y = e[..., 1, None] * s1
        p2x = e[..., 0, None] + (tip[..., 0, None] - e[..., 0, None]) * s2
        p2y = e[..., 1, None] + (tip[..., 1, None] - e[..., 1, None]) * s2
        best = np.full(t1.shape, np.inf)
        for ob in self.obstacles:
            if 1 in ob.links:
                best = np.minimum(best, ob.sdf(p1x, p1y).min(-1) - self.r1)
            if 2 in ob.links:
                best = np.minimum(best, ob.sdf(p2x, p2y).min(-1) - self.r2)
        return best

    def collides(self, t1, t2):
        return self.clearance(t1, t2) < 0

    def link_contacts(self, t1, t2, samples=40):
        """for drawing: which link touches which obstacle (bools)"""
        (e, tip) = self.fk(t1, t2)
        s = np.linspace(0, 1, samples)
        p1 = np.outer(s[4:], e)
        p2 = e + np.outer(s, tip - e)
        hits = []
        for k, ob in enumerate(self.obstacles):
            h1 = 1 in ob.links and (ob.sdf(p1[:, 0], p1[:, 1]) - self.r1).min() < 0
            h2 = 2 in ob.links and (ob.sdf(p2[:, 0], p2[:, 1]) - self.r2).min() < 0
            hits.append((h1, h2))
        return hits


# --------------------------------------------------------------------- C-space
def angles(n):
    """cell-centre angles of an n-cell grid over [-pi, pi)"""
    return -math.pi + (np.arange(n) + 0.5) * TAU / n


def cspace_map(arm, n=360, per_obstacle=False):
    """boolean [n_t2, n_t1] obstacle map (row = theta2, col = theta1).
    with per_obstacle=True returns an int map: index of first colliding
    obstacle + 1 (0 = free)."""
    a = angles(n)
    T1, T2 = np.meshgrid(a, a)          # rows: t2, cols: t1
    if not per_obstacle:
        out = np.zeros((n, n), bool)
        for r in range(0, n, 60):        # chunk to keep memory small
            out[r:r + 60] = arm.collides(T1[r:r + 60], T2[r:r + 60])
        return out
    lab = np.zeros((n, n), np.int16)
    keep = arm.obstacles
    for k, ob in enumerate(keep):
        arm.obstacles = [ob]
        m = np.zeros((n, n), bool)
        for r in range(0, n, 60):
            m[r:r + 60] = arm.collides(T1[r:r + 60], T2[r:r + 60])
        lab[(lab == 0) & m] = k + 1
    arm.obstacles = keep
    return lab


def to_cell(t, n):
    return int(np.floor((wrap(t) + math.pi) / TAU * n)) % n


def cell_angle(i, n):
    return -math.pi + (i + 0.5) * TAU / n


# --------------------------------------------------------------------- wavefront / Dijkstra
# 16-connected neighbourhood (adds knight moves): distance contours become
# nearly round instead of octagonal, which also looks better as a "wave"
_NEI = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
        (1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
_COST = {d: math.hypot(*d) for d in _NEI}


def dijkstra(occ, start, goal=None):
    """Dijkstra on the torus grid.  occ: bool [n2, n1] (True = obstacle).
    start/goal: (i1, i2) cells.  Returns (dist, parent, order) where order is
    the expansion order of cells (for the animation)."""
    n2, n1 = occ.shape
    dist = np.full(occ.shape, np.inf)
    parent = -np.ones(occ.shape + (2,), np.int32)
    s1, s2 = start
    dist[s2, s1] = 0
    pq = [(0.0, s1, s2)]
    order = []
    done = np.zeros(occ.shape, bool)
    while pq:
        d, i1, i2 = heapq.heappop(pq)
        if done[i2, i1]:
            continue
        done[i2, i1] = True
        order.append((i1, i2, d))
        if goal is not None and (i1, i2) == tuple(goal):
            pass   # keep going: we want the full wave for the visuals
        for di1, di2 in _NEI:
            j1, j2 = (i1 + di1) % n1, (i2 + di2) % n2
            if occ[j2, j1] or done[j2, j1]:
                continue
            if abs(di1) + abs(di2) == 3 and (occ[(i2 + di2 // 2) % n2, (i1 + di1 // 2) % n1]
                                             or occ[(i2 + (di2 + (di2 > 0) - (di2 < 0)) // 2) % n2,
                                                    (i1 + (di1 + (di1 > 0) - (di1 < 0)) // 2) % n1]):
                continue          # knight move must not cut an obstacle corner
            nd = d + _COST[(di1, di2)]
            if nd < dist[j2, j1]:
                dist[j2, j1] = nd
                parent[j2, j1] = (i1, i2)
                heapq.heappush(pq, (nd, j1, j2))
    return dist, parent, order


def backtrack(parent, goal):
    path = [tuple(goal)]
    i1, i2 = goal
    while True:
        p = parent[i2, i1]
        if p[0] < 0:
            break
        i1, i2 = int(p[0]), int(p[1])
        path.append((i1, i2))
    return path[::-1]


def unwrap_path(cells, n):
    """cells -> continuous (unwrapped) angle arrays, radians"""
    a = np.array([[cell_angle(i1, n), cell_angle(i2, n)] for i1, i2 in cells])
    return np.unwrap(a, axis=0)


def segment_free(arm, q0, q1, step=math.radians(0.75)):
    d = np.asarray(q1) - np.asarray(q0)
    k = max(2, int(np.ceil(np.abs(d).max() / step)) + 1)
    s = np.linspace(0, 1, k)[:, None]
    q = np.asarray(q0) + s * d
    return not arm.collides(q[:, 0], q[:, 1]).any()


def shortcut(arm, q, iters=400, seed=3, margin=0.0):
    """random shortcutting on an unwrapped joint-space polyline"""
    rng = np.random.default_rng(seed)
    q = [np.asarray(p, float) for p in q]
    for _ in range(iters):
        if len(q) < 3:
            break
        i, j = sorted(rng.choice(len(q), 2, replace=False))
        if j - i < 2:
            continue
        if segment_free(arm, q[i], q[j]):
            q = q[: i + 1] + q[j:]
    return np.array(q)


def resample(q, n):
    """resample a polyline uniformly by arc length into n points"""
    q = np.asarray(q, float)
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, q[:, k]) for k in range(q.shape[1])], -1)


def smooth_path(q, n=600, passes=3):
    """Chaikin corner cutting + uniform resampling (keeps endpoints)."""
    q = np.asarray(q, float)
    for _ in range(passes):
        if len(q) < 3:
            break
        new = [q[0]]
        for a, b in zip(q[:-1], q[1:]):
            new += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        new.append(q[-1])
        q = np.array(new)
    return resample(q, n)


def relax_path(arm, q, iters=400, lam=0.5, min_clear=0.006):
    """collision-aware Laplacian smoothing: every interior point moves towards
    the midpoint of its neighbours, but only if the arm stays clear there.
    Endpoints are fixed.  Returns a path resampled uniformly by arc length."""
    q = np.array(q, float)
    for _ in range(iters):
        avg = 0.5 * (q[:-2] + q[2:])
        cand = q[1:-1] + lam * (avg - q[1:-1])
        ok = arm.clearance(cand[:, 0], cand[:, 1]) > min_clear
        q[1:-1][ok] = cand[ok]
    out = resample(q, len(q))
    bad = arm.collides(out[:, 0], out[:, 1])
    if bad.any():                      # extremely rare: keep the unresampled one
        out = q
    return out


# --------------------------------------------------------------------- RRT
@dataclass
class RRTResult:
    nodes: np.ndarray          # [k,2] unwrapped-in-[-pi,pi) node angles
    parent: np.ndarray         # [k]
    samples: np.ndarray        # [k,2] the random sample that produced node k
    goal_node: int
    path: np.ndarray           # [m,2] continuous angles start->goal


def torus_delta(a, b):
    """shortest signed difference b - a on the torus"""
    return wrap(np.asarray(b) - np.asarray(a))


def rrt(arm, q_start, q_goal, step=math.radians(6), goal_bias=0.06, max_nodes=4000,
        seed=7, goal_tol=math.radians(6)):
    rng = np.random.default_rng(seed)
    nodes = [np.array(q_start, float)]
    parent = [-1]
    samples = [np.array(q_start, float)]
    goal = np.array(q_goal, float)
    while len(nodes) < max_nodes:
        if rng.random() < goal_bias:
            s = goal.copy()
        else:
            s = rng.uniform(-math.pi, math.pi, 2)
        N = np.array(nodes)
        d = torus_delta(N, s)
        k = int(np.argmin(np.hypot(d[:, 0], d[:, 1])))
        dk = d[k]
        L = float(np.hypot(*dk))
        if L < 1e-9:
            continue
        q_new = nodes[k] + dk * min(1.0, step / L)
        if not segment_free(arm, nodes[k], q_new):
            continue
        q_new = wrap(q_new)
        nodes.append(q_new)
        parent.append(k)
        samples.append(s)
        dg = torus_delta(q_new, goal)
        if np.hypot(*dg) < goal_tol and segment_free(arm, q_new, q_new + dg):
            nodes.append(goal.copy())
            parent.append(len(nodes) - 2)
            samples.append(goal.copy())
            break
    nodes = np.array(nodes)
    parent = np.array(parent)
    gi = len(nodes) - 1
    chain = []
    k = gi
    while k >= 0:
        chain.append(nodes[k])
        k = parent[k]
    chain = np.array(chain[::-1])
    path = np.cumsum(np.vstack([chain[:1], torus_delta(chain[:-1], chain[1:])]), axis=0)
    return RRTResult(nodes, parent, np.array(samples), gi, path)


# --------------------------------------------------------------------- the scene
def make_scene():
    """The workshop used throughout the video (world units ~ metres).
    Shoulder joint at the origin on top of a pedestal."""
    floor_y = -0.92
    obstacles = [
        Floor(floor_y),
        Rect(-0.17, floor_y, 0.17, -0.10, kind="pedestal", links=(2,)),
        Rect(0.62, floor_y, 1.12, -0.30, kind="box"),
        Rect(-1.95, 0.60, -0.85, 0.72, kind="shelf"),
        Circle(0.42, 1.22, 0.16, kind="lamp"),
        Rect(0.405, 1.30, 0.435, 3.0, kind="lamp"),        # the lamp's cord
        Rect(-3.0, floor_y, -1.95, 3.0, kind="wall"),       # out of reach
    ]
    return Arm(obstacles=obstacles)


# pick the part up from the box, put it on the shelf
START_TIP = (0.87, -0.215)
START_ELBOW = -1
GOAL_TIP = (-1.20, 0.795)
GOAL_ELBOW = +1


def start_goal(arm):
    qs = np.array(arm.ik(*START_TIP, elbow=START_ELBOW))
    qg = np.array(arm.ik(*GOAL_TIP, elbow=GOAL_ELBOW))
    return qs, qg
