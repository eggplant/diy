"""
Precompute (and cache) every piece of robotics data the video shows.
All of it is computed for real by robot.py; nothing is hand-drawn.
"""
import math
import pickle
import time
from pathlib import Path

import numpy as np

import robot as R

BUILD = Path(__file__).parent / "build"
CACHE = BUILD / "data.pkl"
KINDS = ["floor", "pedestal", "box", "shelf", "lamp"]
N_PLAN = 360          # 1 degree per cell: 129,600 configurations
N_IMG = 720           # display resolution of the C-space maps
RRT_SEED = 21


def _coverage(arm, kind, n=N_IMG, ss=2):
    """anti-aliased coverage map [n, n] (rows = theta2, cols = theta1)"""
    keep = arm.obstacles
    arm.obstacles = [o for o in keep if o.kind == kind]
    m = n * ss
    a = R.angles(m)
    out = np.zeros((m, m), bool)
    T1 = np.broadcast_to(a[None, :], (60, m))
    for r in range(0, m, 60):
        T2 = np.broadcast_to(a[r:r + 60, None], (min(60, m - r), m))
        out[r:r + 60] = arm.collides(T1[: T2.shape[0]], T2)
    arm.obstacles = keep
    return out.reshape(n, ss, n, ss).mean(axis=(1, 3)).astype(np.float32)


def compute():
    arm = R.make_scene()
    q_start, q_goal = R.start_goal(arm)
    d = dict(q_start=q_start, q_goal=q_goal)

    # --- the "real-time" C-space computation that the video quotes
    times = []
    for _ in range(3):                     # best of 3, like any benchmark
        t0 = time.perf_counter()
        occ = R.cspace_map(arm, N_PLAN)
        times.append(time.perf_counter() - t0)
    d["cspace_seconds"] = min(times)
    d["occ"] = occ
    d["n_configs"] = N_PLAN * N_PLAN
    d["free_fraction"] = float(1 - occ.mean())

    # --- per obstacle coverage maps for display
    d["cov"] = {k: _coverage(arm, k) for k in KINDS}
    # per-column (theta1) / per-row collision label at plan resolution (for the scan fan)
    d["lab"] = R.cspace_map(arm, N_PLAN, per_obstacle=True)

    # --- straight-line hand motion that fails (scene 1)
    P0, P1 = np.array(R.START_TIP), np.array(R.GOAL_TIP)
    s = np.linspace(0, 1, 400)
    P = P0 + s[:, None] * (P1 - P0)
    t1, t2 = arm.ik(P[:, 0], P[:, 1], elbow=R.START_ELBOW)
    qline = np.unwrap(np.stack([t1, t2], -1), axis=0)
    col = arm.collides(qline[:, 0], qline[:, 1])
    first = int(np.argmax(col))
    # back off a little so the drawn pose is "just touching"
    d["cart_q"] = qline
    d["cart_hit"] = first

    # --- straight line in joint space (scene 6)
    dq = R.torus_delta(q_start, q_goal)
    dq = q_goal - q_start          # the naive interpolation does NOT wrap
    s = np.linspace(0, 1, 600)
    qj = q_start + s[:, None] * dq
    colj = arm.collides(qj[:, 0], qj[:, 1])
    d["joint_q"] = qj
    d["joint_hit"] = int(np.argmax(colj))

    # --- Dijkstra wavefront on the torus
    sc = (R.to_cell(q_start[0], N_PLAN), R.to_cell(q_start[1], N_PLAN))
    gc = (R.to_cell(q_goal[0], N_PLAN), R.to_cell(q_goal[1], N_PLAN))
    dist, parent, order = R.dijkstra(occ, sc, gc)
    d["dist"] = dist.astype(np.float32)
    d["goal_dist"] = float(dist[gc[1], gc[0]])
    cells = R.backtrack(parent, gc)
    raw = R.unwrap_path(cells, N_PLAN)
    raw += (q_start - raw[0])                       # anchor exactly at start
    d["grid_path"] = raw
    # shortcut + collision-aware smoothing -> the motion the robot executes
    end = q_start + (raw[-1] - raw[0])
    end = end + R.torus_delta(end, q_goal)          # exact goal, unwrapped
    pts = np.vstack([q_start, raw[2:-2:2], end])
    sc_path = R.shortcut(arm, pts, iters=800, seed=5)
    dense = R.resample(sc_path, 900)
    smooth = R.relax_path(arm, dense, iters=500)
    clr = arm.clearance(smooth[:, 0], smooth[:, 1])
    d["path"] = smooth
    d["path_clearance"] = float(clr.min())

    # --- RRT
    rr = R.rrt(arm, q_start, q_goal, seed=RRT_SEED, step=math.radians(5), goal_bias=0.03,
               max_nodes=3000)
    d["rrt_nodes"], d["rrt_parent"], d["rrt_samples"] = rr.nodes, rr.parent, rr.samples
    d["rrt_path"] = rr.path
    rs = R.shortcut(arm, rr.path, iters=300, seed=2)
    d["rrt_smooth"] = R.relax_path(arm, R.resample(rs, 500), iters=300)
    return d


def load(force=False):
    if CACHE.exists() and not force:
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    BUILD.mkdir(exist_ok=True)
    d = compute()
    with open(CACHE, "wb") as f:
        pickle.dump(d, f)
    return d


if __name__ == "__main__":
    t = time.time()
    d = load(force=True)
    print(f"computed in {time.time() - t:.1f}s")
    print(f"C-space of {d['n_configs']} configs in {d['cspace_seconds']:.3f}s, "
          f"free {d['free_fraction']:.1%}")
    print("start", np.degrees(d["q_start"]).round(1), "goal", np.degrees(d["q_goal"]).round(1))
    print("cart hit at", d["cart_hit"], "joint hit at", d["joint_hit"])
    print("path clearance", d["path_clearance"], "len", len(d["path"]),
          "unwrapped end", np.degrees(d["path"][-1]).round(1))
    print("rrt nodes", len(d["rrt_nodes"]))
