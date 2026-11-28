"""
Render the video.

  python render.py preview t1 t2 ... -o sheet.png   contact sheet of frames
  python render.py frame t -o frame.png             one full-size frame
  python render.py video -o out.mp4 [--fps 60]      the whole film (silent)

Frames are rendered by a pool of worker processes; every worker pipes raw
BGRA frames into its own ffmpeg (x264) and the segments are concatenated
losslessly at the end.
"""
import argparse
import math
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cairo

from engine import W, H

BUILD = Path(__file__).parent / "build"


def draw(t):
    import scenes
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    scenes.render(ctx, t)
    surf.flush()
    return surf


def cmd_frame(t, out):
    draw(t).write_to_png(out)


def cmd_preview(times, out, cols=3, scale=1 / 3):
    w, h = int(W * scale), int(H * scale)
    rows = math.ceil(len(times) / cols)
    sheet = cairo.ImageSurface(cairo.FORMAT_ARGB32, w * cols, h * rows)
    c = cairo.Context(sheet)
    for i, t in enumerate(times):
        t0 = time.time()
        s = draw(t)
        dt = time.time() - t0
        c.save()
        c.translate((i % cols) * w, (i // cols) * h)
        c.scale(scale, scale)
        c.set_source_surface(s, 0, 0)
        c.get_source().set_filter(cairo.FILTER_GOOD)
        c.paint()
        c.restore()
        c.select_font_face("JetBrains Mono")
        c.set_font_size(16)
        c.set_source_rgba(1, 1, 0, 0.9)
        c.move_to((i % cols) * w + 8, (i // cols) * h + 20)
        c.show_text(f"t={t:.2f}  ({dt * 1000:.0f} ms)")
    sheet.write_to_png(out)


def _segment(args):
    k, f0, f1, fps, path, crf, preset = args
    import scenes  # noqa: F401  (import once per worker)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
         "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
         "-profile:v", "high", "-threads", "2", "-x264-params", "keyint=240:min-keyint=24",
         str(path)],
        stdin=subprocess.PIPE)
    t0 = time.time()
    for f in range(f0, f1):
        surf = draw(f / fps)
        ff.stdin.write(surf.get_data())
    ff.stdin.close()
    ff.wait()
    return k, f1 - f0, time.time() - t0


def cmd_video(out, fps, crf, preset, workers, t0=0.0, t1=None):
    import scenes
    dur = scenes.DUR if t1 is None else t1
    f_start, f_end = int(round(t0 * fps)), int(math.ceil(dur * fps))
    seg_dir = BUILD / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    for p in seg_dir.glob("*.mp4"):
        p.unlink()
    n_chunks = workers * 6
    edges = [f_start + (f_end - f_start) * i // n_chunks for i in range(n_chunks + 1)]
    jobs = [(i, edges[i], edges[i + 1], fps, seg_dir / f"seg_{i:03d}.mp4", crf, preset)
            for i in range(n_chunks) if edges[i + 1] > edges[i]]
    t_start = time.time()
    done = 0
    with Pool(workers) as pool:
        for k, n, dt in pool.imap_unordered(_segment, jobs):
            done += n
            el = time.time() - t_start
            print(f"  segment {k:3d}: {n} frames in {dt:.0f}s | {done}/{f_end - f_start} "
                  f"({done / el:.1f} fps overall)", flush=True)
    lst = seg_dir / "list.txt"
    lst.write_text("".join(f"file '{j[4].name}'\n" for j in jobs))
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                           "-i", str(lst), "-c", "copy", str(out)])
    print(f"video: {out}  ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preview", "frame", "video"])
    ap.add_argument("times", nargs="*", type=float)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="slow")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=None)
    a = ap.parse_args()
    if a.cmd == "frame":
        cmd_frame(a.times[0], a.out)
    elif a.cmd == "preview":
        cmd_preview(a.times, a.out)
    else:
        cmd_video(a.out, a.fps, a.crf, a.preset, a.workers, a.t0, a.t1)
