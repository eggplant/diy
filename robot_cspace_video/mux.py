"""
Mux the silent video with the soundtrack.  Two-pass EBU R128 loudness
normalisation (-16 LUFS integrated, -1.5 dBTP) then AAC.

usage: python mux.py build/video_silent.mp4 build/mix.wav out.mp4
"""
import json
import re
import subprocess
import sys


CHAPTERS = [("开场", "s:intro1"), ("片名", "title0"), ("问题：整条手臂都会撞", "s:prob1"),
            ("关节角与正运动学", "s:ang1"), ("构型空间", "s:cs1"), ("环面", "s:tor1"),
            ("构型空间障碍物", "s:obs1"), ("路径规划：波前扩散", "s:plan1"), ("高维与 RRT", "dim0"),
            ("结尾", "end0")]


def write_chapters(path="build/chapters.txt"):
    """FFMETADATA chapter list from the same cue times the scenes use"""
    cues = json.loads(open("build/cues.json", encoding="utf-8").read())
    starts = [0.0] + [cues[k] for _, k in CHAPTERS[1:]]
    ends = starts[1:] + [cues["duration"]]
    lines = [";FFMETADATA1", "title=构型空间：机械臂如何找到一条不碰撞的路"]
    for (title, _), a, b in zip(CHAPTERS, starts, ends):
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(a * 1000)}", f"END={int(b * 1000)}",
                  f"title={title}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def main(video, audio, out):
    target = "I=-16:TP=-1.5:LRA=11"
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", audio, "-af",
                        f"loudnorm={target}:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = json.loads(re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p.stderr, re.S).group(0))
    af = (f"loudnorm={target}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
          f"offset={m['target_offset']}:linear=true,aresample=48000")
    meta = write_chapters()
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", audio,
                           "-i", meta, "-map_metadata", "2", "-map_chapters", "2",
                           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", af,
                           "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart",
                           "-shortest", out])
    print("wrote", out, "| input loudness", m["input_i"], "LUFS")


if __name__ == "__main__":
    main(*sys.argv[1:4])
