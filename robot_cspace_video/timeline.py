"""
Cue lookup on the narration timeline (built by narrate.py from the real TTS
durations) + subtitle chunking.  Every animation in the video is keyed to
these cues, down to the moment a particular word is spoken.
"""
import json
import re
from pathlib import Path

BUILD = Path(__file__).parent / "build"
_CLAUSE_END = "，。！？；：、"
_ZH = re.compile(r"[一-鿿]")


class Timeline:
    def __init__(self, path=BUILD / "timeline.json"):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.duration = d["duration"]
        self.lines = {ln["id"]: ln for ln in d["lines"]}
        self.order = [ln["id"] for ln in d["lines"]]
        self.subs = self._build_subs()

    # -------------------------------------------------- cues
    def s(self, lid):
        return self.lines[lid]["start"]

    def e(self, lid):
        return self.lines[lid]["end"]

    def at(self, lid, phrase, end=False, nth=0):
        """time at which `phrase` (in the spoken text) starts (or ends)"""
        ln = self.lines[lid]
        say = ln["say"]
        k = -1
        for _ in range(nth + 1):
            k = say.find(phrase, k + 1)
            if k < 0:
                raise KeyError(f"{phrase!r} not in {lid}")
        chars = ln["chars"]
        if end:
            j = k + len(phrase) - 1
            return chars[j][2]
        return chars[k][1]

    # -------------------------------------------------- subtitles
    def _clauses(self, s):
        out, cur = [], ""
        for ch in s:
            cur += ch
            if ch in _CLAUSE_END:
                out.append(cur)
                cur = ""
        if cur:
            out.append(cur)
        return out

    def _build_subs(self, max_len=23):
        subs = []
        for lid in self.order:
            ln = self.lines[lid]
            say_cl = self._clauses(ln["say"])
            show_cl = self._clauses(ln["show"])
            if len(say_cl) != len(show_cl):
                show_cl = say_cl
            # time span of each spoken clause
            pos, spans = 0, []
            for c in say_cl:
                idx = [pos + i for i, ch in enumerate(c) if _ZH.match(ch)]
                pos += len(c)
                t0 = ln["chars"][idx[0]][1] if idx else None
                t1 = ln["chars"][idx[-1]][2] if idx else None
                spans.append((t0, t1))
            # greedy grouping into display segments
            group, gt0, gt1 = "", None, None
            for c, (t0, t1) in zip(show_cl, spans):
                if group and len(_vis(group + c)) > max_len:
                    subs.append([_clean(group), gt0, gt1])
                    group, gt0 = "", None
                group += c
                gt0 = gt0 if gt0 is not None else t0
                gt1 = t1 if t1 is not None else gt1
            if group:
                subs.append([_clean(group), gt0, gt1])
        # extend each subtitle until shortly before the next one
        for i, sb in enumerate(subs):
            nxt = subs[i + 1][1] if i + 1 < len(subs) else sb[2] + 1.0
            sb[1] = sb[1] - 0.12
            sb[2] = min(sb[2] + 0.45, nxt - 0.06)
        return subs

    def subtitle(self, t, fade=0.12):
        for text, t0, t1 in self.subs:
            if t0 - fade <= t <= t1 + fade:
                a = min(1.0, (t - (t0 - fade)) / fade, ((t1 + fade) - t) / fade)
                return text, max(0.0, a)
        return "", 0.0


def _vis(s):
    return re.sub(r"（[^）]*）", "", s)


def _clean(s):
    s = s.strip()
    while s and s[-1] in "，、：；。":
        s = s[:-1]
    return s
