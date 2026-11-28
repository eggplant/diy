"""
Mandarin text-to-speech, written from scratch around two pretrained networks.

Pipeline
    text --jieba--> words --pypinyin(tone sandhi)--> pinyin
         --> Baker phoneme sequence with prosody marks (#0 #1 #3)
         --> FastSpeech2 (LiteRT) --> mel spectrogram + per-phoneme durations
         --> Multi-band MelGAN (LiteRT) --> 24 kHz waveform

Only the network weights and the phoneme table are taken from the `zhtts`
wheel on PyPI (they are data files); every line of front-end code here is
our own.  Because FastSpeech2 predicts a duration for every phoneme, we get
exact timestamps for every Chinese character for free -- the video uses them
to time subtitles and animation cues.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SR = 24000          # sample rate of the vocoder
HOP = 300           # samples per mel frame (Baker recipe: 12.5 ms)

_ZH = re.compile(r"[一-鿿]")
# punctuation that ends a sentence -> separate synthesis call
_SENT_END = "。！？；"
# punctuation that creates an intonation-phrase break (#3) inside a sentence
_PHRASE = "，、：—…"


@dataclass
class CharTiming:
    char: str
    t0: float
    t1: float


@dataclass
class Utterance:
    text: str
    audio: np.ndarray
    chars: list = field(default_factory=list)   # CharTiming, times relative to utterance start

    @property
    def duration(self):
        return len(self.audio) / SR


class MandarinTTS:
    def __init__(self, asset_dir, speed=1.0, pitch=1.0, energy=1.0):
        # fastspeech2_det.tflite = original weights with training-mode dropout
        # removed (see prepare_assets.py), so it runs on plain LiteRT
        from ai_edge_litert.interpreter import Interpreter
        import jieba
        jieba.setLogLevel(60)
        self._jieba = jieba
        asset_dir = Path(asset_dir)
        mapper = json.loads((asset_dir / "baker_mapper.json").read_text(encoding="utf-8"))
        self.sym2id = mapper["symbol_to_id"]
        self.pinyin_dict = mapper["pinyin_dict"]
        self.eos = self.sym2id["eos"]
        self.acoustic = Interpreter(model_path=str(asset_dir / "fastspeech2_det.tflite"))
        self.vocoder = Interpreter(model_path=str(asset_dir / "mb_melgan.tflite"))
        self.speed, self.pitch, self.energy = speed, pitch, energy
        self.overrides = {}   # phrase -> list of tone3 syllables

    # ------------------------------------------------------------------ front end
    def add_phrases(self, d):
        """Force the reading of specific phrases, e.g. {'胳膊': ['ge1','bo5']}.
        Matched anywhere in a sentence, independent of word segmentation."""
        self.overrides.update(d)

    @staticmethod
    def _citation(word):
        from pypinyin import lazy_pinyin, Style
        return lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True,
                           errors="ignore")

    def syllables(self, sentence):
        """[(char_index, char, base, tone, word_id)] with our own tone sandhi."""
        syl = []
        pos = 0
        for wi, w in enumerate(self._jieba.cut(sentence)):
            start = sentence.index(w, pos)
            pos = start + len(w)
            zh = [(start + k, c) for k, c in enumerate(w) if _ZH.match(c)]
            if not zh:
                continue
            py = self._citation("".join(c for _, c in zh))
            assert len(py) == len(zh), (w, py)
            for (ci, c), p in zip(zh, py):
                tone, base = (p[-1], p[:-1]) if p[-1].isdigit() else ("5", p)
                syl.append([ci, c, base, int(tone), wi])
        # 1) explicit overrides
        by_index = {s[0]: s for s in syl}
        for phrase, pys in self.overrides.items():
            k = sentence.find(phrase)
            while k >= 0:
                for j, p in enumerate(pys):
                    if k + j in by_index:
                        by_index[k + j][2], by_index[k + j][3] = p[:-1], int(p[-1])
                        by_index[k + j].append("fixed")
                k = sentence.find(phrase, k + 1)
        orig = [s[3] for s in syl]
        nums = set("零一二三四五六七八九十百千万亿两")
        for i, s in enumerate(syl):
            if "fixed" in s:
                continue
            nxt = syl[i + 1] if i + 1 < len(syl) and syl[i + 1][0] == s[0] + 1 else None
            prv = sentence[s[0] - 1] if s[0] > 0 else ""
            if s[1] == "一":
                if nxt is None or prv == "第" or (prv in nums and prv != "一" and nxt[1] not in "百千万亿"):
                    s[3] = 1
                elif nxt[1] == prv:                     # 想一想
                    s[3] = 5
                elif orig[i + 1] == 4 or nxt[1] == "个":
                    s[3] = 2
                else:
                    s[3] = 4
            elif s[1] == "不":
                s[3] = 2 if (nxt is not None and orig[i + 1] == 4) else 4
            elif s[3] == 3 and nxt is not None and orig[i + 1] == 3 and nxt[4] == s[4]:
                s[3] = 2                                # 3-3 sandhi inside a word
        return syl

    def phonemes(self, sentence):
        """Baker phoneme symbols + owner[i] = index of the char a symbol belongs
        to (-1 for prosody marks).  #0 inside words, #1 between words, #3 at
        commas (that is how the Baker corpus was labelled)."""
        syms, owner = ["sil"], [-1]
        syl = self.syllables(sentence)
        for i, (ci, c, base, tone, wi, *_) in enumerate(syl):
            if base == "n":
                base = "en"
            if base not in self.pinyin_dict:
                raise ValueError(f"unknown pinyin {base}{tone} for {c!r} in {sentence!r}")
            ini, fin = self.pinyin_dict[base]
            syms += [ini, f"{fin}{tone}"]
            owner += [ci, ci]
            if i + 1 < len(syl):
                between = sentence[ci + 1: syl[i + 1][0]]
                if any(ch in _PHRASE for ch in between):
                    mark = "#3"
                elif syl[i + 1][4] != wi:
                    mark = "#1"
                else:
                    mark = "#0"
                syms.append(mark)
                owner.append(-1)
        syms.append("sil"); owner.append(-1)
        return syms, owner

    def pinyin_report(self, text):
        out = []
        for s in self.split_sentences(text):
            syms, _ = self.phonemes(s)
            out.append(" ".join(syms))
        return "\n".join(out)

    @staticmethod
    def split_sentences(text):
        parts, cur = [], ""
        for c in text.strip():
            cur += c
            if c in _SENT_END:
                parts.append(cur.strip()); cur = ""
        if cur.strip():
            parts.append(cur.strip())
        return [p for p in parts if _ZH.search(p)]

    # ------------------------------------------------------------------ networks
    def _run_acoustic(self, ids):
        it = self.acoustic
        ind, outd = it.get_input_details(), it.get_output_details()
        it.resize_tensor_input(ind[0]["index"], [1, len(ids)])
        it.allocate_tensors()
        it.set_tensor(ind[0]["index"], np.array([ids], np.int32))
        it.set_tensor(ind[1]["index"], np.array([0], np.int32))
        it.set_tensor(ind[2]["index"], np.array([self.speed], np.float32))
        it.set_tensor(ind[3]["index"], np.array([self.pitch], np.float32))
        it.set_tensor(ind[4]["index"], np.array([self.energy], np.float32))
        it.invoke()
        mel = it.get_tensor(outd[1]["index"])
        dur = it.get_tensor(outd[2]["index"])[0]
        return mel, dur

    def _run_vocoder(self, mel):
        it = self.vocoder
        ind, outd = it.get_input_details(), it.get_output_details()
        it.resize_tensor_input(ind[0]["index"], mel.shape)
        it.allocate_tensors()
        it.set_tensor(ind[0]["index"], mel.astype(np.float32))
        it.invoke()
        return it.get_tensor(outd[0]["index"])[0, :, 0]

    def synth_sentence(self, sentence):
        syms, owner = self.phonemes(sentence)
        ids = [self.sym2id[s] for s in syms] + [self.eos]
        mel, dur = self._run_acoustic(ids)
        audio = self._run_vocoder(mel)
        # durations (mel frames) -> per-character time spans
        dur = np.maximum(np.asarray(dur[: len(syms)], dtype=np.int64), 0)
        frames_total = mel.shape[1]
        edges = np.concatenate([[0], np.cumsum(dur)])
        scale = frames_total / max(edges[-1], 1)
        spans = {}
        for i, ci in enumerate(owner):
            if ci < 0:
                continue
            a, b = edges[i] * scale * HOP / SR, edges[i + 1] * scale * HOP / SR
            if ci in spans:
                spans[ci] = (min(spans[ci][0], a), max(spans[ci][1], b))
            else:
                spans[ci] = (a, b)
        chars = []
        for ci, c in enumerate(sentence):
            if ci in spans:
                chars.append(CharTiming(c, *spans[ci]))
            else:   # punctuation: glue to previous char end
                t = chars[-1].t1 if chars else 0.0
                chars.append(CharTiming(c, t, t))
        return audio.astype(np.float32), chars

    def synth(self, text, gap=0.32):
        """Synthesize a paragraph.  Sentences are rendered separately (FastSpeech2
        is trained on single sentences) and joined with short silences."""
        pieces, chars, t = [], [], 0.0
        for k, s in enumerate(self.split_sentences(text)):
            a, cs = self.synth_sentence(s)
            a = _trim(a)
            for c in cs:
                chars.append(CharTiming(c.char, c.t0 + t - a.offset, c.t1 + t - a.offset))
            pieces.append(a.audio)
            t += len(a.audio) / SR
            pieces.append(np.zeros(int(gap * SR), np.float32))
            t += gap
        audio = np.concatenate(pieces[:-1]) if pieces else np.zeros(1, np.float32)
        for c in chars:
            c.t0 = float(np.clip(c.t0, 0, len(audio) / SR))
            c.t1 = float(np.clip(c.t1, 0, len(audio) / SR))
        return Utterance(text, audio, chars)


@dataclass
class _Trimmed:
    audio: np.ndarray
    offset: float


def _trim(a, thresh_db=-42, pad=0.04):
    """Cut leading/trailing silence, keep `pad` seconds of air."""
    win = int(0.01 * SR)
    n = len(a) // win
    if n == 0:
        return _Trimmed(a, 0.0)
    rms = np.sqrt(np.mean(a[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms / (np.max(rms) + 1e-12))
    on = np.where(db > thresh_db)[0]
    if len(on) == 0:
        return _Trimmed(a, 0.0)
    s = max(0, on[0] * win - int(pad * SR))
    e = min(len(a), (on[-1] + 1) * win + int(pad * SR))
    out = a[s:e].copy()
    f = int(0.008 * SR)
    out[:f] *= np.linspace(0, 1, f)
    out[-f:] *= np.linspace(1, 0, f)
    return _Trimmed(out, s / SR)
