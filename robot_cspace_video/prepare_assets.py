"""
Fetch the pretrained Mandarin TTS weights and make them runnable on LiteRT.

The weights come from the `zhtts==0.0.1` wheel on PyPI (TensorFlowTTS
FastSpeech2 + Multi-band MelGAN trained on the Baker corpus).  We only take
three *data* files out of the wheel; none of its Python code is used.

The FastSpeech2 graph contains two dropout layers that were exported in
training mode:   y = (x / (1-p)) * cast(random_uniform() >= p)
The RandomUniform op is a TensorFlow "Flex" op that LiteRT cannot run, and it
also makes the voice non-deterministic.  We rewrite the graph so that the
random mask is replaced by its expectation (1-p), i.e. y = x -- exactly what
inference-mode dropout does -- and delete the now-dead ops.

usage: python prepare_assets.py <out_dir>
"""
import io
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

WHEEL = "zhtts==0.0.1"
FILES = ["fastspeech2_quan.tflite", "mb_melgan.tflite", "baker_mapper.json"]


def fetch(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    if all((out / f).exists() for f in FILES):
        return
    with tempfile.TemporaryDirectory() as td:
        subprocess.check_call([sys.executable, "-m", "pip", "download", "--no-deps",
                               "-q", WHEEL, "-d", td])
        whl = next(Path(td).glob("*.whl"))
        with zipfile.ZipFile(whl) as z:
            for f in FILES:
                (out / f).write_bytes(z.read(f"zhtts/asset/{f}"))


def make_deterministic(src: Path, dst: Path):
    from tensorflow.lite.tools import flatbuffer_utils as fu
    from tensorflow.lite.python import schema_py_generated as schema

    m = fu.read_model(str(src))
    sg = m.subgraphs[0]

    def opname(op):
        oc = m.operatorCodes[op.opcodeIndex]
        if oc.customCode:
            return oc.customCode.decode() if isinstance(oc.customCode, bytes) else oc.customCode
        return max(oc.builtinCode, oc.deprecatedBuiltinCode)

    producer = {o: k for k, op in enumerate(sg.operators) for o in op.outputs}
    consumers = {}
    for k, op in enumerate(sg.operators):
        for i in op.inputs:
            consumers.setdefault(i, []).append(k)

    def const_value(tidx):
        t = sg.tensors[tidx]
        return np.frombuffer(bytes(m.buffers[t.buffer].data), dtype=np.float32)

    dead = set()
    for k, op in enumerate(sg.operators):
        if opname(op) != "FlexRandomUniform":
            continue
        ge = consumers[op.outputs[0]][0]                     # GREATER_EQUAL(rand, p)
        p = float(const_value(sg.operators[ge].inputs[1])[0])
        cast = consumers[sg.operators[ge].outputs[0]][0]     # CAST(bool -> float)
        mul = consumers[sg.operators[cast].outputs[0]][0]    # MUL(x/(1-p), mask)
        # new scalar constant (1-p)
        buf = schema.BufferT()
        buf.data = np.array([1.0 - p], np.float32).tobytes()
        m.buffers.append(buf)
        t = schema.TensorT()
        t.shape = [1]
        t.type = schema.TensorType.FLOAT32
        t.buffer = len(m.buffers) - 1
        t.name = f"det_keep_prob_{k}".encode()
        sg.tensors.append(t)
        mul_op = sg.operators[mul]
        mul_op.inputs = [i if i != sg.operators[cast].outputs[0] else len(sg.tensors) - 1
                         for i in mul_op.inputs]
        # the Shape op feeding RandomUniform is dead too if nothing else uses it
        shape_t = op.inputs[0]
        dead |= {k, ge, cast}
        if shape_t in producer and len(consumers.get(shape_t, [])) == 1:
            dead.add(producer[shape_t])
        print(f"  dropout p={p:.2f} at node {k}: mask -> constant {1 - p:.2f}")
    sg.operators = [op for k, op in enumerate(sg.operators) if k not in dead]
    fu.write_model(m, str(dst))


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "assets")
    fetch(out)
    det = out / "fastspeech2_det.tflite"
    if not det.exists():
        make_deterministic(out / "fastspeech2_quan.tflite", det)
    print("assets ready in", out)
