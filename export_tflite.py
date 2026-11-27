"""Leva o modelo treinado pro celular (TFLite) e confere que ele dá a mesma nota do `openwakeword.Model`.

Uso:
    python export_tflite.py mel                 # models/melspectrogram_1760.tflite (entrada fixa)
    python export_tflite.py head                # out/<name>_head.tflite a partir de out/head.pt (precisa de tensorflow)
    python export_tflite.py check <audio.wav>   # tflite x ONNX, e o streaming em TFLite x openwakeword.Model
                     [--reference out/reference.json]  # janelas e notas de referência pra testar uma porta pro celular

Por que o `mel`: o melspectrogram do openWakeWord vem com entrada [1, 1] (dinâmica). Runtimes de
celular sem "resize" de tensor rodam calados com o tamanho errado.

Dependências além das do treino: `pip install tflite ai-edge-litert` (e `tensorflow` pro `head`). O
`check` precisa de CPU com AVX (o LiteRT não roda sem).
Aqui a forma do tensor de entrada vira [1, 1760] (80 ms novos + 480 amostras do bloco anterior).
"""
import argparse
import base64
import json
import os
import struct

import numpy as np

import ww

FRAME, EXTRA = ww.FRAME, 480  # o melspectrogram de 1 bloco precisa de 480 amostras do bloco anterior
MEL_IN = FRAME + EXTRA
WARM = 26  # blocos até as janelas (76 quadros mel + 16 embeddings) terem só áudio de verdade


def patch_mel(src, dst, n=MEL_IN):
    """Troca a forma do tensor de entrada no flatbuffer ([1, 1] → [1, n]); o resto do arquivo fica igual."""
    import tflite
    buf = bytearray(open(src, "rb").read())
    sg = tflite.Model.GetRootAsModel(buf, 0).Subgraphs(0)
    t = sg.Tensors(sg.Inputs(0))
    o = t._tab.Offset(4)  # campo `shape` da tabela Tensor
    assert o and t._tab.VectorLen(o) == 2, "esperava entrada [1, x]"
    struct.pack_into("<i", buf, t._tab.Vector(o) + 4, n)
    open(dst, "wb").write(buf)
    print("salvo", dst, "entrada", tflite.Model.GetRootAsModel(buf, 0).Subgraphs(0).Tensors(sg.Inputs(0)).ShapeAsNumpy())


def head_tflite(pt, dst):
    """A cabeça (Linear/LayerNorm/ReLU do `ww.build_head`) refeita em Keras com os mesmos pesos."""
    import tensorflow as tf
    import torch
    sd = {k: v.numpy() for k, v in torch.load(pt).items()}
    L = tf.keras.layers
    inp = tf.keras.Input((16, 96), batch_size=1)
    h = L.Flatten()(inp)
    for lin, ln in (("1", "2"), ("5", "6")):
        d = L.Dense(128)
        h = d(h)
        d.set_weights([sd[f"{lin}.weight"].T, sd[f"{lin}.bias"]])
        n = L.LayerNormalization(epsilon=1e-5)
        h = n(h)
        n.set_weights([sd[f"{ln}.weight"], sd[f"{ln}.bias"]])
        h = L.ReLU()(h)
    d = L.Dense(1, activation="sigmoid")
    out = d(h)
    d.set_weights([sd["9.weight"].T, sd["9.bias"]])
    open(dst, "wb").write(tf.lite.TFLiteConverter.from_keras_model(tf.keras.Model(inp, out)).convert())
    print("salvo", dst)


def tfl(fn):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=fn)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]

    def run(x):
        it.set_tensor(i["index"], x.astype(np.float32).reshape(i["shape"]))
        it.invoke()
        return it.get_tensor(o["index"]).copy()
    return run


def stream_tflite(x, mel, emb, head):
    """O streaming do openWakeWord com os 3 TFLite: o que uma porta pro celular tem que fazer, bloco a bloco."""
    raw = np.zeros(EXTRA, np.float32)
    mels = np.ones((76, 32), np.float32)  # o openWakeWord começa a janela mel com 1
    embs = np.zeros((16, 96), np.float32)
    ref = {"mel": [], "emb": [], "score": []}
    for k in range(len(x) // FRAME):
        raw = np.concatenate([raw, x[k * FRAME:(k + 1) * FRAME].astype(np.float32)])[-MEL_IN:]
        m = mel(raw[None]).reshape(-1, 32)  # 8 quadros novos
        mels = np.concatenate([mels, m / 10 + 2])[-76:]
        e = emb(mels[None, :, :, None]).reshape(96)
        embs = np.concatenate([embs, e[None]])[-16:]
        ref["mel"].append(m)
        ref["emb"].append(e)
        ref["score"].append(float(head(embs[None]).ravel()[0]))
    return ref


def check(audio, reference=None):
    import onnxruntime as ort
    from openwakeword.model import Model
    x = ww.to_int16(ww.read(audio))
    assert len(x) >= (WARM + 10) * FRAME, "áudio curto demais: precisa de alguns segundos"
    mel = tfl(ww.path("models", "melspectrogram_1760.tflite"))
    emb = tfl(ww.path("models", "embedding_model.tflite"))
    head = tfl(ww.path("out", f"{ww.NAME}_head.tflite"))
    # 1) cada modelo: TFLite x ONNX na mesma entrada
    mel_o = ort.InferenceSession(ww.path("models", "melspectrogram.onnx"))
    emb_o = ort.InferenceSession(ww.path("models", "embedding_model.onnx"))
    head_o = ort.InferenceSession(ww.path("out", f"{ww.NAME}.onnx"))
    mid = (len(x) // 2 // FRAME) * FRAME  # um bloco do meio (o começo costuma ser silêncio)
    seg = x[mid:mid + MEL_IN].astype(np.float32)[None]
    print("mel: dif máx", np.abs(mel(seg).squeeze() - mel_o.run(None, {mel_o.get_inputs()[0].name: seg})[0].squeeze()).max())
    w = (np.random.default_rng(0).standard_normal((1, 76, 32, 1)) + 1).astype(np.float32)
    print("embedding: dif máx", np.abs(emb(w).squeeze() - emb_o.run(None, {emb_o.get_inputs()[0].name: w})[0].squeeze()).max())
    hw = np.random.default_rng(1).standard_normal((1, 16, 96)).astype(np.float32)
    print("cabeça: tflite", head(hw).ravel(), "onnx", head_o.run(None, {"input": hw})[0].ravel())
    # 2) o streaming inteiro: TFLite bloco a bloco x o caminho oficial (ONNX)
    ref = stream_tflite(x, mel, emb, head)
    m = Model(wakeword_models=[ww.path("out", f"{ww.NAME}.onnx")], inference_framework="onnx",
              melspec_model_path=ww.path("models", "melspectrogram.onnx"),
              embedding_model_path=ww.path("models", "embedding_model.onnx"))
    key = list(m.models)[0]
    off = np.array([m.predict(x[k * FRAME:(k + 1) * FRAME])[key] for k in range(len(x) // FRAME)])
    port = np.array(ref["score"])
    print("streaming TFLite x openwakeword.Model, depois do aquecimento: dif máx", np.abs(port[WARM:] - off[WARM:]).max())
    print("blocos com nota >= 0,95: tflite", np.where(port >= 0.95)[0].tolist(), "oficial", np.where(off >= 0.95)[0].tolist())
    if reference:
        b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
        json.dump({"frame": FRAME, "extra": EXTRA, "melFrames": 8, "embDim": 96, "warmup": WARM, "audioInt16": b64(x.astype("<i2")),
                   "melFloat32": b64(np.stack(ref["mel"]).astype("<f4")), "embFloat32": b64(np.stack(ref["emb"]).astype("<f4")),
                   "score": [round(v, 6) for v in ref["score"]]}, open(reference, "w"))
        print("referência salva em", reference)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["mel", "head", "check"])
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--reference")
    a = ap.parse_args()
    if a.cmd == "mel":
        for f in ("melspectrogram.tflite", "embedding_model.tflite"):
            ww.fetch(ww.URLS["base"].format(f=f), ww.path("models", f))
        patch_mel(ww.path("models", "melspectrogram.tflite"), ww.path("models", "melspectrogram_1760.tflite"))
    elif a.cmd == "head":
        head_tflite(ww.path("out", "head.pt"), ww.path("out", f"{ww.NAME}_head.tflite"))
    else:
        check(a.audio, a.reference)
