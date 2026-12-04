"""T29: cadeia limpa de features (mel + embedding) refeita só de fontes que permitem uso comercial.

  python clean_chain.py build <pasta> <arquivo.tar.gz | endereço>
  python clean_chain.py check <wav> <pasta> <cabeça.onnx> <report.json da execução>   # C1-C4
  python clean_chain.py devcheck <pasta> <head.pt> <saída.npy> [--upstream]            # C5
  python clean_chain.py devgate <head.pt> <limpo.npy>                                  # C5 sem recalcular

SEM EXECUÇÃO: nada que use torch, TensorFlow ou onnxruntime aqui (build, check, devcheck, devgate)
rodou ainda; a estreia é no Colab (T29, passo 2). O que decide, em numpy puro, tem teste
em `tests/test_clean_chain.py`.

Regra de sala limpa: os arquivos `melspectrogram` e `embedding_model` do upstream só rodam como caixa-preta
(`check` e `devcheck`: entra áudio, sai número; os nomes das entradas vêm da sessão). Peso, filtro,
janela e constante jamais são lidos deles; um teste procura esses acessos neste arquivo.
"""
import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.request

import numpy as np

# ---------------------------------------------------------------- origem dos pesos
ARCHIVE_BYTES = 1336273
ARCHIVE_SHA256 = "0f626c42009c1eb916401b7b2800229a211e43100115bc591b9afbf1b60da27f"
TOL = 1e-4
WARM = 26  # passos de 80 ms até as janelas terem só áudio de verdade (o mesmo de export_tflite.WARM)
FRAME, MEL_IN = 1280, 1760

# ---------------------------------------------------------------- mel (numpy, float64)
SR, N_FFT, HOP, WIN, N_MELS, FMIN, FMAX = 16000, 512, 160, 400, 32, 60.0, 3800.0
AMIN, TOP_DB = 1e-10, 80.0
_STEP = np.log(6.4) / 27.0  # escala mel: linear até 1 kHz, log acima


def _hz_to_mel(f):
    f = np.asarray(f, np.float64)
    return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / _STEP, f * 3 / 200.0)


def _mel_to_hz(m):
    m = np.asarray(m, np.float64)
    return np.where(m >= 15.0, 1000.0 * np.exp(_STEP * (m - 15.0)), m * 200.0 / 3)


def mel_edges_hz():
    return _mel_to_hz(np.linspace(_hz_to_mel(FMIN), _hz_to_mel(FMAX), N_MELS + 2))


def mel_matrix():
    f = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    e = mel_edges_hz()
    d = np.diff(e)
    r = e[:, None] - f[None, :]
    w = np.maximum(0, np.minimum(-r[:-2] / d[:-1, None], r[2:] / d[1:, None]))
    return w * (2.0 / (e[2:] - e[:-2]))[:, None]  # filtro × 2 ÷ largura em Hz


def window():
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)  # cosseno elevado, periódica
    pad = (N_FFT - WIN) // 2
    return np.pad(w, (pad, N_FFT - WIN - pad))


def mel_ref(x, top_db=TOP_DB):
    x = np.asarray(x, np.float64)
    n = 1 + (len(x) - N_FFT) // HOP
    fr = np.stack([x[i * HOP: i * HOP + N_FFT] for i in range(n)]) * window()
    db = 10 * np.log10(np.maximum((np.abs(np.fft.rfft(fr, axis=1)) ** 2) @ mel_matrix().T, AMIN))
    return np.maximum(db, db.max() - top_db) if top_db is not None else db


def _dft_kernel():
    """[2 × 257, 512]: janela × cosseno, depois janela × (−seno). Vira conv1d (torch) ou matmul (TF)."""
    ang = 2 * np.pi * np.arange(N_FFT // 2 + 1)[:, None] * np.arange(N_FFT)[None] / N_FFT
    return np.concatenate([np.cos(ang) * window(), -np.sin(ang) * window()]).astype(np.float32)


# ---------------------------------------------------------------- rede de embedding
# (altura, largura do kernel, max-pool depois ou None) de cada conv; o padding da largura é 1 só nos kernels de 3 colunas.
LAYERS = [(3, 3, None), (1, 3, None), (3, 1, (2, 2)), (1, 3, None), (3, 1, None), (1, 3, None), (3, 1, (1, 2)),
          (1, 3, None), (3, 1, None), (1, 3, None), (3, 1, (2, 2)), (1, 3, None), (3, 1, None), (1, 3, None),
          (3, 1, (1, 2)), (1, 3, None), (3, 1, None), (1, 3, None), (3, 1, (2, 2)), (3, 1, None)]
CHANNELS = [24, 24, 24, 48, 48, 48, 48, 72, 72, 72, 72] + [96] * 9
BN_EPS = 1e-3  # BatchNormalization() sem epsilon no notebook de origem (célula 18): o padrão do Keras, 1e-3
LEAKY, FLOOR = 0.2, -0.4  # notebook de origem, célula 18: MyLeakyReLU = max(0.4·x/2, x), piso −0.4000000059604645


def _conv_name(i):
    return ("ZeroMeanConv2d" if i == 0 else "Conv" if i == 1 else f"Conv_{i - 1}") + "/weights"


def _bn_name(i, part):
    return ("BatchNorm" if i == 0 else f"BatchNorm_{i}") + "/" + part


def variable_shapes():
    """Nome (sem o prefixo do escopo do checkpoint) → forma de cada variável; a última conv fica sem normalização."""
    out, cin = {}, 1
    for i, ((kh, kw, _), cout) in enumerate(zip(LAYERS, CHANNELS)):
        out[_conv_name(i)] = (kh, kw, cin, cout)
        if i < len(LAYERS) - 1:
            for part in ("beta", "gamma", "moving_mean", "moving_variance"):
                out[_bn_name(i, part)] = (cout,)
        cin = cout
    return out


def out_hw(h=76, w=32):
    for kh, kw, pool in LAYERS:
        h, w = h - kh + 1, w + 2 * (kw == 3) - kw + 1
        if pool:
            h, w = h // pool[0], w // pool[1]
    return h, w


def centre_kernel(w):
    """O kernel de entrada sai com média zero por canal (o notebook de origem faz o mesmo depois de copiar os pesos)."""
    return w - w.mean(axis=(0, 1))


def load_arrays(get):
    """Pesos na ordem das camadas: kernels (altura, largura, entrada, saída) e a normalização dobrada em escala e deslocamento."""
    w = {}
    for name, shp in variable_shapes().items():
        a = np.asarray(get(name), np.float32)
        if a.shape != shp:
            raise SystemExit(f"BLOQUEIO: {name} tem forma {a.shape}, esperado {shp}")
        w[name] = a
    convs, bns = [], []
    for i in range(len(LAYERS)):
        convs.append(centre_kernel(w[_conv_name(i)]) if i == 0 else w[_conv_name(i)])
        if i < len(LAYERS) - 1:
            s = w[_bn_name(i, "gamma")] / np.sqrt(w[_bn_name(i, "moving_variance")] + BN_EPS)
            bns.append((s, w[_bn_name(i, "beta")] - w[_bn_name(i, "moving_mean")] * s))
    return convs, bns


def check_archive(fn):
    size = os.path.getsize(fn)
    with open(fn, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    if size != ARCHIVE_BYTES or h != ARCHIVE_SHA256:
        raise SystemExit(f"BLOQUEIO: arquivo de origem com {size} bytes e sha256 {h}; "
                         f"esperado {ARCHIVE_BYTES} bytes e {ARCHIVE_SHA256}")
    return h


# ---------------------------------------------------------------- comparações (numpy puro)
def max_diff(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


SCHEMES = ("cuts15", "chunks120", "steps1760")


def chunk_ranges(n, scheme):
    """Os trechos [a, b) de amostras que o pipeline dá ao mel, um esquema por caminho de uso."""
    if scheme == "cuts15":  # janelas de treino (`_windows_job_com_tempos`): cortes de 15 s, resto curto junto do anterior
        cuts = list(range(0, n, 15 * SR))
        if len(cuts) > 1 and n - cuts[-1] < 3 * SR:
            cuts.pop()
        return [(a, b) for a, b in zip(cuts, cuts[1:] + [n]) if b - a >= 2 * SR]
    if scheme == "chunks120":  # streams (`stream_embeddings`): 120 s com 4 s de aquecimento, fase de 160 amostras
        m = n - HOP
        return [(HOP + max(0, s - 4 * SR), HOP + min(s + 120 * SR, m)) for s in range(0, m, 120 * SR)]
    if scheme == "steps1760":  # streaming de 80 ms: as últimas 1760 amostras a cada passo de 1280
        return [(e - MEL_IN, e) for e in range(2 * FRAME, n + 1, FRAME)]
    raise ValueError(scheme)


def worst_over_chunks(fn_a, fn_b, x, scheme):
    return max(max_diff(fn_a(x[a:b]), fn_b(x[a:b])) for a, b in chunk_ranges(len(x), scheme))


def f16_diff(a, b, tol=TOL):
    """(elementos diferentes, elementos além do limite, maior diferença) entre dois arrays float16.

    Limite de cada elemento: um passo de float16 do maior dos dois valores, mais `tol`. Dois valores float32
    a até `tol` um do outro sempre ficam dentro dele depois do float16. Um passo só seria mais estrito que
    C1 e C2 perto de zero, onde o passo encolhe e o ruído do float32 fica. NaN conta como além do limite.
    """
    a, b = np.asarray(a, np.float16), np.asarray(b, np.float16)
    with np.errstate(invalid="ignore"):  # o passo de um NaN é NaN
        lim = np.spacing(np.maximum(np.abs(a), np.abs(b))).astype(np.float32) + np.float32(tol)
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    return int((a != b).sum()), int((~(d <= lim)).sum()), float(np.max(d, initial=0.0))


POINT_KEYS = ("thr", "patience", "recall", "fa_per_h", "fa_real_speech", "fa_tts_sentences", "hard_neg_fired")


def compare_curves(ca, cb, pick):
    """O ponto de operação (`pick`) e as contagens nele, nas duas curvas; mais quantos outros pontos diferem."""
    key = lambda r: tuple(r[k] for k in POINT_KEYS)
    pa, pb = pick(ca), pick(cb)
    same_pick = (pa is None) == (pb is None) and (pa is None or (pa["thr"], pa["patience"]) == (pb["thr"], pb["patience"]))
    return {"same_pick": same_pick, "same_counts": same_pick and (pa is None or key(pa) == key(pb)),
            "pick_a": None if pa is None else key(pa), "pick_b": None if pb is None else key(pb),
            "curve_points_differ": sum(key(x) != key(y) for x, y in zip(ca, cb))}


# ---------------------------------------------------------------- build (torch + TensorFlow; sem execução)
def torch_mel():
    import torch

    class Mel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("dft", torch.tensor(_dft_kernel())[:, None])
            self.register_buffer("mel", torch.tensor(mel_matrix().astype(np.float32)))

        def forward(self, x):  # [lote, amostras] -> [lote, 1, quadros, 32]
            y = torch.nn.functional.conv1d(x[:, None], self.dft, stride=HOP)
            p = y[:, :N_FFT // 2 + 1] ** 2 + y[:, N_FFT // 2 + 1:] ** 2
            db = 10 * torch.log10(torch.clamp(torch.matmul(self.mel, p), min=AMIN))
            return torch.clamp(db, min=db.max() - TOP_DB).transpose(1, 2)[:, None]
    return Mel().eval()


def torch_embedding(convs, bns):
    import torch
    F = torch.nn.functional

    class Emb(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for i, k in enumerate(convs):
                self.register_buffer(f"k{i}", torch.tensor(np.ascontiguousarray(k.transpose(3, 2, 0, 1))))
            for i, (s, b) in enumerate(bns):
                self.register_buffer(f"s{i}", torch.tensor(s).reshape(1, -1, 1, 1))
                self.register_buffer(f"b{i}", torch.tensor(b).reshape(1, -1, 1, 1))

        def forward(self, x):  # [lote, 76, 32, 1] -> [lote, 1, 1, 96]
            x = x.permute(0, 3, 1, 2)
            for i, (kh, kw, pool) in enumerate(LAYERS):
                x = F.conv2d(x, getattr(self, f"k{i}"), padding=(0, int(kw == 3)))
                if i == 0:
                    x = torch.relu(x)
                if i < len(LAYERS) - 1:
                    x = x * getattr(self, f"s{i}") + getattr(self, f"b{i}")
                    x = torch.clamp(torch.maximum(LEAKY * x, x), min=FLOOR)
                if pool:
                    x = F.max_pool2d(x, pool)
            return x.permute(0, 2, 3, 1)
    return Emb().eval()


def tflite_mel():
    import tensorflow as tf
    t = 1 + (MEL_IN - N_FFT) // HOP
    idx = (np.arange(t)[:, None] * HOP + np.arange(N_FFT)[None]).astype(np.int32)
    dft, mel = _dft_kernel().T, mel_matrix().astype(np.float32).T

    def f(x):
        y = tf.matmul(tf.gather(x[0], idx), dft)
        p = y[:, :N_FFT // 2 + 1] ** 2 + y[:, N_FFT // 2 + 1:] ** 2
        db = 10 * tf.math.log(tf.maximum(tf.matmul(p, mel), AMIN)) / np.log(10.0)
        return tf.maximum(db, tf.reduce_max(db) - TOP_DB)[None, None]
    return _lite(tf.function(f, input_signature=[tf.TensorSpec([1, MEL_IN], tf.float32)]))


def tflite_embedding(convs, bns):
    import tensorflow as tf

    def f(x):
        for i, (kh, kw, pool) in enumerate(LAYERS):
            if kw == 3:
                x = tf.pad(x, [[0, 0], [0, 0], [1, 1], [0, 0]])
            x = tf.nn.conv2d(x, convs[i], 1, "VALID")
            if i == 0:
                x = tf.nn.relu(x)
            if i < len(LAYERS) - 1:
                x = x * bns[i][0] + bns[i][1]
                x = tf.maximum(tf.maximum(LEAKY * x, x), FLOOR)
            if pool:
                x = tf.nn.max_pool2d(x, pool, pool, "VALID")
        return x
    return _lite(tf.function(f, input_signature=[tf.TensorSpec([1, 76, 32, 1], tf.float32)]))


def _lite(f):
    import tensorflow as tf
    m = tf.Module()
    m.f = f
    return tf.lite.TFLiteConverter.from_concrete_functions([f.get_concrete_function()], m).convert()


def _sha256_file(fn):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_build(out, src):
    os.makedirs(out, exist_ok=True)
    fn = src
    if src.startswith("http"):
        fn = os.path.join(out, "archive.tar.gz")
        urllib.request.urlretrieve(src, fn)
    sha = check_archive(fn)
    print("origem ok", ARCHIVE_BYTES, sha)
    ex = os.path.join(out, "src")
    with tarfile.open(fn) as t:
        t.extractall(ex, filter="data")
    import tensorflow as tf
    import torch
    rd = tf.train.load_checkpoint(os.path.join(ex, "variables", "variables"))
    tail = _conv_name(0)  # o prefixo do escopo é o que vem antes do kernel de entrada
    prefix = [n for n in rd.get_variable_to_shape_map() if n.endswith(tail)][0][:-len(tail)]
    convs, bns = load_arrays(lambda name: rd.get_tensor(prefix + name))
    kw = dict(opset_version=17, dynamo=False)
    torch.onnx.export(torch_mel(), torch.zeros(1, 32000), os.path.join(out, "melspectrogram.onnx"),
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch_size", 1: "samples"}, "output": {0: "batch_size", 2: "time"}}, **kw)
    torch.onnx.export(torch_embedding(convs, bns), torch.zeros(1, 76, 32, 1), os.path.join(out, "embedding_model.onnx"),
                      input_names=["input_1"], output_names=["output"],
                      dynamic_axes={"input_1": {0: "batch"}, "output": {0: "batch"}}, **kw)
    for name, blob in (("melspectrogram.tflite", tflite_mel()), ("embedding_model.tflite", tflite_embedding(convs, bns))):
        with open(os.path.join(out, name), "wb") as f:
            f.write(blob)
    names = ("melspectrogram.onnx", "embedding_model.onnx", "melspectrogram.tflite", "embedding_model.tflite")
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        f.writelines(f"{_sha256_file(os.path.join(out, n))}  {n}\n" for n in names)
    from importlib import metadata
    ver = []
    for d in ("numpy", "torch", "onnx", "onnxruntime", "tensorflow", "ai-edge-litert"):
        try:
            ver.append(f"{d} {metadata.version(d)}")
        except metadata.PackageNotFoundError:
            ver.append(f"{d} not installed")
    with open(os.path.join(out, "versions.txt"), "w") as f:
        f.write(f"python {sys.version.split()[0]}\n" + "\n".join(ver) + "\n")
    print(open(os.path.join(out, "SHA256SUMS")).read(), end="")


# ---------------------------------------------------------------- check e devcheck (sem execução)
def _sess(fn):
    import onnxruntime as ort
    return ort.InferenceSession(fn, providers=["CPUExecutionProvider"])


def _mel_of(s):
    return lambda x: s.run(None, {s.get_inputs()[0].name: np.asarray(x, np.float32)[None]})[0].reshape(-1, N_MELS)


def _emb_of(s):
    return lambda w: s.run(None, {s.get_inputs()[0].name: np.asarray(w, np.float32)})[0].reshape(len(w), 96)


def _upstream_pair():
    import ww
    for f in ("melspectrogram.onnx", "embedding_model.onnx"):
        ww.fetch(ww.URLS["base"].format(f=f), ww.path("models", f))
    return ww.path("models")


def cmd_check(wav, d, head_onnx, report):
    import export_tflite as ex
    import ww
    from openwakeword.model import Model
    from openwakeword.utils import AudioFeatures
    up = _upstream_pair()
    pair = lambda root: (os.path.join(root, "melspectrogram.onnx"), os.path.join(root, "embedding_model.onnx"))
    xi = ww.to_int16(ww.read(wav))
    xf = xi.astype(np.float32)  # o mel recebe valores de int16 como float, como no openWakeWord
    mel_c, mel_u = _mel_of(_sess(pair(d)[0])), _mel_of(_sess(pair(up)[0]))
    emb_c, emb_u = _emb_of(_sess(pair(d)[1])), _emb_of(_sess(pair(up)[1]))
    c1 = {s: worst_over_chunks(mel_c, mel_u, xf, s) for s in SCHEMES}
    for s, v in c1.items():
        print(f"C1 mel {s}: dif máx {v:.3e} {'ok' if v <= TOL else 'ACIMA'}")
    print(f"C1 mel_ref contra o ONNX limpo (só relato), cuts15: {worst_over_chunks(mel_ref, mel_c, xf, 'cuts15'):.3e}")
    m = mel_u(xf) / 10 + 2  # a mesma entrada para os dois embeddings
    w = np.lib.stride_tricks.sliding_window_view(m, (76, N_MELS))[::8, 0][..., None]
    c2 = max(max_diff(emb_c(w[i:i + 256]), emb_u(w[i:i + 256])) for i in range(0, len(w), 256))
    print(f"C2 embedding na mesma entrada: dif máx {c2:.3e} {'ok' if c2 <= TOL else 'ACIMA'}")
    feats = lambda root: AudioFeatures(melspec_model_path=pair(root)[0], embedding_model_path=pair(root)[1],
                                       inference_framework="onnx", ncpu=1)
    Fc, Fu = feats(d), feats(up)
    for s in ("cuts15", "chunks120"):
        print(f"C3 cadeia inteira {s} (só relato): dif máx "
              f"{worst_over_chunks(Fc._get_embeddings, Fu._get_embeddings, xi, s):.3e}")
    rep = json.load(open(report))
    thr, pat = rep["threshold_from_val"], rep.get("patience_from_val", 1)

    def stream(root):
        mo = Model(wakeword_models=[head_onnx], inference_framework="onnx",
                   melspec_model_path=pair(root)[0], embedding_model_path=pair(root)[1])
        key = list(mo.models)[0]
        return np.array([mo.predict(xi[k * FRAME:(k + 1) * FRAME])[key] for k in range(len(xi) // FRAME)])
    sc_c, sc_u = stream(d), stream(up)
    t = (np.arange(len(sc_c)) + 1) * FRAME / SR
    cmp = ex.compare_triggers(sc_c[WARM:], t[WARM:], sc_u[WARM:], t[WARM:], thr, patience=pat)
    d4 = max_diff(sc_c[WARM:], sc_u[WARM:])
    ok_onnx = d4 <= TOL and cmp["same"]
    print(f"C4 Model, limpo contra upstream, depois de {WARM} passos: dif máx {d4:.3e}, limiar {thr} paciência {pat}, "
          f"disparos {np.round(cmp['tflite'], 2).tolist()} contra {np.round(cmp['official'], 2).tolist()}: "
          f"{'iguais' if cmp['same'] else 'DIFERENTES'}")
    hs = _sess(head_onnx)
    port = np.array(ex.stream_tflite(xi, ex.tfl(os.path.join(d, "melspectrogram.tflite")),
                                     ex.tfl(os.path.join(d, "embedding_model.tflite")),
                                     lambda e: hs.run(None, {"input": e.astype(np.float32)})[0])["score"])
    tl = ex.compare_triggers(port[WARM:], t[WARM:], sc_c[WARM:], t[WARM:], thr, patience=pat)
    print(f"C4 TFLite limpo em streaming contra o Model limpo: dif máx {max_diff(port[WARM:], sc_c[WARM:]):.3e}, "
          f"disparos {'iguais' if tl['same'] else 'DIFERENTES'}")
    print("C4", "pass" if ok_onnx and tl["same"] else "FAIL")
    print("C1+C2", "pass" if max(c1.values()) <= TOL and c2 <= TOL else "acima de 1e-4")


def _link_models(root):
    """Aponta os links de recursos do pacote para os arquivos de `root`: `AudioFeatures` lê dali."""
    import openwakeword
    res = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
    os.makedirs(res, exist_ok=True)
    for f in ("melspectrogram.onnx", "embedding_model.onnx"):
        dst = os.path.join(res, f)
        if os.path.islink(dst):
            os.remove(dst)
        elif os.path.exists(dst):
            raise SystemExit(f"BLOQUEIO: {dst} é um arquivo do pacote (esperava um link); apague-o só se for esta máquina descartável")
        os.symlink(os.path.abspath(os.path.join(root, f)), dst)


def c5(head_pt, st, clean16, times_equal=True):
    import torch
    import ww
    net = ww.build_head()
    net.load_state_dict(torch.load(head_pt))
    net.eval()
    stored = st["emb"].astype(np.float16)
    if clean16.shape != stored.shape:
        print(f"C5 formas diferentes: {clean16.shape} contra {stored.shape}")
        print("C5 FAIL")
        return False
    differ, beyond, worst = f16_diff(clean16, stored)
    r = compare_curves(ww.curves(net, st), ww.curves(net, dict(st, emb=clean16.astype(np.float32))), ww.pick)
    print(f"C5 elementos: {differ} de {stored.size} diferem, {beyond} além de um passo de float16 mais {TOL:.0e}, "
          f"dif máx {worst:.3e}; tempos iguais: {'sim' if times_equal else 'FALHOU'}")
    print(f"C5 ponto de operação: guardado {r['pick_a']}, limpo {r['pick_b']}; mesmo ponto: {r['same_pick']}, "
          f"mesmas contagens: {r['same_counts']}; outros pontos da curva que diferem: {r['curve_points_differ']}")
    ok = times_equal and r["same_pick"] and r["same_counts"] and r["pick_a"] is not None  # sem ponto nos dois, nada foi comparado
    print("C5", "pass" if ok else "FAIL")  # a decisão: tempos, ponto e contagens
    print("C5 elementos", "pass" if beyond == 0 else "acima")  # como C1 e C2: com C4 e C5 passando, vira BLOQUEIO
    return ok and beyond == 0


def cmd_devcheck(d, head_pt, out, upstream=False):
    import ww
    _link_models(_upstream_pair() if upstream else d)
    st = ww.load_stream("val")
    if not st["shards"]:
        raise SystemExit("BLOQUEIO: sem os shards do stream de dev em work/ (restaure o work.tar da R0)")
    emb, times = ww.stream_embeddings_shards(ww.load_audio_shards(st["shards"]))
    clean = emb.astype(np.float16)
    np.save(out, clean)
    print("C5 controle (arquivos do upstream)" if upstream else "C5 arquivos limpos", out)
    return c5(head_pt, st, clean, times_equal=bool(np.array_equal(times, st["times"])))


def cmd_devgate(head_pt, npy):
    import ww
    return c5(head_pt, ww.load_stream("val"), np.load(npy))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("args", nargs=2, metavar=("pasta", "origem"))
    sub.add_parser("check").add_argument("args", nargs=4, metavar=("wav", "pasta", "cabeça.onnx", "report.json"))
    p = sub.add_parser("devcheck")
    p.add_argument("args", nargs=3, metavar=("pasta", "head.pt", "saída.npy"))
    p.add_argument("--upstream", action="store_true")
    sub.add_parser("devgate").add_argument("args", nargs=2, metavar=("head.pt", "limpo.npy"))
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if a.cmd == "build":
        cmd_build(*a.args)
    elif a.cmd == "check":
        cmd_check(*a.args)
    elif a.cmd == "devcheck":
        sys.exit(0 if cmd_devcheck(*a.args, upstream=a.upstream) else 1)
    else:
        sys.exit(0 if cmd_devgate(*a.args) else 1)
