"""Leva o modelo treinado pro celular (TFLite) e confere que ele dá a mesma nota do `openwakeword.Model`.

Uso:
    python export_tflite.py mel                 # models/melspectrogram_1760.tflite (entrada fixa)
    python export_tflite.py head                # out/<name>_head.tflite a partir de out/head.pt (precisa de tensorflow)
    python export_tflite.py sample <saida.wav>  # wav com a palavra e as parecidas, do shard 0 do teste (--small: o fixture inteiro)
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
import soundfile as sf

import ww

FRAME, EXTRA = ww.FRAME, 480  # o melspectrogram de 1 bloco precisa de 480 amostras do bloco anterior
MEL_IN = FRAME + EXTRA
WARM = 26  # blocos até as janelas (76 quadros mel + 16 embeddings) terem só áudio de verdade

# Amostra do `sample`: fala real sem eventos + a palavra e as parecidas, com margem dos dois lados.
SAMPLE_N = 5
SAMPLE_BEFORE = 1.0  # s antes de cada fala inserida
SAMPLE_AFTER = 1.5  # s depois de cada fala inserida
SAMPLE_SPEECH = 35.0  # s de fala real sem nenhum evento
SAMPLE_MAX = 180.0  # 3 min


def plan_sample(events, dur, n=SAMPLE_N, before=SAMPLE_BEFORE, after=SAMPLE_AFTER, want_speech=SAMPLE_SPEECH):
    """Escolhe `n` positivas e `n` parecidas, cada uma com a margem inteira e sem outra fala dentro.

    A margem só vale se for áudio que existe e não tem nenhum outro evento: uma vizinha colada
    descaracterizaria as 1 s / 1,5 s. Falha se o stream não tiver `n` de cada tipo.
    """
    chosen = []
    for kind in ("pos", "neg"):
        got = 0
        for i, (k, a, b, _) in enumerate(events):
            if k != kind or a < before or b + after > dur:
                continue
            w0, w1 = a - before, b + after
            if any(o[1] < w1 and o[2] > w0 for j, o in enumerate(events) if j != i):
                continue  # outra fala cairia na margem
            if any(w0 < c["w1"] and w1 > c["w0"] for c in chosen):
                continue  # região já escolhida
            chosen.append({"kind": kind, "start": a, "end": b, "w0": w0, "w1": w1})
            got += 1
            if got >= n:
                break
        if got < n:
            raise SystemExit(f"o áudio lido tem menos de {n} falas '{kind}' com {before} s antes e {after} s depois")
    # Fala real sem evento: os vãos entre tudo o que já é evento (escolhido ou não).
    busy = sorted([(c["w0"], c["w1"]) for c in chosen] + [(e[1], e[2]) for e in events])
    gaps, prev = [], 0.0
    for a, b in busy:
        if a - prev >= 1.0:
            gaps.append((prev, a))
        prev = max(prev, b)
    if dur - prev >= 1.0:
        gaps.append((prev, dur))
    speech, total = [], 0.0
    for a, b in gaps:
        start = a
        while total < want_speech and start + 1.0 <= b:
            take = min(5.0, b - start, want_speech - total)
            speech.append((start, start + take))
            start += take
            total += take
        if total >= want_speech:
            break
    if total < 30.0:
        raise SystemExit(f"o áudio lido só deu {total:.1f} s de fala sem evento (precisa de 30 s)")
    return chosen, speech


def build_sample(x, events):
    """Monta o wav: fala livre de aquecimento, depois as falas e a fala livre na ordem do tempo.

    Devolve (áudio int16, falas usadas com o tempo novo, trechos de fala livre que entraram).
    Tudo é contado em amostras inteiras, então o total nunca passa de `SAMPLE_MAX` pelo
    arredondamento. Antes do primeiro evento vão ao menos `WARM` blocos de fala livre: o
    `check` descarta esses blocos, e um evento ali dentro não contaria como disparo.
    """
    events = ww.normalize_events(events)  # cache v1 sem voz; aqui interessa só o intervalo
    chosen, speech = plan_sample(events, len(x) / ww.SR)
    sr = ww.SR
    max_n = int(SAMPLE_MAX * sr)  # o teto é controlado em amostras, não em segundos soltos
    min_n = int(30.0 * sr)
    warm_n = WARM * FRAME  # 2,08 s: o aquecimento que o `check` descarta
    before_n = int(round(SAMPLE_BEFORE * sr))
    after_n = int(round(SAMPLE_AFTER * sr))
    one_n = int(round(1.0 * sr))  # menor trecho de fala livre aceito

    # O `plan_sample` pode fechar a fala livre com um resto < 1 s; um trecho assim não serve.
    speech = [(a, b) for a, b in speech if int(round(b * sr)) - int(round(a * sr)) >= one_n]

    # Cada fala entra com a margem inteira, medida em amostras para o arredondamento não encolher.
    ev = []
    for c in chosen:
        s, e = int(round(c["start"] * sr)), int(round(c["end"] * sr))
        ev.append((max(0, s - before_n), e + after_n, s, e, c))
    ev.sort(key=lambda p: p[0])
    ev_n = sum(j - i for i, j, _, _, _ in ev)
    room = max_n - ev_n
    if room < min_n:
        raise SystemExit(f"as falas escolhidas ocupam {ev_n / sr:.1f} s; sobra {room / sr:.1f} s "
                         f"para pelo menos {min_n / sr:.0f} s de fala livre")

    # Aquecimento primeiro: fala livre antes de qualquer evento, até passar dos `WARM` blocos
    # (vãos curtos podem precisar de mais de um). Reordenar é seguro: os trechos livres não
    # cobrem evento nenhum, e no wav eles viram um bloco contínuo de fala livre. Cada passo tira
    # ao menos 1 s (o resto de um vão consumido pela metade fica para o corpo); se o vão inteiro
    # é o que sobra e o resto seria < 1 s, ele vai inteiro.
    spans = []
    for a, b in speech:
        i, j = int(round(a * sr)), int(round(b * sr))
        if j - i >= one_n:
            spans.append((i, j))
    budget, warm, free_n, li = room, [], 0, 0
    while li < len(spans) and free_n < warm_n:
        i, j = spans[li]
        take = min(j - i, max(warm_n - free_n, one_n), budget)
        if 0 < j - i - take < one_n and j - i <= budget:
            take = j - i  # o vão inteiro: um resto < 1 s seria descartado pelo corpo
        if take < one_n:
            break
        warm.append((i, i + take))
        free_n += take
        budget -= take
        if take < j - i:
            spans[li] = (i + take, j)  # o resto do vão fica para o corpo
        else:
            li += 1

    # Mais fala livre: vãos até o alvo do `plan_sample` ou até o que o teto de 3 min deixa
    # (`target`), o que for menor. Trechos valem >= 1 s, exceto o último quando o piso de 30 s
    # só fecha com um resto menor: aí ele entra do mesmo jeito, em vez de abortar por 0,5 s.
    target_n = int(SAMPLE_SPEECH * sr)
    target = min(target_n, room)  # >= min_n, porque `room >= min_n` foi checado acima
    body = []
    for i, j in spans[li:]:
        if free_n >= target:
            break
        take = min(j - i, target - free_n, budget)
        if take < one_n:
            if free_n >= min_n:
                continue  # o piso já está fechado; pula o resto curto deste vão
            take = min(j - i, min_n - free_n, budget)  # abaixo do piso: fecha, mesmo com < 1 s
            if take <= 0:
                continue
        body.append((i, i + take))
        free_n += take
        budget -= take
    if free_n < min_n:
        raise SystemExit(f"a amostra só coube com {free_n / sr:.1f} s de fala livre")

    head = np.concatenate([x[i:j] for i, j in warm])
    out, t = [head.astype(np.int16)], len(head)
    items = [(i, j, c, s, e) for i, j, s, e, c in ev] + [(i, j, None, None, None) for i, j in body]
    items.sort(key=lambda p: p[0])
    used = []
    for i, j, c, s, e in items:
        if c is not None:
            used.append(dict(c, new_start=(t + s - i) / sr, new_end=(t + e - i) / sr))
        out.append(x[i:j].astype(np.int16))
        t += j - i
    assert t <= max_n, (t, max_n)
    return np.concatenate(out).astype(np.int16), used, [(i / sr, j / sr) for i, j in warm + body]


def sample(dst, src=None, small=False):
    """Shard 0 do stream de teste (vozes de teste, nunca treinadas) → um wav para o `check`.

    No smoke (`small`) o teste fica de fora: lê o fixture inteiro, que as vozes do dev formam. Lá o
    shard tem 0,1 h, e o shard 0 pode ter menos de 5 falas de um tipo (F-04).
    """
    if small and src is None:
        s = ww.load_stream("fixture", with_x=True)
        x, events = s["x"][:], s["events"]
    else:
        d = np.load(src or ww.stream_shard_path("test", 0))
        x, events = d["x"], json.loads(str(d["events"]))
    dur = len(x) / ww.SR
    # Um shard pode ter só parte do stream: os eventos dele é que valem para este áudio.
    events = [e for e in events if e[1] < dur]
    audio, used, speech = build_sample(x, events)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    sf.write(dst, audio, ww.SR, subtype="PCM_16")
    print(f"salvo {dst}: {len(audio) / ww.SR:.1f} s, {len(used)} falas inseridas, "
          f"{sum(b - a for a, b in speech):.1f} s de fala livre em {len(speech)} trechos")
    for u in used:
        print(f"  {u['kind']:3} {u['start']:7.2f}–{u['end']:7.2f} s → {u['new_start']:7.2f}–{u['new_end']:7.2f} s")
    return used


def compare_triggers(sc_a, times_a, sc_b, times_b, thr, patience=1):
    """Função pura: os disparos das duas séries, no mesmo limiar e paciência.

    `sim` só quando cada lado dispara a mesma quantidade, nos mesmos instantes. Diferença de
    pontuação pode adiantar/atrasar um bloco: aí é `não`, e o check diz isso em vez de esconder.
    """
    ta = ww.triggers(np.asarray(sc_a), np.asarray(times_a), thr, patience=patience)
    tb = ww.triggers(np.asarray(sc_b), np.asarray(times_b), thr, patience=patience)
    same = len(ta) == len(tb) and bool(np.allclose(ta, tb, rtol=0, atol=1e-6))
    return {"tflite": ta, "official": tb, "same": same, "thr": thr, "patience": patience}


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
    rep = json.load(open(ww.path("out", "report.json")))
    thr, pat = rep["threshold_from_val"], rep.get("patience_from_val", 1)
    print(f"blocos com nota >= 0,95: tflite {np.where(port >= 0.95)[0].tolist()} "
          f"oficial {np.where(off >= 0.95)[0].tolist()}")
    # O ponto que importa é o da validação (o celular usa esse). O aquecimento fica fora, como
    # no celular: disparo só vale depois dos primeiros `WARM` blocos.
    times = (np.arange(len(port)) + 1) * FRAME / ww.SR
    cmp = compare_triggers(port[WARM:], times[WARM:], off[WARM:], times[WARM:], thr, patience=pat)
    print(f"disparos no limiar {thr} + paciência {pat} (depois de {WARM} blocos de aquecimento):")
    print("  tflite  ", np.round(cmp["tflite"], 2).tolist())
    print("  oficial ", np.round(cmp["official"], 2).tolist())
    print("disparos iguais: sim" if cmp["same"] else "disparos iguais: não")
    if reference:
        b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
        json.dump({"frame": FRAME, "extra": EXTRA, "melFrames": 8, "embDim": 96, "warmup": WARM, "audioInt16": b64(x.astype("<i2")),
                   "melFloat32": b64(np.stack(ref["mel"]).astype("<f4")), "embFloat32": b64(np.stack(ref["emb"]).astype("<f4")),
                   "score": [round(v, 6) for v in ref["score"]]}, open(reference, "w"))
        print("referência salva em", reference)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["mel", "head", "sample", "check"])
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--reference")
    ap.add_argument("--small", action="store_true", help="sample: o fixture inteiro, no lugar do shard 0 do teste")
    a = ap.parse_args()
    if a.cmd == "mel":
        for f in ("melspectrogram.tflite", "embedding_model.tflite"):
            ww.fetch(ww.URLS["base"].format(f=f), ww.path("models", f))
        patch_mel(ww.path("models", "melspectrogram.tflite"), ww.path("models", "melspectrogram_1760.tflite"))
    elif a.cmd == "head":
        head_tflite(ww.path("out", "head.pt"), ww.path("out", f"{ww.NAME}_head.tflite"))
    elif a.cmd == "sample":
        if not a.audio:
            ap.error("sample precisa do wav de saída (ex.: out/check.wav)")
        sample(a.audio, small=a.small)
    else:
        check(a.audio, a.reference)
