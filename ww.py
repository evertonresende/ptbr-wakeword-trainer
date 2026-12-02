#!/usr/bin/env python3
"""Treina e mede uma palavra de ativação em português num modelo openWakeWord (cabeça ONNX pequena).

Uso (de dentro da pasta, com as dependências instaladas):
    python ww.py all [--small]      # data → gen → feats → train → eval
    python ww.py data|gen|feats|train|eval [--small]
    python ww.py real <pasta>       # gravações de verdade (qualquer formato que o ffmpeg leia)

A palavra vem de um JSON (`WW_WORD=words/minha.json`, padrão `words/jabuti.json`): nome, frases
com a palavra e frases PARECIDAS de som (os negativos difíceis). Só fontes com licença comercial
(THIRD_PARTY.md). Falantes separados por split: o teste usa vozes
que o treino nunca ouviu. A nota final é por streaming, como no celular: blocos de 80 ms no
`openwakeword.Model`, com as palavras inseridas em horas de fala real.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.request

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly
from scipy.stats import chi2

ROOT = os.path.dirname(os.path.abspath(__file__))
SR = 16000
CLIP = 2 * SR  # 2,0 s = exatamente 16 quadros de embedding (a entrada da cabeça)
FRAME = 1280  # 80 ms, o bloco do streaming


def load_word(fn):
    """O JSON da palavra, validado (lista de texto vazia ou string no lugar de lista falha aqui, não no TTS)."""
    w = json.load(open(fn, encoding="utf-8"))
    assert re.fullmatch(r"[a-z0-9_-]+", w.get("name", "")), f"{fn}: name só com a-z, 0-9, _ e -"
    for k in ("positives", "hard_negatives"):
        assert isinstance(w.get(k), list) and w[k] and all(isinstance(t, str) and t.strip() for t in w[k]), \
            f"{fn}: {k} tem que ser uma lista de frases"
    return w


WORD = load_word(os.path.join(ROOT, os.environ.get("WW_WORD", os.path.join("words", "jabuti.json"))))
NAME = WORD["name"]  # nome dos arquivos: out/<name>.onnx
POS_TEXTS = WORD["positives"]  # a palavra, sozinha e em frases curtas
HARD_NEG_TEXTS = WORD["hard_negatives"]  # parecidas de som: o que mais gera alarme falso
SPOKEN = POS_TEXTS[0].strip("!?.,").lower()  # a palavra como se fala (fora das frases comuns)

# Falantes por split (nenhum aparece em dois). edresson ficou de fora: foi ajustada a partir da
# voz "ryan" (dataset CC BY-NC-SA, não comercial).
PIPER = {"faber": "train", "cadu": "train", "jeff": "test"}
KOKORO = {
    "train": ["pf_dora", "pm_alex", "af_heart", "af_bella", "af_sky", "af_nova", "af_river",
              "af_jessica", "af_alloy", "af_aoede", "af_kore", "am_adam", "am_eric", "am_liam",
              "am_onyx", "am_puck", "am_echo", "am_fenrir", "bf_alice", "bf_isabella", "bf_lily",
              "bm_george", "bm_lewis", "bm_fable", "ef_dora", "em_alex", "if_sara", "im_nicola",
              "ff_siwis", "hf_alpha", "hm_omega",
              # misturas com as vozes nativas: mais timbres com sotaque brasileiro
              "pf_dora,af_bella", "pf_dora,bf_isabella", "pf_dora,af_nova", "pm_alex,am_eric",
              "pm_alex,bm_george", "pm_alex,am_liam", "pf_dora,ef_dora", "pm_alex,em_alex"],
    "val": ["af_nicole", "bm_daniel", "hf_beta"],
    "test": ["pm_santa", "af_sarah", "am_michael", "bf_emma"],
}
# (positivos, parecidas, frases comuns faladas pelas mesmas vozes) por split
COUNTS = {"train": (5000, 5000, 3000), "val": (400, 400, 200), "test": (600, 600, 300)}
MLS_TRAIN_FILES = 9000  # ~37 h de MLS pt no treino
PART = None  # gen --part i/n (vários processos no mesmo GPU)
# cada processo do ONNX segura ~1,2 GB (arena): mais processos pedem mais memória
WORKERS = min(os.cpu_count(), 6)

URLS = {
    "voices": "https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/{v}/medium/pt_BR-{v}-medium.{ext}",
    "base": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/{f}",
    "fleurs": "https://huggingface.co/datasets/google/fleurs/resolve/main/data/pt_br/{f}",
    "mls": "https://dl.fbaipublicfiles.com/mls/mls_portuguese_opus.tar.gz",
    "libri": ["https://openslr.elda.org/resources/12/dev-clean.tar.gz", "https://us.openslr.org/resources/12/dev-clean.tar.gz",
              "https://www.openslr.org/resources/12/dev-clean.tar.gz"],
}


def p(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def path(*a):
    return os.path.join(ROOT, *a)


def to_int16(x):
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def trim(x, thr=0.01, pad=int(0.05 * SR)):
    idx = np.where(np.abs(x) > thr * max(np.abs(x).max(), 1e-6))[0]
    if len(idx) == 0:
        return x
    return x[max(idx[0] - pad, 0): idx[-1] + pad]


def resample(x, sr_in):
    if sr_in == SR:
        return x
    g = np.gcd(SR, sr_in)
    return resample_poly(x, SR // g, sr_in // g)


def read(f):
    x, sr = sf.read(f, dtype="float32", always_2d=True)
    return resample(x[:, 0], sr).astype(np.float32)


def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-12)


# ---------------------------------------------------------------- data
def fetch(url, dest):
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        urllib.request.urlretrieve(url, dest + ".part")
        os.replace(dest + ".part", dest)


def untar_stream(url, dest, keep=lambda name: True):
    """Baixa e extrai em streaming (sem guardar o .tar.gz)."""
    with urllib.request.urlopen(url, timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
            if m.isfile() and keep(m.name):
                t.extract(m, dest, filter="data")


def cmd_data(small):
    for v in PIPER:
        for ext in ("onnx", "onnx.json"):
            fetch(URLS["voices"].format(v=v, ext=ext), path("voices", f"pt_BR-{v}-medium.{ext}"))
    import openwakeword
    res = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
    for f in ("melspectrogram.onnx", "embedding_model.onnx"):
        fetch(URLS["base"].format(f=f), path("models", f))
        os.makedirs(res, exist_ok=True)
        if not os.path.exists(os.path.join(res, f)):
            os.symlink(path("models", f), os.path.join(res, f))
    for s in ("dev", "test", "train"):
        fetch(URLS["fleurs"].format(f=f"{s}.tsv"), path("data", "fleurs", f"{s}.tsv"))
        if not glob.glob(path("data", "fleurs", s, "*.wav")):
            untar_stream(URLS["fleurs"].format(f=f"audio/{s}.tar.gz"), path("data", "fleurs"))
        p("fleurs", s, len(glob.glob(path("data", "fleurs", s, "*.wav"))))
    if not small and not glob.glob(path("data", "mls", "*", "test", "audio", "*")):
        untar_stream(URLS["mls"], path("data", "mls"), lambda n: n.endswith(".opus"))
    # LibriSpeech (inglês) é opcional: o openslr.org às vezes não responde do Colab.
    for url in [] if small or glob.glob(path("data", "libri", "LibriSpeech", "dev-clean", "*")) else URLS["libri"]:
        try:
            untar_stream(url, path("data", "libri"), lambda n: n.endswith(".flac"))
            break
        except OSError as e:
            p("LibriSpeech falhou em", url, e)
    p("dados ok")


def speech_files(role, small):
    """Fala real por papel: train | val | test (FLEURS + MLS pt; LibriSpeech só no treino)."""
    sub = {"train": "train", "val": "dev", "test": "test"}[role]
    fs = sorted(glob.glob(path("data", "fleurs", sub, "*.wav")))
    ms = sorted(glob.glob(path("data", "mls", "*", sub, "audio", "*", "*", "*.opus")))
    ls = sorted(glob.glob(path("data", "libri", "LibriSpeech", "dev-clean", "*", "*", "*.flac"))) if role == "train" else []
    rng = np.random.default_rng(5)
    ms = list(rng.permutation(ms))
    if role == "train":
        ms = ms[:MLS_TRAIN_FILES]
    elif role == "val":
        ms = ms[:300]  # ~1,2 h
    if small:
        fs, ms, ls = fs[: {"train": 150, "val": 60, "test": 120}[role]], ms[:40], ls[:40]
    return fs + ms + ls


def sentences(role):
    sub = {"train": "train", "val": "dev", "test": "test"}[role]
    rows = [l.split("\t")[2] for l in open(path("data", "fleurs", f"{sub}.tsv"), encoding="utf-8")]
    # a palavra numa frase "comum" viraria negativo: fora (palavra real pode aparecer no FLEURS)
    return sorted({r for r in rows if 10 < len(r) < 110 and SPOKEN not in r.lower()})


# ---------------------------------------------------------------- gen (TTS)
def speakers(split):
    return [("piper", v) for v, s in PIPER.items() if s == split] + [("kokoro", v) for v in KOKORO[split]]


def shares(n, k):
    """n falas divididas por k falantes: os primeiros n % k ganham uma a mais."""
    base, extra = divmod(n, k)
    return [base + (1 if i < extra else 0) for i in range(k)]


def part_n(n, split, part):
    """Quantas falas a parte `gen --part i/k` gera para um total de `n` no split."""
    cotas = shares(n, len(speakers(split)))
    return sum(cotas[j] for j in range(len(cotas)) if j % part[1] == part[0])


def synth_all(split, texts, n, rng, engines):
    """n falas espalhadas pelos falantes do split, cada um com a sua cota, com velocidade e entonação variadas."""
    from piper import SynthesisConfig
    spks = speakers(split)
    cotas = shares(n, len(spks))
    clips, who, said = [], [], []
    for k, (kind, v) in enumerate(spks):
        if PART and k % PART[1] != PART[0]:
            continue  # outro processo faz este falante (gen --part i/n)
        off = sum(cotas[:k])
        for i in range(cotas[k]):
            # cada falante começa num ponto diferente da lista: as frases comuns não se repetem entre falantes
            t = texts[(i + off) % len(texts)] if i < len(texts) else texts[rng.integers(len(texts))]
            if kind == "piper":
                voice = engines["piper"][v]
                cfg = SynthesisConfig(length_scale=float(rng.uniform(0.8, 1.35)),
                                      noise_scale=float(rng.uniform(0.4, 0.9)),
                                      noise_w_scale=float(rng.uniform(0.3, 1.0)))
                a = np.concatenate([c.audio_float_array for c in voice.synthesize(t, syn_config=cfg)])
                a = resample(a, voice.config.sample_rate)
            else:
                kp = engines["kokoro"]
                a = np.concatenate([r.audio.cpu().numpy() for r in kp(t, voice=v, speed=float(rng.uniform(0.8, 1.25)))])
                a = resample(a, 24000)
            clips.append(trim(a.astype(np.float32)))
            who.append(f"{kind}:{v}")
            said.append(t)
            if len(clips) % 250 == 0:
                p(f"  {split}: {len(clips)} falas…")
    return clips, who, said


def save_clips(fn, clips, who, said):
    offs = np.cumsum([0] + [len(c) for c in clips])
    np.savez(fn, audio=to_int16(np.concatenate(clips)), offs=offs, who=np.array(who), text=np.array(said))


def clip_files(fn):
    return [fn] if os.path.exists(fn) else sorted(glob.glob(fn[:-4] + ".p*of*.npz"))  # partes do gen --part


def load_texts(fn):
    """O texto de cada fala, na mesma ordem do `load_clips`."""
    return [t for f in clip_files(fn) for t in np.load(f)["text"]]


def load_clips(fn):
    clips, who = [], []
    for f in clip_files(fn):
        d = np.load(f)
        a = d["audio"].astype(np.float32) / 32767
        clips += [a[d["offs"][i]: d["offs"][i + 1]] for i in range(len(d["offs"]) - 1)]
        who += list(d["who"])
    if not clips:
        raise FileNotFoundError(fn)
    return clips, who


def normalize_events(events):
    """Evento de 3 campos (cache v1) → 4 campos `(tipo, a, b, voz)`.

    O cache v1 não guardava a voz, e a ordem dos eventos não é confirmável depois do fato:
    depende da lista de fundo e dos clipes do momento. O evento legado fica com `None`, o
    placar por voz sai indisponível, e um evento que já traz a voz mantém a gravada.
    """
    return [tuple(ev) if len(ev) > 3 else (ev[0], ev[1], ev[2], None) for ev in events]


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def cmd_gen(small):
    import torch
    try:
        import spacy  # noqa: F401
    except ImportError:
        # kokoro importa misaki.en (spacy) até pra português, e o spacy não instala no Python 3.13 do
        # Colab; o português usa só o espeak, então um módulo vazio basta.
        import types
        sys.modules["spacy"] = types.ModuleType("spacy")
    from kokoro import KPipeline
    from piper import PiperVoice
    torch.set_num_threads(max(1, min(8, os.cpu_count() // (PART[1] if PART else 1))))
    engines = {
        "piper": {v: PiperVoice.load(path("voices", f"pt_BR-{v}-medium.onnx")) for v in PIPER},
        "kokoro": KPipeline(lang_code="p", repo_id="hexgrad/Kokoro-82M", device=device()),
    }
    os.makedirs(path("work"), exist_ok=True)
    kinds = ("pos", "neg", "sent")
    for split, (npos, nneg, nsent) in COUNTS.items():
        if small:
            npos, nneg, nsent = max(npos // 10, 40), max(nneg // 10, 40), max(nsent // 10, 20)
        for kind, texts, n in zip(kinds, (POS_TEXTS, HARD_NEG_TEXTS, sentences(split)), (npos, nneg, nsent)):
            fn = path("work", f"clips_{kind}_{split}.npz")
            if PART:
                if part_n(n, split, PART) == 0:
                    continue  # esta parte não tem cota nenhuma: um npz vazio não tem fala pra salvar
                fn = fn[:-4] + f".p{PART[0]}of{PART[1]}.npz"
            if os.path.exists(fn):
                p("já existe", fn)
                continue
            rng = np.random.default_rng([{"train": 1, "val": 2, "test": 3}[split], kinds.index(kind)] + ([PART[0]] if PART else []))
            t0 = time.time()
            clips, who, said = synth_all(split, texts, n, rng, engines)
            save_clips(fn, clips, who, said)
            p(f"{split} {kind}: {len(clips)} falas, {len(set(who))} falantes, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- augmentation
def colored_noise(n, rng, alpha):
    f = np.fft.rfft(rng.standard_normal(n))
    f /= np.maximum(np.arange(len(f)), 1) ** (alpha / 2)
    x = np.fft.irfft(f, n)
    return x / (np.abs(x).max() + 1e-9)


def reverb(x, rng):
    rt60 = rng.uniform(0.15, 0.7)
    n = int(rt60 * SR)
    ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    ir[0] = 1.0
    ir /= np.sqrt((ir ** 2).sum())
    wet = fftconvolve(x, ir)[: len(x)]
    mix = rng.uniform(0.3, 1.0)
    return (1 - mix) * x + mix * wet


class Backgrounds:
    """Fundo pras falas: silêncio com chiado, ruído colorido (branco, rosa, marrom) ou fala de outra pessoa."""

    def __init__(self, files, rng, max_files=300):
        self.rng = rng
        pick = rng.permutation(len(files))[:max_files]
        self.speech = [read(files[i]) for i in pick]

    def get(self, n):
        r = self.rng.random()
        if r < 0.2:
            return colored_noise(n, self.rng, 0) * 10 ** (self.rng.uniform(-70, -50) / 20), None
        if r < 0.55:
            return colored_noise(n, self.rng, self.rng.choice([0.0, 1.0, 2.0])), self.rng.uniform(0, 20)
        s = self.speech[self.rng.integers(len(self.speech))]
        if len(s) < n:
            s = np.tile(s, n // len(s) + 1)
        i = self.rng.integers(len(s) - n + 1)
        return s[i: i + n].copy(), self.rng.uniform(3, 20)


def augment(word, rng):
    if rng.random() < 0.5:  # tom e velocidade (±8%). A rodada 2 (±15% em 70%) piorou as parecidas: ver RESULTS.md
        f = rng.uniform(0.92, 1.08)
        word = resample_poly(word, 100, int(round(100 * f)))
    if rng.random() < 0.4:
        word = reverb(word, rng)
    return word.astype(np.float32)


def place(word, bg, rng, n=CLIP, end_jitter=0.3):
    """A fala termina perto do fim da janela (o streaming dispara logo depois da palavra)."""
    word = augment(word, rng)
    base, snr = bg.get(n)
    if snr is not None:
        base = base / rms(base) * rms(word) / 10 ** (snr / 20)
    end = n - int(rng.uniform(0, end_jitter) * SR)
    start = end - len(word)
    if start < 0:
        word, start = word[-start:], 0
    out = base.astype(np.float32)
    out[start:end] += word
    return out / (np.abs(out).max() + 1e-9) * rng.uniform(0.05, 0.9)


def noisy(x, rng):
    if rng.random() < 0.3:
        x = x + colored_noise(len(x), rng, rng.choice([0.0, 2.0])) * rms(x) / 10 ** (rng.uniform(5, 20) / 20)
    return x / (np.abs(x).max() + 1e-9) * rng.uniform(0.05, 0.9)


# ---------------------------------------------------------------- feats
def features(ncpu=None):
    import onnxruntime as ort
    from openwakeword.utils import AudioFeatures
    gpu = "CUDAExecutionProvider" in ort.get_available_providers()
    return AudioFeatures(inference_framework="onnx", ncpu=ncpu or os.cpu_count(), device="gpu" if gpu else "cpu")


def windows(F, x, stride):
    e = F._get_embeddings(to_int16(x))
    return [e[j: j + 16] for j in range(0, len(e) - 15, stride)]


def _windows_job(job):
    """Um processo: janelas de 16 quadros de uma lista de arquivos (ou trechos de áudio)."""
    items, seed, stride, pad = job
    F = features(ncpu=1)
    rng = np.random.default_rng(seed)
    out = []
    for it in items:
        x = read(it) if isinstance(it, str) else it
        x = noisy(np.pad(x, (pad, 0)), rng)
        # trechos de até 15 s (a memória do ONNX cresce com a entrada); sobra curta vai junto do anterior
        cuts = list(range(0, len(x), 15 * SR))
        if len(cuts) > 1 and len(x) - cuts[-1] < 3 * SR:
            cuts.pop()
        for a, b in zip(cuts, cuts[1:] + [len(x)]):
            if b - a >= 2 * SR:
                out += windows(F, x[a:b], stride)
    return np.stack(out).astype(np.float16) if out else np.zeros((0, 16, 96), np.float16)


def parallel_windows(items, stride, pad=0, seed=0, per_job=100):
    """O ONNX em lote pequeno usa mal os núcleos: um processo por núcleo, cada um com 1 thread."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(items[i: i + per_job], seed + i, stride, pad) for i in range(0, len(items), per_job)]
    # um processo novo por lote: o ONNX não devolve a memória que cresce com áudio longo
    parts = []
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        for i, part in enumerate(ex.map(_windows_job, jobs)):
            parts.append(part)
            if (i + 1) % 10 == 0:
                p(f"  {i + 1}/{len(jobs)} lotes")
    return np.concatenate(parts)


def cmd_feats(small, only=None):
    """Cada parte fica em work/feat_<parte>.npy (a fala real não depende das falas TTS: roda antes)."""
    train_speech = speech_files("train", small)

    def part(name, fn):
        f = path("work", f"feat_{name}.npy")
        if only and name not in only:
            return
        if not os.path.exists(f):
            t0 = time.time()
            np.save(f, fn().astype(np.float16))
            p(f"feats {name}: {np.load(f, mmap_mode='r').shape} em {time.time() - t0:.0f}s")

    def speech():
        p(f"fala real: {len(train_speech)} arquivos em {WORKERS} processos…")
        return parallel_windows(train_speech, stride=4, seed=10_000)

    def noise():
        rng = np.random.default_rng(8)
        x = np.stack([to_int16(colored_noise(CLIP, rng, rng.choice([0.0, 1.0, 2.0])) * rng.uniform(0.001, 0.5))
                      for _ in range(3000)])
        return features().embed_clips(x, batch_size=512, ncpu=os.cpu_count())

    def placed(kind, reps, seed, end_jitter=0.3):
        def go():
            rng = np.random.default_rng(seed)
            bg = Backgrounds(train_speech, rng)
            clips, _ = load_clips(path("work", f"clips_{kind}_train.npz"))
            xs = np.stack([to_int16(place(c, bg, rng, end_jitter=end_jitter)) for c in clips for _ in range(reps)])
            return features().embed_clips(xs, batch_size=512, ncpu=os.cpu_count())
        return go

    def sent():
        clips, _ = load_clips(path("work", "clips_sent_train.npz"))
        return parallel_windows(clips, stride=2, pad=SR, seed=100)

    part("speech", speech)
    part("noise", noise)
    # receita da rodada 1 (a escolhida). A rodada 2 (end_jitter=0.8, 6 cópias) achou mais (84%), mas com 2 FA/h e
    # 20% das parecidas disparando: ver RESULTS.md
    jit = float(os.environ.get("WW_END_JITTER", 0.3))  # o mesmo atraso na palavra e nas parecidas (rodada 3: 0.8)
    part("pos", placed("pos", 4, 71, end_jitter=jit))
    part("neg", placed("neg", 3, 72, end_jitter=jit))
    part("sent", sent)


# ---------------------------------------------------------------- streams (val/test)
def build_stream(split, small, rng):
    """Fala real do split com as falas TTS do split inseridas em horas conhecidas.

    Devolve também o texto de cada fala, na ordem dos eventos: a voz sozinha não identifica o
    clipe (dois clipes da mesma voz podem trocar de posição), então o texto tem que viajar
    junto com o stream desde a criação.
    """
    files = list(rng.permutation(speech_files(split, small)))
    items = []
    for kind in ("pos", "neg", "sent"):
        fn = path("work", f"clips_{kind}_{split}.npz")
        clips, who = load_clips(fn)
        items += [(kind, c, w, said) for c, w, said in zip(clips, who, load_texts(fn))]
    items = [items[i] for i in rng.permutation(len(items))]
    bg = Backgrounds(files, rng, max_files=100)
    parts, events, texts, t, k = [], [], [], 0, 0
    tail = np.zeros(int(1.2 * SR), np.float32)  # pausa depois da fala (só o chiado)

    def add(seg):  # chiado de microfone e int16 por pedaço: horas de áudio em float32 não cabem 3 vezes
        parts.append(to_int16(seg + colored_noise(len(seg), rng, 1.0) * 10 ** (-55 / 20)))
    for i, f in enumerate(files):
        x = read(f)
        add(x / (np.abs(x).max() + 1e-9) * rng.uniform(0.1, 0.8))
        t += len(x)
        while k < min((i + 1) * len(items) // len(files), len(items)):  # espalha por igual
            kind, w, voice, said = items[k]
            seg = place(w, bg, rng, n=len(w) + int(0.6 * SR), end_jitter=0)  # 0,6 s de fundo + fala
            events.append((kind, (t + len(seg) - 1.1 * len(w)) / SR, (t + len(seg)) / SR, voice))
            texts.append(said)
            add(seg)
            add(tail)
            t += len(seg) + len(tail)
            k += 1
    return np.concatenate(parts), events, texts


def _stream_chunk(job):
    seg, a, s = job
    e = features(ncpu=1)._get_embeddings(seg)
    end = a + 160 * (76 + 8 * np.arange(len(e)))  # fim do áudio de cada quadro
    keep = (end > s) | (a == 0)
    return e[keep], end[keep]


def stream_embeddings(F, x, chunk=120 * SR, warm=4 * SR, phase=160, workers=int(os.environ.get("WW_STREAM_WORKERS", 3))):
    """Embeddings do stream inteiro em pedaços paralelos; devolve (quadros, tempo do fim de cada quadro).

    `phase`: o streaming do openWakeWord (blocos de 80 ms) fica 160 amostras (1 quadro de mel) à
    frente do lote que começa na amostra 0; deslocado assim, o lote bate com ele (mediana 0,02 em
    valores ~13, medido). Sem isso a escolha de limiar na validação veria outra fase que o celular.
    """
    from concurrent.futures import ProcessPoolExecutor
    # NÃO encurtar o pedaço: com 12 s o embedding já sai diferente da passada inteira (medido) e só os
    # 120 s foram conferidos contra o streaming de verdade. A memória do ONNX cresce com a entrada:
    # 6 processos de 120 s estouraram 8 GB, por isso menos processos aqui.
    x = x[phase:]
    jobs = [(x[max(0, s - warm): s + chunk], max(0, s - warm), s) for s in range(0, len(x), chunk)]
    # processo novo por pedaço: o processo que fica vai juntando memória (medido 1,85 GB cada)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        parts = list(ex.map(_stream_chunk, jobs))
    return np.concatenate([e for e, _ in parts]), (np.concatenate([t for _, t in parts]) + phase) / SR


def batch_scores(head, emb, times):
    import torch
    wins = np.lib.stride_tricks.sliding_window_view(emb, (16, 96))[:, 0]
    dev = next(head.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(wins), 50000):
            w = torch.tensor(np.ascontiguousarray(wins[i: i + 50000], dtype=np.float32), device=dev)
            out.append(torch.sigmoid(head(w)).squeeze(1).cpu().numpy())
    return np.concatenate(out), times[15:]


def model_scores(x, onnx_fn):
    """O caminho do celular: `openwakeword.Model` em blocos de 80 ms."""
    from openwakeword.model import Model
    m = Model(wakeword_models=[onnx_fn], inference_framework="onnx")
    key = list(m.models.keys())[0]
    n = len(x) // FRAME
    sc = np.zeros(n, np.float32)
    for i in range(n):
        sc[i] = m.predict(x[i * FRAME: (i + 1) * FRAME])[key]
    return sc, (np.arange(n) + 1) * FRAME / SR


def _model_job(job):
    x, onnx_fn, skip = job
    return model_scores(x, onnx_fn)[0][skip:]


def model_scores_par(x, onnx_fn, seg=1800 * SR, warm=12 * SR, workers=WORKERS):
    """model_scores em pedaços paralelos; cada um começa `warm` antes (os buffers do Model guardam ~10 s)."""
    from concurrent.futures import ProcessPoolExecutor
    assert seg % FRAME == 0 and warm % FRAME == 0
    jobs = [(x[max(0, s - warm): s + seg], onnx_fn, (s - max(0, s - warm)) // FRAME) for s in range(0, len(x), seg)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        sc = np.concatenate(list(ex.map(_model_job, jobs)))
    return sc, (np.arange(len(sc)) + 1) * FRAME / SR


def triggers(sc, times, thr, refractory=1.0, patience=1):
    """Disparo = `patience` quadros seguidos (80 ms cada) com nota ≥ limiar; depois, 1 s surdo."""
    above = sc >= thr
    if patience > 1:
        run = np.convolve(above.astype(int), np.ones(patience, int))[: len(above)]
        above = run >= patience
    out, last = [], -1e9
    for i in np.where(above)[0]:
        if times[i] - last >= refractory:
            out.append(times[i])
            last = times[i]
    return np.array(out)


def fa_ci(alarms, hours):
    """Intervalo exato de Poisson a 95% para alarmes por hora."""
    if hours <= 0:
        raise ValueError(f"exposição de escuta não positiva ({hours} h): não há taxa de alarme")
    lo = chi2.ppf(0.025, 2 * alarms) / (2 * hours) if alarms > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * (alarms + 1)) / (2 * hours)
    return float(lo), float(hi)


def wilson(hits, n, z=1.959964):
    """Intervalo de Wilson a 95% para a proporção hits/n; sem amostras, [0, 1]."""
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(mid - half), float(mid + half)


def score_stream(sc, times, events, dur_h, thr, tol=1.0, patience=1):
    trig = triggers(sc, times, thr, patience=patience)
    used = np.zeros(len(trig), bool)
    hit = {"pos": 0, "neg": 0, "sent": 0}
    tot = {"pos": 0, "neg": 0, "sent": 0}
    by_voice = {}
    sem_voz = 0  # positivos de voz não confirmada: o recorte por voz não sai do agregado
    fa_sent = 0  # disparos dentro de frases comuns: todos são alarme falso
    for kind, a, b, voice in events:
        tot[kind] += 1
        m = (trig >= a) & (trig <= b + tol)
        if kind == "pos":
            if voice is None:
                sem_voz += 1
            else:
                v = by_voice.setdefault(voice, {"n": 0, "hits": 0})
                v["n"] += 1
                if m.any():
                    v["hits"] += 1
        if m.any():
            hit[kind] += 1
        if kind == "sent":
            fa_sent += int(m.sum())
        used |= m
    fa = int((~used).sum())
    # o tempo dentro das janelas da palavra/parecidas não é hora de escuta: ali um disparo nunca vira alarme falso
    listen_h = dur_h - sum(e - s + tol for k, s, e, _ in events if k != "sent") / 3600
    rec_lo, rec_hi = wilson(hit["pos"], tot["pos"]) if tot["pos"] else (0.0, 1.0)
    fa_lo, fa_hi = fa_ci(fa + fa_sent, listen_h)
    per_voice = {}
    for voice, v in by_voice.items():
        lo, hi = wilson(v["hits"], v["n"])
        per_voice[voice] = {"n": v["n"], "hits": v["hits"], "recall": v["hits"] / v["n"], "lo": lo, "hi": hi}
    indisponivel = None
    if sem_voz:
        # Um cache v1 não guarda a voz, e a ordem dos eventos não tem como ser confirmada: um
        # mapa parcial atribuiria à voz errada. O agregado continua; o recorte por voz, não.
        indisponivel = f"voz não confirmada em {sem_voz} de {tot['pos']} positivos (cache v1)"
        per_voice = None
    return {"thr": thr, "patience": patience, "recall": hit["pos"] / max(tot["pos"], 1),
            "recall_lo": rec_lo, "recall_hi": rec_hi, "recall_by_voice": per_voice,
            "recall_by_voice_unavailable": indisponivel,
            "worst_voice": min(per_voice, key=lambda v: per_voice[v]["recall"]) if per_voice else None,
            "fa_per_h": (fa + fa_sent) / listen_h, "fa_per_h_lo": fa_lo, "fa_per_h_hi": fa_hi,
            "listen_h": listen_h,
            "fa_real_speech": fa, "fa_tts_sentences": fa_sent, "hard_neg_fired": hit["neg"] / max(tot["neg"], 1),
            "n_pos": tot["pos"], "n_hard_neg": tot["neg"], "n_sent": tot["sent"], "hours": dur_h}


THRS = [round(t, 2) for t in np.arange(0.3, 0.96, 0.05)] + [0.97, 0.98, 0.99, 0.995]


def streams(small, splits=("val", "test"), with_x=False):
    out = {}
    for split in splits:
        fn = path("work", f"stream_{split}.npz")
        if not os.path.exists(fn):
            x, events, texts = build_stream(split, small, np.random.default_rng({"val": 11, "test": 13}[split]))
            emb, times = stream_embeddings(None, x)
            # texts corre em paralelo aos eventos: o diag só mostra o texto de uma parecida
            # quando ele veio no próprio stream. Um leitor que não o conhece o ignora.
            np.savez(fn, x=x, emb=emb.astype(np.float16), times=times, events=json.dumps(events),
                     texts=json.dumps(texts), hours=len(x) / SR / 3600)
            p(f"stream {split}: {len(x) / SR / 3600:.2f} h, {len(events)} falas")
            del x
        d = np.load(fn)
        # cache v1: sem voz. A ordem dos eventos não é confirmável (depende da lista de fundo e
        # dos clipes do momento), então o evento legado fica sem voz e o placar por voz,
        # indisponível; o agregado sai como na base.
        events = normalize_events(json.loads(str(d["events"])))
        out[split] = {"x": d["x"] if with_x else None, "emb": d["emb"].astype(np.float32), "times": d["times"],
                      "events": events, "hours": float(d["hours"])}
    return out


# ---------------------------------------------------------------- train
def build_head():
    import torch.nn as nn
    h = 128
    return nn.Sequential(nn.Flatten(), nn.Linear(16 * 96, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, 1))


def pick(curve, max_fa=0.5, max_hard=0.10):
    ok = [r for r in curve if r["fa_per_h"] <= max_fa and r["hard_neg_fired"] <= max_hard]
    return max(ok, key=lambda r: (r["recall"], -r["thr"])) if ok else None


def cmd_train(small):
    import torch
    torch.manual_seed(0)
    dev = device()
    st = streams(small, ("val",))["val"]  # antes das features: o stream é o pico de memória
    # fp16 como está no disco (metade da memória); cada lote vira float32 na hora
    T = {k: torch.from_numpy(np.load(path("work", f"feat_{k}.npy"))).to(dev) for k in ("pos", "neg", "sent", "speech", "noise")}
    p("treino:", {k: len(v) for k, v in T.items()})
    net = build_head().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    bce = torch.nn.BCEWithLogitsLoss()
    steps = 1500 if small else 20000
    mix = {"neg": 256, "sent": 128, "speech": 576, "noise": 64}
    best = None
    for s in range(steps):
        net.train()
        xp = T["pos"][torch.randint(len(T["pos"]), (256,), device=dev)].float()
        xp = xp + 0.05 * torch.randn_like(xp)
        xn = torch.cat([T[k][torch.randint(len(T[k]), (n,), device=dev)] for k, n in mix.items()]).float()
        w_neg = 1 + 19 * min(1.0, s / (0.5 * steps))  # pesa mais o alarme falso com o tempo
        lp = bce(net(xp).squeeze(1), torch.ones(len(xp), device=dev))
        ln = bce(net(xn).squeeze(1), torch.zeros(len(xn), device=dev))
        loss = lp + w_neg * ln
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (s + 1) % (250 if small else 2000) == 0:
            net.eval()
            r = pick(curves(net, st))
            msg = (f"recall {r['recall'] * 100:.1f}% @ {r['thr']} pac {r['patience']} ({r['fa_per_h']:.2f} FA/h)"
                   if r else "nenhum limiar passa")
            p(f"passo {s + 1}: pos {lp.item():.4f} neg {ln.item():.4f} | val: {msg}")
            if r and (best is None or r["recall"] > best[0]["recall"]):
                best = (r, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, s + 1)
    if best is None:
        p("NENHUM ponto passou na validação; salvo o último")
        best = (None, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, steps)
    os.makedirs(path("out"), exist_ok=True)
    net.load_state_dict(best[1])
    torch.save(best[1], path("out", "head.pt"))
    json.dump({"val": best[0], "step": best[2]}, open(path("out", "val_pick.json"), "w"), indent=1)
    model = torch.nn.Sequential(net.cpu(), torch.nn.Sigmoid()).eval()
    onnx_fn = path("out", f"{NAME}.onnx")
    torch.onnx.export(model, torch.zeros(1, 16, 96), onnx_fn, input_names=["input"], output_names=["score"],
                      dynamic_axes={"input": {0: "batch"}, "score": {0: "batch"}}, opset_version=17, dynamo=False)
    p(f"salvo {onnx_fn} ({os.path.getsize(onnx_fn)} bytes), passo {best[2]}, val {best[0]}")


# ---------------------------------------------------------------- eval
PATIENCES = (1, 2, 3, 4)


def curves(net, st):
    sc, times = batch_scores(net, st["emb"], st["times"])
    return [score_stream(sc, times, st["events"], st["hours"], t, patience=k) for k in PATIENCES for t in THRS]


def recall_at_fa(curve):
    """O melhor ponto da curva com FA/h ≤ 0,5 e com FA/h ≤ 1,0."""
    out = {}
    for lim in (0.5, 1.0):
        ok = [r for r in curve if r["fa_per_h"] <= lim]
        out[f"fa<={lim}"] = max(ok, key=lambda r: (r["recall"], -r["thr"])) if ok else None
    return out


def cmd_eval(small):
    import torch
    onnx_fn = path("out", f"{NAME}.onnx")
    st = streams(small, with_x=True)
    net = build_head()
    net.load_state_dict(torch.load(path("out", "head.pt")))
    net.eval()
    val = curves(net, st["val"])
    best = pick(val)  # limiar + paciência escolhidos SÓ na validação
    thr, pat = (best["thr"], best["patience"]) if best else (0.99, max(PATIENCES))
    test = curves(net, st["test"])
    t = st["test"]
    p(f"teste: {t['hours']:.2f} h; streaming de verdade (openwakeword.Model, 80 ms)…")
    t0 = time.time()
    msc, mtimes = model_scores_par(t["x"], onnx_fn)
    official = score_stream(msc, mtimes, t["events"], t["hours"], thr, patience=pat)
    p(f"streaming: {time.time() - t0:.0f}s")
    report = {"threshold_from_val": thr, "patience_from_val": pat, "val_at_pick": best,
              "recall_at_fa": {"val": recall_at_fa(val), "test": recall_at_fa(test)},
              "test_streaming_official": official, "val_curves": val, "test_curves_batch": test}
    json.dump(report, open(path("out", "report.json"), "w"), indent=1)
    for name, cv in (("validação", val), ("teste (lote)", test)):
        print(f"\n{name}: paciência limiar  recall  FA/h  parecidas")
        for r in cv:
            if r["thr"] in (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995):
                print(f"  {r['patience']}  {r['thr']:.3f}   {r['recall'] * 100:5.1f}%  {r['fa_per_h']:6.2f}  {r['hard_neg_fired'] * 100:5.1f}%")
    o = official
    print(f"\nOFICIAL (streaming, limiar {thr} + paciência {pat} escolhidos na validação): recall {o['recall'] * 100:.1f}% "
          f"({o['n_pos']} falas) · {o['fa_per_h']:.2f} FA/h em {o['hours']:.2f} h "
          f"(fala real {o['fa_real_speech']}, frases TTS {o['fa_tts_sentences']}) · "
          f"dispara em {o['hard_neg_fired'] * 100:.1f}% das parecidas")


# ---------------------------------------------------------------- real recordings
def cmd_real(folder):
    onnx_fn = path("out", f"{NAME}.onnx")
    rep = json.load(open(path("out", "report.json")))
    thr, pat = rep["threshold_from_val"], rep.get("patience_from_val", 1)
    for f in sorted(glob.glob(os.path.join(folder, "*"))):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                             capture_output=True).stdout
        x = np.frombuffer(raw, np.int16)
        if len(x) == 0:
            continue
        x = np.concatenate([np.zeros(SR, np.int16), x, np.zeros(2 * SR, np.int16)])
        sc, times = model_scores(x, onnx_fn)
        print(f"{os.path.basename(f)}: {len(triggers(sc, times, thr, patience=pat))} disparos (nota máx {sc.max():.2f}, {len(x) / SR:.0f}s)")


# ---------------------------------------------------------------- stamp
def check_stamp(word, small, stamp=None):
    """Registra em `work/stamp.json` qual palavra e qual `--small` fizeram este work/.

    Vários `gen --part` chamam isto ao mesmo tempo: a gravação é atômica (temp + os.replace),
    então quem lê nunca vê o arquivo pela metade. Mesma palavra e mesmo `--small` não
    reescrevem; outra palavra ou outro `--small` param a etapa.
    """
    stamp = stamp or path("work", "stamp.json")
    now = {"word": word, "small": small}
    if os.path.exists(stamp):
        with open(stamp, encoding="utf-8") as f:
            if json.load(f) != now:
                sys.exit(f"work/ é de outra palavra ou de outro --small ({stamp}). Apague work/ e out/ e rode de novo.")
        return
    os.makedirs(os.path.dirname(os.path.abspath(stamp)), exist_ok=True)
    tmp = f"{stamp}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(now, f, ensure_ascii=False)
    os.replace(tmp, stamp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "gen", "feats", "train", "eval", "all", "real"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--part", help="i/n: este processo do gen faz só os falantes i, i+n, i+2n… (grava clips_*.p<i>of<n>.npz)")
    ap.add_argument("--only", help="feats: só estas partes (ex.: speech,noise)")
    a = ap.parse_args()
    if a.part:
        PART = tuple(int(v) for v in a.part.split("/"))
    if a.cmd == "real":
        cmd_real(a.arg)
        sys.exit(0)
    # work/ e out/ guardam o que já foi feito e as etapas pulam o que existe: outra palavra (ou --small)
    # por cima treinaria com as falas velhas sem avisar.
    check_stamp(WORD, a.small)
    for c in (["data", "gen", "feats", "train", "eval"] if a.cmd == "all" else [a.cmd]):
        p("==", c)
        if c == "feats":
            cmd_feats(a.small, a.only.split(",") if a.only else None)
            continue
        {"data": cmd_data, "gen": cmd_gen, "train": cmd_train, "eval": cmd_eval}[c](a.small)
