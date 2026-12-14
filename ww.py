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
import bisect
import collections
import csv
import errno
import glob
import hashlib
import http.client
import itertools
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tarfile
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
import zlib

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
DEV_ONLY = False  # --dev-only: sem caminho de teste (T22)
# cada processo do ONNX segura ~1,2 GB (arena): mais processos pedem mais memória
WORKERS = min(os.cpu_count(), 6)

URLS = {
    "voices": "https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/{v}/medium/pt_BR-{v}-medium.{ext}",
    "base": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/{f}",
    "fleurs": "https://huggingface.co/datasets/google/fleurs/resolve/main/data/pt_br/{f}",
    "mls": "https://dl.fbaipublicfiles.com/mls/mls_portuguese_opus.tar.gz",
    # Só os hosts que responderam com o tamanho certo (HEAD, 2026-12-03): o `us.openslr.org` saiu.
    "musan": ["https://openslr.org/resources/17/musan.tar.gz", "https://openslr.elda.org/resources/17/musan.tar.gz", "https://openslr.trmal.net/resources/17/musan.tar.gz"],
    "libri": ["https://openslr.elda.org/resources/12/dev-clean.tar.gz", "https://www.openslr.org/resources/12/dev-clean.tar.gz",
              "https://openslr.trmal.net/resources/12/dev-clean.tar.gz"],
    "cv": "https://mozilladatacollective.com/api/datasets/cmruxo9ew00d3md07veethj6k/download",
}
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".opus")
# Pisos dos negativos base, em horas, depois de todos os filtros e sem TTS (protocolo v2).
FLOORS = {"val": 12.0, "test": 24.0}
SMALL_FLOORS = {"val": 0.4, "test": 0.8}
READER_CAP_H = 4.0  # um leitor dá no máximo 4 h a um split
SMALL_PART_H = 0.1  # cada parte do small é limitada a 0,1 h
SMALL_SHARD_H = 0.1
SHARD_H = 8.5
MUSAN_SLICE_H = 2.0

# Common Voice pt-BR + clonagem (T26)
CV_SHA256 = "4665cae7b4b48349b39d2ee4b403ad774022e2437ca27f492833fade994495cd"
CHATTERBOX_REPO = "ResembleAI/chatterbox"
CHATTERBOX_REV = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
CLONE_SEED = 1203
CLONE_SPEAKERS = {"train": 50, "val": 5, "test": 10}
SMALL_CLONE_SPEAKERS = {"train": 5, "val": 1, "test": 0}
CLONE_CLIPS = {"train": (80, 80), "val": (120, 0), "test": (120, 0)}
SMALL_CLONE_CLIPS = {"train": (8, 8), "val": (12, 0), "test": (0, 0)}
EXTRA_MAX_H = 28.0  # teto do stream suplementar (F-b)
EXTRA_CLONE_BG_H = 2.0
EXTRA_CLONE_SEEDS = {"val": 111, "test": 113, "fixture": 117}
EXTRA_CV_SEEDS = {"val": 211, "test": 213, "fixture": 217}
CV_FAILED_FILE = ".cv_failed"
_UNSET = object()


def clone_enabled():
    return os.environ.get("WW_CLONE") == "1"


def cv_enabled():
    return os.environ.get("WW_CV") == "1" or clone_enabled()


def cv_failed():
    return os.environ.get("WW_CV_FAILED") == "1" or os.path.exists(path("work", CV_FAILED_FILE))


def p(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def path(*a):
    return os.path.join(ROOT, *a)


def to_int16(x):
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def trim(x, thr=0.01, pad=int(0.05 * SR)):
    if len(x) == 0:
        return x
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


DL_TRIES = 3  # tentativas por espelho; cada retomada parte do .part
_NET = (OSError, http.client.HTTPException, EOFError, zlib.error, tarfile.TarError)


def _sha256(fn):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _open_at(url, have, recorded, urlopen):
    """Abre a resposta já na posição certa: retoma em `have` só se for o mesmo arquivo, senão do byte 0."""
    hdr = {"Range": f"bytes={have}-"} if have and recorded else {}
    r = urlopen(urllib.request.Request(url, headers=hdr), timeout=60)
    if getattr(r, "status", 200) == 206:
        m = re.fullmatch(r"bytes (\d+)-\d+/(\d+)", r.headers.get("Content-Range", ""))
        if m and int(m[1]) == have and int(m[2]) == recorded:
            return r, recorded, have
        r.close()  # outro tamanho: não se junta com bytes de outro arquivo
        r = urlopen(urllib.request.Request(url), timeout=60)
    n = r.headers.get("Content-Length")
    if n is None:
        raise OSError(f"{url}: sem Content-Length")
    return r, int(n), 0  # 200: o servidor ignorou o Range e mandou tudo


def download(url, dest, urlopen=None, every=60):
    """Baixa `url` para `dest` pelo `dest.part`, retomando com Range. Devolve `(bytes, sha256)`.

    O tamanho total fica em `dest.part.len`; o parcial só é retomado se o servidor disser o mesmo
    total. No fim o tamanho tem que ser o do Content-Length, senão levanta `OSError` e o parcial
    fica para a próxima tentativa. Imprime o progresso a cada `every` segundos.
    """
    urlopen = urlopen or urllib.request.urlopen
    name = os.path.basename(dest)
    part, meta = dest + ".part", dest + ".part.len"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    recorded = int(open(meta).read() or 0) if os.path.exists(meta) else 0
    if have > recorded:
        have = recorded = 0  # parcial sem tamanho gravado, ou maior que ele: recomeça
    total = recorded
    if not recorded or have < recorded:
        r, total, start = _open_at(url, have, recorded, urlopen)
        with r, open(part, "ab" if start else "wb") as f:
            with open(meta, "w") as m:
                m.write(str(total))
            got = last_got = start
            last = time.monotonic()
            for chunk in iter(lambda: r.read(1 << 20), b""):
                f.write(chunk)
                got += len(chunk)
                now = time.monotonic()
                if now - last >= every:
                    p(f"dl {name} {got / 1e9:.2f}/{total / 1e9:.2f} GB "
                      f"{(got - last_got) / 1e6 / max(now - last, 1e-9):.1f} MB/s")
                    last, last_got = now, got
    size = os.path.getsize(part)
    if size != total:
        raise OSError(f"{name}: {size} de {total} bytes")
    sha = _sha256(part)
    p(f"sha256 {name} {sha} {size}")
    os.replace(part, dest)
    os.remove(meta)
    return size, sha


def _extract(arc, dest, keep, every=60):
    """Extrai o que `keep` guarda. Imprime `x <nome> <arquivos> files <GB> GB` a cada `every` s.

    O relógio é conferido a cada membro lido, guardado ou não: o MUSAN lê horas de fala sem extrair
    nada, e é nessa parte que o log não pode ficar mudo. GB = bytes já lidos do tar (sem o gzip).
    """
    name = os.path.basename(arc)
    p(f"x {name} start")
    n, last = 0, time.monotonic()
    with tarfile.open(arc, "r:gz") as t:
        for m in t:
            if m.isfile() and keep(m.name):
                t.extract(m, dest, filter="data")
                n += 1
            now = time.monotonic()
            if now - last >= every:
                p(f"x {name} {n} files {t.offset / 1e9:.2f} GB")
                last = now


def _disco_cheio(e, arc):
    """Disco cheio não é erro de rede: outro espelho ou outra tentativa só gasta mais disco e rede."""
    if getattr(e, "errno", None) == errno.ENOSPC:
        raise SystemExit(f"BLOQUEIO: disco cheio em {os.path.dirname(arc)}; o arquivo baixado fica "
                         "para a próxima execução")


def untar_stream(urls, dest, keep=lambda name: True, name=None, urlopen=None, required=True):
    """Baixa o arquivo (com retomada), extrai o que `keep` guarda e apaga o arquivo.

    Cada espelho tem `DL_TRIES` tentativas, e cada tentativa retoma do parcial. Devolve a linha do
    marcador `url bytes sha256`. Sem espelho que sirva: `SystemExit` com as URLs, ou `None` se
    `required` é falso.
    """
    urls = [urls] if isinstance(urls, str) else list(urls)
    name = name or os.path.basename(urls[0])
    arc = os.path.join(os.path.dirname(dest), "_dl", name)
    for url in urls:
        for i in range(DL_TRIES):
            try:
                if os.path.exists(arc):  # a extração anterior morreu: o arquivo já está inteiro
                    n, sha = os.path.getsize(arc), _sha256(arc)
                    p(f"sha256 {name} {sha} {n}")
                else:
                    n, sha = download(url, arc, urlopen)
                break
            except _NET as e:
                _disco_cheio(e, arc)
                p("download falhou", url, repr(e))
                if i < DL_TRIES - 1:
                    time.sleep(min(60, 10 * (i + 1)))  # queda curta de rede não gasta todas as tentativas no mesmo segundo
        else:
            continue
        try:
            _extract(arc, dest, keep)
        except _NET as e:
            _disco_cheio(e, arc)
            p("extração falhou", url, repr(e))
            os.remove(arc)  # um arquivo inteiro e estragado não melhora na segunda leitura
            continue
        os.remove(arc)
        return f"{url} {n} {sha}"
    if required:
        raise SystemExit("download falhou em todos os espelhos: " + " ".join(urls))
    p("sem espelho para", name, urls)


def file_seconds(fn):
    """Duração real do arquivo, em segundos (os pisos contam o áudio depois dos filtros)."""
    info = sf.info(fn)
    return float(info.frames) / info.samplerate


def files_hours(files):
    return sum(file_seconds(f) for f in files) / 3600


def take_whole(files, cap_h):
    """Arquivos inteiros, na ordem dada, até o teto em horas.

    O último arquivo é explícito: se ele levaria o total acima do teto, ele **não** entra, e os
    arquivos seguintes também não. Assim um leitor dá no máximo 4,0 h ao split (ou 0,1 h no
    small) e o que sobra daquele leitor não é usado em lugar nenhum.
    """
    chosen, total = [], 0.0
    for f in files:
        s = file_seconds(f) / 3600
        if total + s > cap_h + 1e-12:
            break
        chosen.append(f)
        total += s
    return chosen, total


def _has_word(text):
    """A palavra no transcrito, com as duas formas Unicode reduzidas a NFC antes de comparar.

    O mesmo acento pode vir composto ("ã") ou decomposto ("a" + til), e sem fixar a forma o
    áudio com a palavra passaria pelo filtro.
    """
    return unicodedata.normalize("NFC", SPOKEN) in unicodedata.normalize("NFC", (text or "").lower())


def _fleurs_texts(sub):
    """O transcrito de cada wav, pelo nome do arquivo no tsv do split."""
    out = {}
    fn = path("data", "fleurs", f"{sub}.tsv")
    if not os.path.exists(fn):
        return out
    with open(fn, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = next((p for p in parts if p.lower().endswith(".wav")), None) or parts[0] + ".wav"
            out[os.path.basename(name)] = parts[2]
    return out


def _fleurs_files(sub):
    """Wavs do FLEURS cujo transcrito não tem a palavra (o áudio de dev não é usado na v2)."""
    texts = _fleurs_texts(sub)
    fs = glob.glob(path("data", "fleurs", sub, "*.wav"))
    return sorted(f for f in fs if not _has_word(texts.get(os.path.basename(f), "")))


def fleurs_speakers(sub):
    """Quantos falantes o tsv do FLEURS carrega, ou None quando ele não traz a coluna.

    O tsv não tem cabeçalho; pelo formato do FLEURS a última coluna é o id do falante. Só
    contamos quando todas as linhas têm essa coluna numérica e há mais de um id: na dúvida,
    `None` (a fonte "sem ids de falante").
    """
    fn = path("data", "fleurs", f"{sub}.tsv")
    if not os.path.exists(fn):
        return None
    ids = set()
    with open(fn, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8 or not parts[-1].strip().isdigit():
                return None
            ids.add(parts[-1].strip())
    return len(ids) if len(ids) > 1 else None


def _mls_texts(sub):
    """transcripts.txt do MLS: chaves por caminho, nome e stem, porque o formato varia.

    Sem o transcrito nenhum arquivo do split é lido: um áudio sem transcrito não tem como ser
    conferido contra a palavra, então `_mls_files` o descarta.
    """
    out = {}
    for fn in glob.glob(path("data", "mls", "*", sub, "transcripts.txt")):
        with open(fn, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                key = parts[0].strip().replace("\\", "/")
                text = "\t".join(parts[1:]).strip()
                for name in (key, os.path.basename(key), os.path.splitext(os.path.basename(key))[0]):
                    out.setdefault(name, text)
    return out


def _transcript_usable(fn):
    """Um `transcripts.txt` serve se tem ao menos uma linha `chave<TAB>texto` preenchida.

    Um arquivo vazio, resto de um download cortado, existe no disco mas não transcreve nada:
    não conta como transcrito, nem para o filtro da palavra nem para a recuperação.
    """
    try:
        with open(fn, encoding="utf-8", errors="replace") as f:
            for line in f:
                key, _, text = line.rstrip("\n").partition("\t")
                if key.strip() and text.strip():
                    return True
    except OSError:
        pass
    return False


def _mls_has_transcripts(sub):
    return any(_transcript_usable(fn) for fn in glob.glob(path("data", "mls", "*", sub, "transcripts.txt")))


def _mls_texts_missing():
    """Os splits do MLS cujo áudio está no disco e que ficaram sem transcrito utilizável."""
    missing = []
    for sub in ("train", "dev", "test"):
        audio = []
        for ext in ("*.opus", "*.wav"):
            audio += glob.glob(path("data", "mls", "*", sub, "audio", "*", "*", ext))
        if audio and not _mls_has_transcripts(sub):
            missing.append(sub)
    return missing


def ensure_mls_transcripts(urlopen=None):
    """Recupera do .tar.gz do MLS os `transcripts.txt` que a extração da v1 não guardou.

    A v1 extraía só o `.opus`, então a árvore pode ter o áudio e nenhum transcrito; sem eles o
    áudio não pode ser filtrado e o split ficaria sem a fonte. Cada transcrito é gravado num
    temporário, conferido (o tamanho do membro e ao menos uma linha preenchida) e só então
    trocado por `os.replace`: um download cortado não deixa arquivo vazio nem meio escrito. Se a
    recuperação falhar e ainda faltar transcrito utilizável, para com BLOQUEIO: melhor não
    rodar do que rodar sem o filtro.
    """
    missing = _mls_texts_missing()
    if not missing:
        return []
    urlopen = urlopen or urllib.request.urlopen
    st = time.time()
    try:
        with urlopen(URLS["mls"], timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
            for m in t:
                if not m.isfile() or os.path.basename(m.name) != "transcripts.txt":
                    continue
                # O membro é `<raiz>/<split>/transcripts.txt`; o caminho relativo é o do membro,
                # como o `untar_stream` o extrairia, para ficar ao lado do áudio já extraído.
                parts = os.path.normpath(m.name).replace("\\", "/").split("/")
                if len(parts) < 3 or parts[-2] not in ("train", "dev", "test"):
                    continue
                if parts[0] in ("", ".", "..") or os.path.isabs(m.name):
                    continue
                dst = path("data", "mls", *parts)
                f = t.extractfile(m)
                if f is None:
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                tmp = f"{dst}.tmp{os.getpid()}"
                try:
                    with open(tmp, "wb") as out:
                        n = 0
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            out.write(chunk)
                            n += len(chunk)
                    if n == m.size and _transcript_usable(tmp):
                        os.replace(tmp, dst)
                finally:
                    if os.path.exists(tmp):
                        os.remove(tmp)
    except (OSError, EOFError, zlib.error, tarfile.TarError) as e:
        p("transcritos do MLS: falhou", e)
    found = [s for s in missing if _mls_has_transcripts(s)]
    if len(found) < len(missing):
        raise SystemExit(f"BLOQUEIO: o áudio do MLS está em {missing} sem transcripts.txt e não deu "
                         f"para recuperar (recuperados: {found or 'nenhum'})")
    p(f"transcritos do MLS recuperados do arquivo: {found} em {time.time() - st:.0f}s")
    return found


def _mls_text(fn, texts):
    stem = os.path.splitext(os.path.basename(fn))[0]
    parts = os.path.normpath(fn).replace("\\", "/").split("/")
    cands = [stem]
    if "audio" in parts:
        i = parts.index("audio")
        tail = parts[i + 1:]
        if len(tail) >= 2:
            tail_stem = os.path.splitext(tail[-1])[0]
            cands += ["/".join(tail[:-1] + [tail_stem]), "_".join(tail[:-1] + [tail_stem])]
    for c in cands:
        if c in texts:
            return texts[c]
    return ""


def _mls_files(sub):
    """Opus (e os wav dos testes) do MLS cujo transcrito não tem a palavra.

    Áudio sem transcrito fica de fora: sem ele não há como saber se a palavra está no arquivo.
    """
    texts = _mls_texts(sub)
    fs = []
    for ext in ("*.opus", "*.wav"):
        fs += glob.glob(path("data", "mls", "*", sub, "audio", "*", "*", ext))
    return sorted(f for f in fs if _mls_text(f, texts) and not _has_word(_mls_text(f, texts)))


def _reader_of(fn):
    parts = os.path.normpath(fn).replace("\\", "/").split("/")
    if "audio" in parts:
        i = parts.index("audio")
        if i + 1 < len(parts):
            return parts[i + 1]
    return None


def _reader_files(rid, sub="train"):
    texts = _mls_texts(sub)
    fs = []
    for ext in ("*.opus", "*.wav"):
        fs += glob.glob(path("data", "mls", "*", sub, "audio", str(rid), "*", ext))
    return sorted(f for f in fs if _mls_text(f, texts) and not _has_word(_mls_text(f, texts)))


def _libri_files():
    return sorted(glob.glob(path("data", "libri", "LibriSpeech", "dev-clean", "*", "*", "*.flac")))


def source_of_path(fn):
    """A fonte de um arquivo de fala real (o placar por fonte e o log do `feats` usam isto)."""
    pth = os.path.normpath(fn).replace("\\", "/").lower()
    for key, name in (("fleurs", "fleurs"), ("mls", "mls"), ("musan", "musan"), ("libri", "libri"), ("cv", "common_voice")):
        if f"/{key}/" in pth:
            return name
    return "real"


def _reader_ids():
    """Os leitores do MLS-train, como inteiros ordenados (o protocolo ordena assim)."""
    ids = set()
    for f in _mls_files("train"):
        rid = _reader_of(f)
        if rid is not None:
            ids.add(rid)
    try:
        return sorted(ids, key=int)
    except ValueError:
        return sorted(ids)


# ---------------------------------------------------------------- MUSAN
def _musan_dirs():
    music = sorted(glob.glob(path("data", "musan", "**", "music"), recursive=True))
    noise = sorted(glob.glob(path("data", "musan", "**", "noise"), recursive=True))
    return (music[0] if music else None), (noise[0] if noise else None)


def _audio_ext(name):
    """A extensão de áudio do nome (uma de `AUDIO_EXT`, sem caixa), ou "" quando não é áudio."""
    return next((e for e in AUDIO_EXT if name.lower().endswith(e)), "")


def _audio_in(d):
    if not d:
        return []
    out = []
    for base, _, names in os.walk(d):
        out += [os.path.join(base, n) for n in names if _audio_ext(n)]
    return sorted(out)


def _is_note(base):
    """Nome de uma nota do arquivo (`LICENSE`, `LICENSE.txt`, `README`…), com ou sem extensão."""
    stem, ext = os.path.splitext(base.lower())
    return stem.startswith(("license", "licence", "copying", "readme", "notes")) and ext in ("", ".txt", ".md")


def musan_member(name):
    """O que a extração do MUSAN guarda: música, ruído e as notas de licença da música e do ruído.

    A pasta `speech` fica fora, com as notas dela: a fala do MUSAN não é negativo de fala real, e
    misturá-la mudaria o que os pisos medem. Cada subdiretório de música e de ruído tem o seu
    `LICENSE` (sem extensão), e o arquivo tem notas na raiz; todas ficam.
    """
    parts = [p for p in name.lower().replace("\\", "/").split("/") if p]
    if not parts or "speech" in parts:
        return False
    base = parts[-1]
    inside = any(p in ("music", "noise") for p in parts[:-1])
    if _is_note(base):
        return inside or len(parts) <= 2
    return inside and base.endswith(AUDIO_EXT + (".txt", ".md5"))


def _musan_notes():
    """As notas de licença que vêm no próprio arquivo do MUSAN (a pasta `speech` não conta)."""
    root = path("data", "musan")
    out = []
    for base, _, names in os.walk(root):
        if "speech" in os.path.relpath(base, root).lower().replace("\\", "/").split("/"):
            continue
        out += [os.path.join(base, n) for n in names if _is_note(n)]
    return sorted(out)


def _musan_license_key(text):
    """A licença reduzida a um identificador canônico: `cc by nc`, `cc0`, `public domain`…

    O texto do arquivo vem com hífen, sem hífen, com caixa trocada e com versão
    (`CC BY-NC 4.0`, `cc by nc`, `CC-BY-NC-SA`). Comparar o texto cru deixaria passar
    `CC BY NC` (com espaço) e `CC BY ND` (sem tocar em NC). Tudo vira minúsculas, sem
    pontuação, com `cc by` junto e os sufixos juntos na ordem canônica.
    """
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = t.replace("&", " and ")
    t = re.sub(r"[^a-z0-9]+", " ", t).strip()
    # "creative commons" e "atribuição" são o mesmo que "cc"; a versão e o "internacional"
    # não mudam a licença.
    t = re.sub(r"\bcreative\s+commons\b", "cc", t)
    t = re.sub(r"\bcc\s+0\b|\bcc\s+zero\b", "cc0", t)  # `cc-0` e `cc 0` antes de tirar o número
    t = re.sub(r"\bcc\s+by\b", "ccby", t)
    t = re.sub(r"\bnon\s+commercial\b|\bnoncommercial\b", "nc", t)
    t = re.sub(r"\bno\s+derivatives?\b|\bno\s+derivative\b", "nd", t)
    t = re.sub(r"\bshare\s+alike\b", "sa", t)
    t = re.sub(r"\b(?:v|version)?\s*\d+(?:\.\d+)*\b", " ", t)
    t = re.sub(r"\binternational\b|\bintl\b|\bgeneric\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


# As quatro liberdades do CC, na ordem em que o identificador canônico as escreve.
_CC_ORDER = ("by", "nc", "nd", "sa")


def _musan_license_id(text):
    """O identificador canônico da licença, ou None quando o texto não é uma licença conhecida."""
    key = _musan_license_key(text)
    if not key:
        return None
    if re.fullmatch(r"cc0|cczero|public domain|publicdomain|pd", key):
        return "cc0"
    m = re.fullmatch(r"cc((?: ?(?:by|nc|nd|sa))+)", key)
    if not m:
        return None
    toks = re.findall(r"by|nc|nd|sa", m.group(1))
    # `by` é obrigatório no CC BY (menos no CC0, já tratado): "cc nc" não é licença.
    if "by" not in toks or len(set(toks)) != len(toks):
        return None
    return "cc " + " ".join(t for t in _CC_ORDER if t in toks)


def _musan_license_ok(text):
    """CC0, domínio público, CC BY ou CC BY-SA; nada de NC nem ND."""
    lic = _musan_license_id(text)
    if lic is None:
        return False
    toks = set(lic.split()[1:])
    return "nc" not in toks and "nd" not in toks


_LICENSE_LABEL = re.compile(r"licen[cs]e\s*[:=]\s*(.*)", re.IGNORECASE)


def _musan_license_field(fields):
    """O campo de licença de um registro (os campos depois do nome), ou "" quando não é inequívoco.

    Os campos chegam contados com os vazios (`_musan_record`): um campo vazio é um campo.
    Dois formatos de nota são conhecidos: nome e licença, só (um campo), e registro com campos
    a mais em que o da licença leva o rótulo `license:` ou `license=` (um só). Em qualquer outro
    caso nenhuma coluna é sabida como a da licença, e procurar "a que parece licença" lê o
    título `CC BY` de uma faixa `CC BY-NC` como se fosse a licença dela. "" não é uma licença:
    `_musan_license_id` o lê como desconhecido, e a música inteira cai (protocolo v2).
    """
    labeled = [m.group(1) for m in map(_LICENSE_LABEL.fullmatch, fields) if m]
    if len(labeled) == 1:
        return labeled[0]
    return fields[0] if len(fields) == 1 and not labeled else ""


def _musan_record(line):
    """(nome, licença) de uma linha de nota, ou None quando a linha não é um registro.

    As colunas são contadas com as vazias, antes de qualquer leitura da licença:
    - linha com tab: cada tab separa uma coluna, e `nome<TAB>CC BY 4.0<TAB>` tem três;
    - linha sem tab, com dois espaços ou mais em sequência: cada sequência separa uma coluna, e
      a sequência no fim da linha deixa uma coluna vazia;
    - linha sem tab nem espaço duplo: o nome, um espaço e o resto da linha, numa coluna só.
    Só esses formatos são lidos; neles, `_musan_license_field` decide a licença. Um registro sem
    nome na primeira coluna não é registro, e a faixa fica sem nota.
    """
    s = line.rstrip("\r\n")
    if not s.strip() or s.lstrip().startswith("#"):
        return None
    if "\t" in s:
        cols = s.split("\t")
    else:
        cols = re.split(r" {2,}", s)
        if len(cols) == 1:
            cols = s.split(" ", 1)
    cols = [c.strip().strip("\"'") for c in cols]
    if len(cols) < 2 or not cols[0]:
        return None
    return cols[0], _musan_license_field(cols[1:])


def _musan_license_map(names):
    """Licença por faixa descoberta (`names`, nomes sem pasta), lida das notas; "" = indeterminada.

    O nome do registro, sem pasta e como está escrito, nomeia a faixa de mesmo nome ou a de
    mesmo nome sem a extensão de áudio: `music/m0.wav`, `m0.wav` e `m0` nomeiam `m0.wav`. O ponto
    de dentro do nome é do nome: `m3.alt` nomeia `m3.alt.wav`, nunca `m3.wav`. A extensão que sai
    é a que a descoberta reconhece (`_audio_ext`), e a caixa do nome fica: `...` nomeia `....wav`,
    `M3` nomeia `M3.WAV`, e `.wav`, sem nada antes da extensão, só é nomeado pelo nome inteiro.
    Um registro que nomeia mais de uma faixa descoberta (`m3` com `m3.wav` e `m3.flac`) não diz de
    qual é: todas ficam sem licença verificável. Registros da mesma faixa com licenças diferentes
    também: nenhum vale mais que o outro, e a ordem das notas não decide. Faixa sem registro fica
    fora do mapa.
    """
    named = {}
    for n in names:
        short = n[:len(n) - len(_audio_ext(n))]
        for k in {n, short} if short else {n}:
            named.setdefault(k, set()).add(n)
    out = {}
    for note in _musan_notes():
        try:
            with open(note, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except OSError:
            continue
        for line in lines:
            rec = _musan_record(line)
            if rec is None:
                continue
            hits = named.get(os.path.basename(rec[0]), ())
            for n in hits:
                lic = rec[1] if len(hits) == 1 else ""
                if n in out and _musan_license_id(out[n]) != _musan_license_id(lic):
                    lic = ""
                out[n] = lic
    return out


def _musan_files():
    """(músicas com licença lida e permitida, ruídos, música foi mantida?).

    A licença é lida por arquivo nas notas do próprio MUSAN. Uma licença legível e proibida
    (NC, ND) tira só aquela faixa; uma faixa **sem** licença verificável (sem registro, com
    registros de licenças diferentes, nomeada por um registro que nomeia outra faixa também, ou
    com um identificador que não é uma licença conhecida) tira a música inteira, porque ela não
    pode ser classificada (protocolo v2).
    """
    music_dir, noise_dir = _musan_dirs()
    music = _audio_in(music_dir)
    noise = _audio_in(noise_dir)
    if not music:
        return [], noise, False
    lic = _musan_license_map({os.path.basename(f) for f in music})
    kept = []
    for f in music:
        val = lic.get(os.path.basename(f))
        if val is None or _musan_license_id(val) is None:
            return [], noise, False  # uma música sem licença verificável derruba a música toda
        if not _musan_license_ok(val):
            continue  # licença legível e proibida: sai só esta faixa
        kept.append(f)
    return sorted(kept), noise, bool(kept)


def _split_musan(kept, small):
    """Divide os arquivos do MUSAN por arquivo, consumindo a ordem sorteada em sequência.

    A ordem é uma só (seed 1202): dev leva as primeiras faixas até a fatia, test as seguintes,
    e o resto vai para train. Depois de test começar, nenhuma faixa volta para dev, mesmo que
    ainda coubesse lá.
    """
    kept = sorted(kept)
    order = [kept[i] for i in np.random.default_rng(1202).permutation(len(kept))]
    target = SMALL_PART_H if small else MUSAN_SLICE_H
    dev, test = [], []
    hd = ht = 0.0
    stage = 0  # 0 = enchendo dev, 1 = enchendo test, 2 = só train
    for f in order:
        s = file_seconds(f) / 3600
        if stage == 0:
            if hd < target and (not small or hd + s <= target + 1e-12):
                dev.append(f)
                hd += s
                continue
            stage = 1
        if stage == 1:
            if ht < target and (not small or ht + s <= target + 1e-12):
                test.append(f)
                ht += s
                continue
            stage = 2
    used = set(dev) | set(test)
    return dev, test, [f for f in order if f not in used]


def _cap(files, cap_h, small):
    return take_whole(sorted(files), cap_h)[0] if small else sorted(files)


def _readers(files_by_reader, dev_base, test_base, small):
    """O protocolo: leitores na ordem da seed 1201 completam os pisos, 4 h cada (0,1 h no small)."""
    cap = SMALL_PART_H if small else READER_CAP_H
    floors = SMALL_FLOORS if small else FLOORS
    ids = _reader_ids()
    order = [ids[i] for i in np.random.default_rng(1201).permutation(len(ids))]
    dev, test = [], []
    for rid in order:
        if dev_base >= floors["val"] and test_base >= floors["test"]:
            break
        sel, h = take_whole(files_by_reader.get(rid, []), cap)
        if not sel:
            continue  # um leitor sem arquivo dentro do teto não é falante de nenhum split
        if dev_base < floors["val"]:
            dev.append(rid)
            dev_base += h
        elif test_base < floors["test"]:
            test.append(rid)
            test_base += h
    if dev_base < floors["val"] - 1e-9 or test_base < floors["test"] - 1e-9:
        raise SystemExit(f"BLOQUEIO: leitores do MLS insuficientes (dev {dev_base:.2f} h, "
                         f"test {test_base:.2f} h; pisos {floors['val']} e {floors['test']})")
    return dev, test, dev_base, test_base


def build_split(small):
    """Monta os splits de dev/test, grava `work/split.json` e confere os pisos antes do `gen`."""
    music, noise, music_kept = _musan_files()
    dev_m, test_m, _ = _split_musan(music + noise, small)
    fleurs_test = _cap(_fleurs_files("test"), SMALL_PART_H, small)
    mls_dev = _cap(_mls_files("dev"), SMALL_PART_H, small)
    mls_test = _cap(_mls_files("test"), SMALL_PART_H, small)
    # No modo completo o MUSAN entra com uma fatia de pelo menos MUSAN_SLICE_H em cada split: sem
    # ela os pisos gerais fechariam só com o MLS, e o stream deixaria de fora a fonte que o
    # protocolo exige. Uma fatia que tem arquivo mas não chega ao mínimo também bloqueia.
    if not small:
        for name, part in (("dev", dev_m), ("test", test_m)):
            hours = files_hours(part)
            if hours < MUSAN_SLICE_H - 1e-9:
                raise SystemExit(f"BLOQUEIO: MUSAN com {hours:.2f} h em {name}, abaixo do mínimo de "
                                 f"{MUSAN_SLICE_H} h (música mantida: {music_kept}, ruído: "
                                 f"{len(noise)} arquivos); pisos: {FLOORS}")
    dev_base = files_hours(mls_dev) + files_hours(dev_m)
    test_base = files_hours(fleurs_test) + files_hours(mls_test) + files_hours(test_m)

    by_reader = {}
    for f in _mls_files("train"):
        rid = _reader_of(f)
        if rid is not None:
            by_reader.setdefault(rid, []).append(f)
    dev_readers, test_readers, dev_base, test_base = _readers(by_reader, dev_base, test_base, small)

    def mls_hours(own, readers):
        cap = SMALL_PART_H if small else READER_CAP_H
        return files_hours(own) + sum(take_whole(sorted(by_reader.get(r, [])), cap)[1] for r in readers)

    def mls_speakers(own, readers):
        return len({_reader_of(f) for f in own if _reader_of(f) is not None} | set(readers))

    held = set(dev_readers) | set(test_readers)
    train_files = [f for f in _mls_files("train") if _reader_of(f) not in held]
    fleurs_spk = fleurs_speakers("test")
    out = {
        "small": bool(small),
        "floors": dict(SMALL_FLOORS if small else FLOORS),
        "train_readers": [r for r in _reader_ids() if r not in held],
        "train_mls_files": len(train_files),
        "libri_files": len(_libri_files()),
        "fleurs_speaker_ids": fleurs_spk is not None,
        "musan": {"music_kept": bool(music_kept), "music_files": len(music), "noise_files": len(noise)},
        "val": {
            "hours": dev_base,
            "readers": dev_readers,
            "musan": [os.path.relpath(f, ROOT) for f in dev_m],
            "sources": {
                "mls": {"hours": mls_hours(mls_dev, dev_readers),
                        "speakers": mls_speakers(mls_dev, dev_readers)},
                "musan": {"hours": files_hours(dev_m), "speakers": None},
            },
        },
        "test": {
            "hours": test_base,
            "readers": test_readers,
            "musan": [os.path.relpath(f, ROOT) for f in test_m],
            "sources": {
                "fleurs": {"hours": files_hours(fleurs_test), "speakers": fleurs_spk},
                "mls": {"hours": mls_hours(mls_test, test_readers),
                        "speakers": mls_speakers(mls_test, test_readers)},
                "musan": {"hours": files_hours(test_m), "speakers": None},
            },
        },
    }
    if cv_enabled() and _marked("cv") and not cv_failed():
        cv_by = _cv_entries()
        if cv_by:
            cv_draw = draw_cv_speakers(cv_by, small=small)
            out["cv"] = {
                "total_speakers": len(cv_by),
                "clone_speakers": {k: len(v) for k, v in cv_draw["clone"].items()},
                "fa_speakers": {k: len(v) for k, v in cv_draw["fa"].items()},
            }
    os.makedirs(path("work"), exist_ok=True)
    with open(path("work", "split.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    p(f"split: dev {dev_base:.2f} h, test {test_base:.2f} h, "
      f"leitores {len(dev_readers)}+{len(test_readers)}")
    return out


def load_split():
    fn = path("work", "split.json")
    if not os.path.exists(fn):
        return None
    with open(fn, encoding="utf-8") as f:
        return json.load(f)


def download_data(small):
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
    download_sources(small)


def _marked(src):
    return os.path.exists(path("data", src, ".complete"))


def _mark(src, lines):
    """Grava `data/<src>/.complete` (a linha `url bytes sha256` de cada arquivo) e imprime as linhas."""
    os.makedirs(path("data", src), exist_ok=True)
    fn = path("data", src, ".complete")
    with open(fn + ".tmp", "w", encoding="utf-8") as f:
        f.write("".join(l + "\n" for l in lines))
    os.replace(fn + ".tmp", fn)
    for l in lines:
        p("complete", src, l)


def _show(src):
    """Imprime as linhas do marcador de cada fonte que já estava pronta (o `data.log` do run tem todas)."""
    with open(path("data", src, ".complete"), encoding="utf-8") as f:
        for l in f.read().splitlines():
            p("complete", src, l)


def _safe_err(err, secrets=()):
    """Formata erro de rede/JSON sem vazar segredos nem query strings de URLs pré-assinadas."""
    if isinstance(err, urllib.error.HTTPError):
        msg = f"HTTP {err.code}"
    else:
        msg = f"{type(err).__name__}: {err}"
    msg = re.sub(r"https?://\S+", lambda m: m.group(0).split("?", 1)[0], msg)
    for s in secrets:
        if s:
            msg = msg.replace(s, "***")
    return msg


def _cv_urlopen_with_ua(urlopen):
    base = urlopen or urllib.request.urlopen

    def wrapped(req, *a, **kw):
        if isinstance(req, urllib.request.Request):
            if not req.has_header("User-agent"):
                req.add_header("User-Agent", "Mozilla/5.0")
        elif isinstance(req, str):
            req = urllib.request.Request(req, headers={"User-Agent": "Mozilla/5.0"})
        return base(req, *a, **kw)

    return wrapped


def _cv_member(name):
    parts = [q for q in name.replace("\\", "/").split("/") if q]
    if not parts or any(q in (".", "..") for q in parts) or os.path.isabs(name):
        return False
    low = parts[-1].lower()
    return low.endswith(AUDIO_EXT) or low.endswith(".tsv")


def download_cv(urlopen=None, expected_sha256=_UNSET):
    """Baixa e extrai o Common Voice pt-BR via API; a chave vem só do ambiente e nunca é impressa."""
    key = os.environ.get("MDC_API_KEY", "").strip()
    if not key:
        raise OSError("falta MDC_API_KEY no ambiente")
    want_sha = CV_SHA256 if expected_sha256 is _UNSET else expected_sha256
    open_fn = _cv_urlopen_with_ua(urlopen)
    req = urllib.request.Request(
        URLS["cv"],
        data=b"{}",
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
        },
    )
    try:
        with open_fn(req, timeout=60) as resp:
            raw = resp.read(1 << 20)
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, http.client.HTTPException, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise OSError(_safe_err(e, (key,))) from None
    if not isinstance(payload, dict):
        raise OSError("resposta do Common Voice não é objeto JSON")
    dl_url = payload.get("downloadUrl")
    if not isinstance(dl_url, str) or not dl_url.startswith(("http://", "https://")):
        raise OSError("resposta do Common Voice sem downloadUrl válido")
    arc = path("data", "_dl", "cv.tar.gz")
    dest = path("data", "cv")
    os.makedirs(os.path.dirname(arc), exist_ok=True)
    try:
        size, sha = download(dl_url, arc, urlopen=open_fn)
    except _NET as e:
        _disco_cheio(e, arc)
        raise OSError(_safe_err(e, (key, dl_url))) from None
    if want_sha and sha != want_sha:
        if os.path.exists(arc):
            os.remove(arc)
        raise OSError(f"sha256 do Common Voice difere do esperado: {sha}")
    try:
        _extract(arc, dest, _cv_member)
    except _NET as e:
        _disco_cheio(e, arc)
        if os.path.exists(arc):
            os.remove(arc)
        raise OSError(_safe_err(e, (key, dl_url))) from None
    if os.path.exists(arc):
        os.remove(arc)
    line = f"{URLS['cv']} {size} {sha}"
    _mark("cv", [line])
    return line


def _cv_tsvs():
    tsvs = sorted(glob.glob(path("data", "cv", "**", "*.tsv"), recursive=True))
    pref = [f for f in tsvs if os.path.basename(f).lower() in ("train.tsv", "dev.tsv", "test.tsv", "validated.tsv")]
    return pref or tsvs


def _cv_entries():
    """{client_id: [arquivos ordenados]} do Common Voice em data/cv, sem a palavra e sem caminhos inválidos."""
    try:
        csv.field_size_limit(min(sys.maxsize, 10 ** 7))
    except (OverflowError, ValueError):
        pass
    by_spk = {}
    seen_paths = set()
    cv_root = os.path.normpath(path("data", "cv"))
    for tsv in _cv_tsvs():
        tsv_dir = os.path.dirname(tsv)
        with open(tsv, encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            if not reader.fieldnames:
                continue
            for row in reader:
                cid = (row.get("client_id") or "").strip()
                rel = (row.get("path") or "").strip().replace("\\", "/")
                if not cid or not rel or os.path.isabs(rel):
                    continue
                parts = [q for q in rel.split("/") if q]
                if not parts or any(q in (".", "..") for q in parts):
                    continue
                if _has_word(row.get("sentence") or ""):
                    continue
                cands = [os.path.join(tsv_dir, "clips", *parts), os.path.join(tsv_dir, *parts)]
                found = next((os.path.normpath(c) for c in cands if _audio_ext(c) and os.path.isfile(c)), None)
                if found is None:
                    continue
                if os.path.commonpath([cv_root, found]) != cv_root or found in seen_paths:
                    continue
                seen_paths.add(found)
                by_spk.setdefault(cid, []).append(found)
    return {cid: sorted(fs) for cid, fs in by_spk.items() if fs}


def _pick_cv_ref(files):
    """Escolhe 1 clipe de referência determinístico para clonagem (prefere 3-10 s perto de 6 s)."""
    cands = []
    for fn in sorted(files):
        try:
            sec = file_seconds(fn)
        except (OSError, RuntimeError, ValueError):
            continue
        if sec > 0:
            cands.append(((not (3.0 <= sec <= 10.0), sec < 1.0, abs(sec - 6.0), fn), fn))
    return min(cands, key=lambda x: x[0])[1] if cands else None


def draw_cv_speakers(by_speaker, small=False):
    """Sorteio determinístico (seed 1203) e disjunto de falantes do Common Voice."""
    ids = sorted(cid for cid, fs in by_speaker.items() if fs)
    spks = SMALL_CLONE_SPEAKERS if small else CLONE_SPEAKERS
    need = spks["train"] + spks["val"] + spks["test"]
    if len(ids) < need:
        raise SystemExit(f"BLOQUEIO: Common Voice tem {len(ids)} falantes e precisa de pelo menos {need}")
    order = [ids[i] for i in np.random.default_rng(CLONE_SEED).permutation(len(ids))]
    n_tr, n_va, n_te = spks["train"], spks["val"], spks["test"]
    c_tr = order[:n_tr]
    c_va = order[n_tr: n_tr + n_va]
    c_te = order[n_tr + n_va: need]
    rest = order[need:]
    return {
        "clone": {"train": c_tr, "val": c_va, "test": c_te},
        "fa": {"val": c_va + rest[0::2], "test": c_te + rest[1::2]},
    }


def cv_fa_files(role, small):
    """(arquivos, falantes distintos) para o stream suplementar de alarme falso do Common Voice."""
    if role not in ("val", "test"):
        raise ValueError(f"cv_fa_files espera val ou test, recebeu {role}")
    by_spk = _cv_entries()
    draw = draw_cv_speakers(by_spk, small=small)
    spk_of = {}
    files = []
    for cid in draw["fa"][role]:
        for fn in by_spk.get(cid, ()):
            spk_of[fn] = cid
            files.append(fn)
    files.sort()
    rng = np.random.default_rng(CLONE_SEED + {"val": 1, "test": 2}[role])
    shuffled = [files[i] for i in rng.permutation(len(files))]
    chosen, _ = take_whole(shuffled, SMALL_PART_H if small else EXTRA_MAX_H)
    return chosen, len({spk_of[fn] for fn in chosen})


def download_sources(small):
    """Baixa as fontes de dados. A fonte conta como presente só com o marcador `.complete`.

    O marcador só sai quando a extração termina; a árvore de um run morto no meio não o tem, e a
    fonte é baixada de novo.
    """
    cv_flag = path("work", CV_FAILED_FILE)
    if os.path.exists(cv_flag):
        os.remove(cv_flag)
    for s in ("dev", "test", "train"):
        fetch(URLS["fleurs"].format(f=f"{s}.tsv"), path("data", "fleurs", f"{s}.tsv"))
    if _marked("fleurs"):
        _show("fleurs")
    else:
        _mark("fleurs", [untar_stream(URLS["fleurs"].format(f=f"audio/{s}.tar.gz"), path("data", "fleurs"),
                                      name=f"fleurs-{s}.tar.gz") for s in ("dev", "test", "train")])
    for s in ("dev", "test", "train"):
        p("fleurs", s, len(glob.glob(path("data", "fleurs", s, "*.wav"))))
    # O MLS entra também no small: o smoke tem que tocar os caminhos novos (T21).
    if _marked("mls"):
        _show("mls")
    else:
        _mark("mls", [untar_stream(URLS["mls"], path("data", "mls"),
                                   lambda n: n.endswith(".opus") or os.path.basename(n) == "transcripts.txt",
                                   name="mls.tar.gz")])
    # Um layout extraído pela v1 tem o áudio e nenhum transcrito: recupera antes do split.
    ensure_mls_transcripts()
    # MUSAN: só música, ruído e as notas de licença. A fala do MUSAN nunca entra.
    if _marked("musan"):
        _show("musan")
    else:
        _mark("musan", [untar_stream(URLS["musan"], path("data", "musan"), musan_member, name="musan.tar.gz")])
    # LibriSpeech (inglês): sem espelho a execução segue, e o modo completo para no `cmd_data`.
    if _marked("libri"):  # também no small: o S2 restaura o data/ completo e o log mostra o marcador
        _show("libri")
    elif not small:
        line = untar_stream(URLS["libri"], path("data", "libri"), lambda n: n.endswith(".flac"),
                            name="libri.tar.gz", required=False)
        if line:
            _mark("libri", [line])
    if cv_enabled():
        if _marked("cv"):
            _show("cv")
        else:
            try:
                download_cv()
            except (OSError, http.client.HTTPException, EOFError, zlib.error, tarfile.TarError, ValueError) as e:
                reason = _safe_err(e, (os.environ.get("MDC_API_KEY", ""),))
                if os.environ.get("WW_HEAD"):
                    p(f"cv_download_failed: {reason}")
                    os.makedirs(path("work"), exist_ok=True)
                    tmp = cv_flag + f".tmp{os.getpid()}"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump({"reason": reason}, f)
                    os.replace(tmp, cv_flag)
                else:
                    raise SystemExit(f"BLOQUEIO: download do Common Voice falhou: {reason}") from None


def cmd_data(small):
    download_data(small)
    libri = len(_libri_files())
    p(f"libri_files: {libri}")
    if (libri == 0 or not _marked("libri")) and not small:
        # O LibriSpeech alimenta feat_speech, feat_pos e feat_neg, que o R0 monta antes de tudo e que as
        # execuções seguintes herdam do work.tar: sem ele inteiro (o marcador, não só alguns .flac que
        # ficaram de extração morta) o R0 não se repete depois de ler o teste.
        raise SystemExit("BLOQUEIO: modo completo sem o LibriSpeech inteiro em data/libri "
                         f"({libri} arquivos, marcador {'sim' if _marked('libri') else 'não'}; "
                         "veja os espelhos no data.log)")
    build_split(small)  # os pisos são conferidos aqui, antes de qualquer `gen`
    p("dados ok")


def speech_files(role, small):
    """Fala real por papel: train | val | test, já sem a palavra e com os leitores da v2."""
    sp = load_split()
    sub = {"train": "train", "val": "dev", "test": "test"}[role]
    if role == "train":
        fs = _fleurs_files("train")
        allowed = set(sp["train_readers"]) if sp else None
        ms = [f for f in _mls_files("train") if allowed is None or _reader_of(f) in allowed]
        rng = np.random.default_rng(5)
        ms = list(rng.permutation(ms))[:MLS_TRAIN_FILES]
        ls = _libri_files()
        if small:
            fs, ms, ls = fs[:150], ms[:40], ls[:40]
        return fs + ms + ls
    out = [] if role == "val" else _cap(_fleurs_files("test"), SMALL_PART_H, small)
    out += _cap(_mls_files(sub), SMALL_PART_H, small)
    if sp:
        cap = SMALL_PART_H if small else READER_CAP_H
        for rid in sp[role]["readers"]:
            out += take_whole(sorted(_reader_files(rid, "train")), cap)[0]
        out += [path(rel) for rel in sp[role]["musan"]]
    return out


def musan_train_files(small):
    """A fatia de treino do MUSAN (R1, T25): os arquivos mantidos fora das fatias de dev e test do split.

    As fatias vêm do `work/split.json` que a R0 gravou, e os arquivos delas ficam fora. No small,
    só os 40 do começo da lista ordenada, como a fala real do treino.
    """
    sp = load_split()
    if not sp:
        raise SystemExit("BLOQUEIO: falta work/split.json para separar a fatia de treino do MUSAN de dev e test")
    held = {os.path.normpath(path(rel)) for s in ("val", "test") for rel in sp[s]["musan"]}
    music, noise, _ = _musan_files()
    out = [f for f in sorted(music + noise) if os.path.normpath(f) not in held]
    return out[:40] if small else out


def sentences(role):
    sub = {"train": "train", "val": "dev", "test": "test"}[role]
    rows = [l.split("\t")[2] for l in open(path("data", "fleurs", f"{sub}.tsv"), encoding="utf-8")]
    # a palavra numa frase "comum" viraria negativo: fora (palavra real pode aparecer no FLEURS).
    # O mesmo filtro dos transcritos: as duas formas Unicode da palavra saem.
    return sorted({r for r in rows if 10 < len(r) < 110 and not _has_word(r)})


# ---------------------------------------------------------------- gen (TTS)
def speakers(split):
    return [("piper", v) for v, s in PIPER.items() if s == split] + [("kokoro", v) for v in KOKORO[split]]


def splits_for(stage, small, dev_only):
    """Os splits que o `gen` e o `eval` usam. O teste oficial só existe na execução completa.

    No smoke o fixture toma o lugar do teste no `eval`; só com `--dev-only`, o `eval` fica
    com o dev apenas. Nem o smoke nem o `--dev-only` fazem clipe de teste no `gen`.
    """
    if stage == "gen":
        return [s for s in COUNTS if s != "test" or not (small or dev_only)]
    if small:
        return ["val", "fixture"]
    return ["val"] if dev_only else ["val", "test"]


def clip_counts(split, small):
    """`(positivas, parecidas, frases)` que o `gen` faz num split; o smoke usa um décimo, com piso."""
    npos, nneg, nsent = COUNTS[split]
    if small:
        npos, nneg, nsent = max(npos // 10, 40), max(nneg // 10, 40), max(nsent // 10, 20)
    return npos, nneg, nsent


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
    tmp = fn[:-4] + ".tmp.npz" if fn.endswith(".npz") else fn + ".tmp.npz"
    try:
        np.savez(tmp, audio=to_int16(np.concatenate(clips)), offs=offs, who=np.array(who), text=np.array(said))
        os.replace(tmp, fn)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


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


def load_train_clips(kind):
    """Clipes de treino (TTS + clones quando `WW_CLONE=1` e o arquivo de clone existe)."""
    clips, who = load_clips(path("work", f"clips_{kind}_train.npz"))
    clone_fn = path("work", f"clips_{kind}_train_clone.npz")
    if clone_enabled() and clip_files(clone_fn):
        c2, w2 = load_clips(clone_fn)
        clips += c2
        who += w2
    return clips, who


def clone_clip_counts(split, small):
    return (SMALL_CLONE_CLIPS if small else CLONE_CLIPS)[split]


def load_clone_engine(dev=None):
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    from huggingface_hub import snapshot_download
    ckpt_dir = snapshot_download(
        repo_id=CHATTERBOX_REPO,
        repo_type="model",
        revision=CHATTERBOX_REV,
        allow_patterns=["ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt",
                        "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"],
    )
    return ChatterboxMultilingualTTS.from_local(ckpt_dir, dev or device())


def synth_clones(split, kind, speakers_refs, texts, per_speaker, rng, engine):
    """Gera `per_speaker` falas clonadas para cada referência, rotuladas `clone_<split>_<i>`."""
    clips, who, said = [], [], []
    sr_out = getattr(engine, "sr", 24000)
    t0 = time.monotonic()
    min_n, max_n = int(0.1 * SR), int(7.5 * SR)
    has_prep = hasattr(engine, "prepare_conditionals")
    for idx, ref in enumerate(speakers_refs):
        if has_prep:
            engine.prepare_conditionals(ref)
        label = f"clone_{split}_{idx}"
        off = idx * per_speaker
        for i in range(per_speaker):
            t = texts[(i + off) % len(texts)] if i < len(texts) else texts[int(rng.integers(len(texts)))]
            wav = np.zeros(0, np.float32)
            for _ in range(3):
                out = engine.generate(t, language_id="pt") if has_prep else engine.generate(t, language_id="pt", audio_prompt_path=ref)
                if hasattr(out, "detach"):
                    out = out.detach().cpu().numpy()
                a = resample(np.asarray(out, np.float32).reshape(-1), sr_out)
                wav = trim(a.astype(np.float32))
                if min_n <= len(wav) < max_n:
                    break
            if len(wav) == 0:
                wav = np.zeros(int(0.5 * SR), np.float32)
            elif len(wav) >= max_n:
                wav = wav[:int(7.0 * SR)]
            clips.append(wav.astype(np.float32))
            who.append(label)
            said.append(t)
            if len(clips) % 100 == 0:
                p(f"  clone {split} {kind}: {len(clips)} falas…")
    return clips, who, said, time.monotonic() - t0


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
    torch.set_num_threads(max(1, min(8, os.cpu_count() // (PART[1] if PART else 1))))
    os.makedirs(path("work"), exist_ok=True)
    kinds = ("pos", "neg", "sent")
    engines = None
    for split in splits_for("gen", small, DEV_ONLY):
        npos, nneg, nsent = clip_counts(split, small)
        for kind, texts, n in zip(kinds, (POS_TEXTS, HARD_NEG_TEXTS, sentences(split)), (npos, nneg, nsent)):
            fn = path("work", f"clips_{kind}_{split}.npz")
            if PART:
                if part_n(n, split, PART) == 0:
                    continue  # esta parte não tem cota nenhuma: um npz vazio não tem fala pra salvar
                fn = fn[:-4] + f".p{PART[0]}of{PART[1]}.npz"
            if os.path.exists(fn):
                p("já existe", fn)
                continue
            if engines is None:
                from kokoro import KPipeline
                from piper import PiperVoice
                engines = {
                    "piper": {v: PiperVoice.load(path("voices", f"pt_BR-{v}-medium.onnx")) for v in PIPER},
                    "kokoro": KPipeline(lang_code="p", repo_id="hexgrad/Kokoro-82M", device=device()),
                }
            rng = np.random.default_rng([{"train": 1, "val": 2, "test": 3}[split], kinds.index(kind)] + ([PART[0]] if PART else []))
            t0 = time.time()
            clips, who, said = synth_all(split, texts, n, rng, engines)
            save_clips(fn, clips, who, said)
            record_files([os.path.basename(fn)], small)
            p(f"{split} {kind}: {len(clips)} falas, {len(set(who))} falantes, {time.time() - t0:.0f}s")
    if engines is not None:
        del engines
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_available() and hasattr(cuda, "empty_cache"):
            cuda.empty_cache()

    if clone_enabled() and not cv_failed() and (PART is None or PART[0] == 0):
        by_spk = _cv_entries()
        draw = draw_cv_speakers(by_spk, small=small)
        clone_engine = None
        total_clips, total_s = 0, 0.0
        for split in splits_for("gen", small, DEV_ONLY):
            cids = draw["clone"][split]
            if not cids:
                continue
            refs = [_pick_cv_ref(by_spk[cid]) for cid in cids]
            if any(r is None for r in refs):
                raise SystemExit("BLOQUEIO: falante do Common Voice sem áudio legível")
            npos, nneg = clone_clip_counts(split, small)
            for kind, texts, per_spk in (("pos", POS_TEXTS, npos), ("neg", HARD_NEG_TEXTS, nneg)):
                if per_spk <= 0:
                    continue
                fn = path("work", f"clips_{kind}_{split}_clone.npz")
                if os.path.exists(fn):
                    p("já existe", fn)
                    continue
                if clone_engine is None:
                    clone_engine = load_clone_engine()
                rng = np.random.default_rng([CLONE_SEED, {"train": 1, "val": 2, "test": 3}[split], ("pos", "neg").index(kind)])
                clips, who, said, dt = synth_clones(split, kind, refs, texts, per_spk, rng, clone_engine)
                save_clips(fn, clips, who, said)
                record_files([os.path.basename(fn)], small)
                total_clips += len(clips)
                total_s += dt
                p(f"{split} {kind} clone: {len(clips)} falas, {len(set(who))} falantes, {dt:.1f}s")
        if total_clips > 0:
            p(f"clone_s_per_clip: {total_s / total_clips:.3f}")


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


def _features_for_job():
    return features(ncpu=1)


def _windows_job_com_tempos(job):
    """Um processo: as janelas de cada item, mais o tempo de processamento por fonte.

    O item é `(fonte, áudio)` ou `(fonte, caminho)`. O relógio roda em volta da chamada ao
    ONNX de cada item, então o tempo devolvido por fonte é o processamento medido, não a
    duração do áudio.
    """
    items, seed, stride, pad = job
    F = _features_for_job()
    rng = np.random.default_rng(seed)
    out = []
    per = {}
    for src, it in items:
        d = per.setdefault(src, {"files": 0, "seconds": 0.0})
        d["files"] += 1
        x = read(it) if isinstance(it, str) else it
        x = noisy(np.pad(x, (pad, 0)), rng)
        # trechos de até 15 s (a memória do ONNX cresce com a entrada); sobra curta vai junto do anterior
        cuts = list(range(0, len(x), 15 * SR))
        if len(cuts) > 1 and len(x) - cuts[-1] < 3 * SR:
            cuts.pop()
        t0 = time.perf_counter()
        for a, b in zip(cuts, cuts[1:] + [len(x)]):
            if b - a >= 2 * SR:
                out += windows(F, x[a:b], stride)
        d["seconds"] += time.perf_counter() - t0
    feats = np.stack(out).astype(np.float16) if out else np.zeros((0, 16, 96), np.float16)
    return feats, per


def parallel_windows(items, stride, pad=0, seed=0, per_job=100):
    """O ONNX em lote pequeno usa mal os núcleos: um processo por núcleo, cada um com 1 thread.

    Devolve `(janelas, segundos por fonte)`, com os tempos somados dos processos.
    """
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(items[i: i + per_job], seed + i, stride, pad) for i in range(0, len(items), per_job)]
    # um processo novo por lote: o ONNX não devolve a memória que cresce com áudio longo
    parts, times = [], {}
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        for i, (part, per) in enumerate(ex.map(_windows_job_com_tempos, jobs)):
            parts.append(part)
            for src, d in per.items():
                acc = times.setdefault(src, {"files": 0, "seconds": 0.0})
                acc["files"] += d["files"]
                acc["seconds"] += d["seconds"]
            if (i + 1) % 10 == 0:
                p(f"  {i + 1}/{len(jobs)} lotes")
    return (np.concatenate(parts) if parts else np.zeros((0, 16, 96), np.float16)), times


def source_time_split(totals, wall_s):
    """Divide o tempo de parede da passada de fala pela fração do tempo de processamento.

    `totals` é `{fonte: {"files": arquivos, "seconds": segundos de processamento medidos}}`,
    já somado sobre os jobs. As fontes rodam ao mesmo tempo, e a parte de cada uma é `wall_s` ×
    a fração dela na soma dos tempos de processamento. A última recebe o resto, para as partes
    fecharem exatamente o tempo de parede. A contagem de arquivos sai como veio.
    """
    total = sum(d["seconds"] for d in totals.values())
    out, acc, keys = {}, 0.0, list(totals)
    for i, src in enumerate(keys):
        d = totals[src]
        part = wall_s * (d["seconds"] / total) if total > 0 and i < len(keys) - 1 else (wall_s - acc if total > 0 else 0.0)
        acc += part
        out[src] = {"files": int(d["files"]), "seconds": float(d["seconds"]), "part_s": part}
    return out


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
            record_files([os.path.basename(f)], small)
            p(f"feats {name}: {np.load(f, mmap_mode='r').shape} em {time.time() - t0:.0f}s")

    def speech():
        p(f"fala real: {len(train_speech)} arquivos em {WORKERS} processos…")
        t0 = time.time()
        itens = [(source_of_path(f), f) for f in train_speech]
        out, secs = parallel_windows(itens, stride=4, seed=10_000)
        wall = time.time() - t0
        # Cada fonte entra pela fração do tempo de processamento dela: os jobs das fontes
        # correm juntos, então o tempo de parede segue o que cada fonte custou, não o áudio.
        split = source_time_split(secs, wall)
        for src, d in split.items():
            p(f"  fala {src}: {d['files']} arquivos, {d['seconds']:.0f}s de processamento, "
              f"{d['part_s']:.0f}s da passada em {wall:.0f}s")
        return out

    def noise():
        rng = np.random.default_rng(8)
        x = np.stack([to_int16(colored_noise(CLIP, rng, rng.choice([0.0, 1.0, 2.0])) * rng.uniform(0.001, 0.5))
                      for _ in range(3000)])
        return features().embed_clips(x, batch_size=512, ncpu=os.cpu_count())

    def placed(kind, reps, seed, end_jitter=0.3):
        def go():
            rng = np.random.default_rng(seed)
            bg = Backgrounds(train_speech, rng)
            clips, _ = load_train_clips(kind)
            xs = np.stack([to_int16(place(c, bg, rng, end_jitter=end_jitter)) for c in clips for _ in range(reps)])
            return features().embed_clips(xs, batch_size=512, ncpu=os.cpu_count())
        return go

    def sent():
        clips, _ = load_clips(path("work", "clips_sent_train.npz"))
        return parallel_windows([("sent", c) for c in clips], stride=2, pad=SR, seed=100)[0]

    def musan():
        files = musan_train_files(small)
        p(f"musan de treino: {len(files)} arquivos")
        return parallel_windows([("musan", f) for f in files], stride=4, seed=20_000)[0]

    part("speech", speech)
    part("noise", noise)
    # receita da rodada 1 (a escolhida). A rodada 2 (end_jitter=0.8, 6 cópias) achou mais (84%), mas com 2 FA/h e
    # 20% das parecidas disparando: ver RESULTS.md
    jit = float(os.environ.get("WW_END_JITTER", 0.3))  # o mesmo atraso na palavra e nas parecidas (rodada 3: 0.8)
    part("pos", placed("pos", 4, 71, end_jitter=jit))
    part("neg", placed("neg", 3, 72, end_jitter=jit))
    part("sent", sent)
    if os.environ.get("WW_MUSAN_TRAIN") == "1":  # R1 (T25); o fundo do placed() segue a lista da R0
        part("musan", musan)


# ---------------------------------------------------------------- streams (val/test)
def build_stream_ex(split, small, rng):
    """Fala real do split com as falas TTS do split inseridas em horas conhecidas.

    Devolve `(x, eventos, textos, fontes)`. As fontes são os trechos de áudio real (fleurs, mls,
    musan) e as falas TTS, para o placar por fonte. O texto de cada fala viaja junto porque a voz
    sozinha não identifica o clipe (dois clipes da mesma voz podem trocar de posição).
    """
    base = "val" if split == "fixture" else split  # o fixture do smoke usa as fontes e as falas do dev
    files = list(rng.permutation(speech_files(base, small)))
    items = []
    for kind in ("pos", "neg", "sent"):
        fn = path("work", f"clips_{kind}_{base}.npz")
        clips, who = load_clips(fn)
        said = load_texts(fn)
        if kind in ("pos", "neg"):
            for c, name in zip(clips, said):
                # O piso de horas pressupõe clipe < 8 s: acima disso a conta de escuta não fecha.
                if len(c) >= 8 * SR:
                    raise SystemExit(f"clipe {kind} de {len(c) / SR:.2f} s (>= 8 s): {name}")
        items += [(kind, c, w, t) for c, w, t in zip(clips, who, said)]
    items = [items[i] for i in rng.permutation(len(items))]
    bg = Backgrounds(files, rng, max_files=100)
    parts, events, texts, sources, t, k = [], [], [], [], 0, 0
    tail = np.zeros(int(1.2 * SR), np.float32)  # pausa depois da fala (só o chiado)

    def add(seg, src):  # chiado de microfone e int16 por pedaço: horas de áudio em float32 não cabem 3 vezes
        parts.append(to_int16(seg + colored_noise(len(seg), rng, 1.0) * 10 ** (-55 / 20)))
        sources.append((t / SR, (t + len(seg)) / SR, src))
    for i, f in enumerate(files):
        x = read(f)
        add(x / (np.abs(x).max() + 1e-9) * rng.uniform(0.1, 0.8), source_of_path(f))
        t += len(x)
        while k < min((i + 1) * len(items) // len(files), len(items)):  # espalha por igual
            kind, w, voice, said = items[k]
            seg = place(w, bg, rng, n=len(w) + int(0.6 * SR), end_jitter=0)  # 0,6 s de fundo + fala
            events.append((kind, (t + len(seg) - 1.1 * len(w)) / SR, (t + len(seg)) / SR, voice))
            texts.append(said)
            add(seg, "tts")
            add(tail, "tts")
            t += len(seg) + len(tail)
            k += 1
    return np.concatenate(parts), events, texts, sources


def build_stream(split, small, rng):
    x, events, texts, _ = build_stream_ex(split, small, rng)
    return x, events, texts


def _add_stream_seg(parts, sources, t, seg, src, rng):
    parts.append(to_int16(seg + colored_noise(len(seg), rng, 1.0) * 10 ** (-55 / 20)))
    sources.append((t / SR, (t + len(seg)) / SR, src))
    return t + len(seg)


def build_extra_clone_stream(split, small, rng):
    """Stream suplementar para vozes clonadas do split (no máximo 28 h)."""
    base = "val" if split == "fixture" else split
    fn = path("work", f"clips_pos_{base}_clone.npz")
    clips, who = load_clips(fn)
    said = load_texts(fn)
    for c, name in zip(clips, said):
        if len(c) >= 8 * SR:
            raise SystemExit(f"clipe pos clone de {len(c) / SR:.2f} s (>= 8 s): {name}")
    items = [("pos", c, w, t) for c, w, t in zip(clips, who, said)]
    items = [items[i] for i in rng.permutation(len(items))]
    pool = list(rng.permutation(speech_files(base, small)))
    bg_files, _ = take_whole(pool, SMALL_PART_H if small else EXTRA_CLONE_BG_H)
    if not bg_files and pool and file_seconds(pool[0]) / 3600 <= EXTRA_MAX_H:
        bg_files = [pool[0]]
    if not bg_files:
        raise SystemExit(f"BLOQUEIO: sem áudio de fundo para stream de clones de {split}")
    bg = Backgrounds(bg_files, rng, max_files=100)
    parts, events, texts, sources, t, k = [], [], [], [], 0, 0
    tail = np.zeros(int(1.2 * SR), np.float32)
    for i, f in enumerate(bg_files):
        x = read(f)
        t = _add_stream_seg(parts, sources, t, x / (np.abs(x).max() + 1e-9) * rng.uniform(0.1, 0.8), source_of_path(f), rng)
        while k < min((i + 1) * len(items) // len(bg_files), len(items)):
            kind, w, voice, tx = items[k]
            seg = place(w, bg, rng, n=len(w) + int(0.6 * SR), end_jitter=0)
            events.append((kind, (t + len(seg) - 1.1 * len(w)) / SR, (t + len(seg)) / SR, voice))
            texts.append(tx)
            t = _add_stream_seg(parts, sources, t, seg, "clone", rng)
            t = _add_stream_seg(parts, sources, t, tail, "clone", rng)
            k += 1
    out = np.concatenate(parts)
    if len(out) / SR / 3600 > EXTRA_MAX_H + 1e-6:
        raise SystemExit(f"BLOQUEIO: stream suplementar clone ({split}) passou de {EXTRA_MAX_H} h")
    return out, events, texts, sources, len(set(who))


def build_extra_cv_stream(split, small, rng):
    """Stream suplementar de alarme falso do Common Voice (no máximo 28 h)."""
    base = "val" if split == "fixture" else split
    files, n_spk = cv_fa_files(base, small)
    if not files:
        raise SystemExit(f"BLOQUEIO: sem arquivos do Common Voice para stream suplementar de {split}")
    order = [files[i] for i in rng.permutation(len(files))]
    parts, sources, t = [], [], 0
    for f in order:
        x = read(f)
        t = _add_stream_seg(parts, sources, t, x / (np.abs(x).max() + 1e-9) * rng.uniform(0.1, 0.8), "common_voice", rng)
    out = np.concatenate(parts)
    if len(out) / SR / 3600 > EXTRA_MAX_H + 1e-6:
        raise SystemExit(f"BLOQUEIO: stream suplementar common_voice ({split}) passou de {EXTRA_MAX_H} h")
    return out, [], [], sources, n_spk


def write_extra_stream(split, idx, kind, x, events, texts, sources, speakers, small):
    if len(x) / SR / 3600 > EXTRA_MAX_H + 1e-6:
        raise SystemExit(f"BLOQUEIO: stream suplementar {kind} ({split}) passou de {EXTRA_MAX_H} h")
    os.makedirs(path("work"), exist_ok=True)
    fn = path("work", f"stream_{split}_extra_{idx}.npz")
    tmp_a, tmp_e = f"{fn}.tmp.npz", f"{fn}.emb.tmp.npz"
    hours = len(x) / SR / 3600
    try:
        np.savez(tmp_a, x=x, offset=0, events=json.dumps(events), texts=json.dumps(texts),
                 sources=json.dumps(sources), hours=hours, kind=kind, speakers=int(speakers))
        emb, times = stream_embeddings_shards(load_audio_shards([tmp_a]))
        np.savez(tmp_e, x=x, offset=0, events=json.dumps(events), texts=json.dumps(texts),
                 sources=json.dumps(sources), hours=hours, emb=emb.astype(np.float16),
                 times=times, kind=kind, speakers=int(speakers))
        os.remove(tmp_a)
        os.replace(tmp_e, fn)
    finally:
        for tmp in (tmp_a, tmp_e):
            if os.path.exists(tmp):
                os.remove(tmp)
    record_files([os.path.basename(fn)], small)
    return fn


def load_extra_stream(fn, with_x=False):
    with np.load(fn) as d:
        return {
            "fn": fn,
            "shards": load_audio_shards([fn]),
            "x": d["x"] if with_x else None,
            "emb": d["emb"].astype(np.float32),
            "times": d["times"],
            "events": normalize_events(json.loads(str(d["events"]))),
            "texts": json.loads(str(d["texts"])),
            "sources": [(a, b, n) for a, b, n in json.loads(str(d["sources"]))],
            "hours": float(d["hours"]),
            "kind": str(d["kind"]),
            "speakers": int(d["speakers"]),
        }


def extra_streams(small, splits=("val", "test"), with_x=False):
    """Streams suplementares (clones em `_extra_0.npz`, Common Voice FA em `_extra_1.npz`), nunca sem Common Voice válido."""
    if not cv_enabled() or cv_failed():
        return {}
    out = {}
    for split in splits:
        base = "val" if split == "fixture" else split
        by_kind = {}
        if clone_enabled() and clip_files(path("work", f"clips_pos_{base}_clone.npz")):
            fn0 = path("work", f"stream_{split}_extra_0.npz")
            if not os.path.exists(fn0):
                x, ev, tx, src, n_spk = build_extra_clone_stream(split, small, np.random.default_rng(EXTRA_CLONE_SEEDS[split]))
                write_extra_stream(split, 0, "clone", x, ev, tx, src, n_spk, small)
                p(f"stream_extra {split} clone: {len(x) / SR / 3600:.2f} h, {len(ev)} falas")
                del x
            by_kind["clone"] = load_extra_stream(fn0, with_x=with_x)
        if _marked("cv") and _cv_entries():
            fn1 = path("work", f"stream_{split}_extra_1.npz")
            if not os.path.exists(fn1):
                x, ev, tx, src, n_spk = build_extra_cv_stream(split, small, np.random.default_rng(EXTRA_CV_SEEDS[split]))
                write_extra_stream(split, 1, "common_voice", x, ev, tx, src, n_spk, small)
                p(f"stream_extra {split} common_voice: {len(x) / SR / 3600:.2f} h, {n_spk} falantes")
                del x
            by_kind["common_voice"] = load_extra_stream(fn1, with_x=with_x)
        if by_kind:
            out[split] = by_kind
    return out


def stream_shard_seconds(small):
    return int((SMALL_SHARD_H if small else SHARD_H) * 3600 * SR)


def audio_shards(x, max_samples):
    """Corta o áudio em shards de armazenamento; nenhum shard guarda prefixo do anterior."""
    return [x[i: i + max_samples] for i in range(0, len(x), max_samples)]


def stream_shard_files(split):
    """Os shards de um split, em ordem numérica, **só quando o manifesto os publica**.

    Um conjunto de shards só conta como cache quando o manifesto, gravado por último e por
    `os.replace`, diz quais arquivos o formam. Um conjunto parcial deixado por uma falha no
    meio da publicação não tem manifesto e, por isso, não é lido como cache.
    """
    names = _manifest_names(split)
    if not manifest_names_ok(split, names):
        return []
    paths = [path("work", n) for n in names]
    return paths if all(os.path.exists(p) for p in paths) else []


def stream_manifest_path(split):
    return path("work", f"stream_{split}.json")


def manifest_names_ok(split, names):
    """O manifesto de `split` só vale se cita shards do próprio split: `stream_<split>_<geração>_<i>.npz`,
    ou `stream_<split>_<i>.npz`, o nome numerado da rodada anterior.

    Um nome de outro split (um manifesto do dev que aponta para um shard do teste), com caminho ou fora
    dessas formas não publica nada, nem para o leitor nem para o pack.
    """
    rx = re.compile(rf"^stream_{re.escape(split)}_(?:[0-9a-f]+_)?\d+\.npz$")
    return isinstance(names, list) and bool(names) and all(isinstance(n, str) and rx.match(n) for n in names)


def _manifest_names(split):
    man = stream_manifest_path(split)
    if not os.path.exists(man):
        return []
    with open(man, encoding="utf-8") as f:
        return json.load(f)


def stream_shard_path(split, i):
    """Shard `i` de um cache publicado; no cache v1 (um arquivo só), o shard 0 é o arquivo.

    Sem manifesto, um `stream_<split>_*.npz` solto é o resto de uma publicação interrompida,
    não um shard: só o arquivo único do cache v1 vale como fallback.
    """
    ps = stream_shard_files(split)
    if ps:
        return ps[i]
    v1 = path("work", f"stream_{split}.npz")
    if i == 0 and os.path.exists(v1):
        return v1
    raise FileNotFoundError(f"sem cache publicado de {split} (manifesto {stream_manifest_path(split)})")


def _sweep_stream_files(split, keep):
    """Apaga os arquivos de publicação de `split` fora de `keep`, os nomes que o manifesto cita.

    Só é chamada depois de o `os.replace` do manifesto voltar, com os nomes que esta execução
    acabou de publicar: o conjunto citado é sabido sem reler o manifesto, e nenhuma falha de
    leitura vira "nada publicado". Leva a geração trocada e as sobras de tentativas que falharam
    ou morreram (shards, `.emb.npz` e temporários do manifesto). Só mexe nos nomes do split.

    Pressupõe um único publicador por `work/`, e a republicação pressupõe os leitores do split
    encerrados: a varredura apaga tudo do split que não é a geração recém-publicada. Duas
    chamadas de `streams()` ao mesmo tempo no mesmo `work/` apagam os arquivos uma da outra, e
    um `_LazyShards` aberto antes da troca perde os shards que lê; as duas terminam em
    `FileNotFoundError`. O fluxo planejado não tem nenhuma das duas sobreposições: o
    `run_all.sh` roda `train`, `eval` e `sample` em sequência, e os `gen --part` terminam antes
    do `train`.
    """
    prefix = f"stream_{split}_"
    for n in os.listdir(path("work")):
        if (n.startswith(prefix) and n not in keep) or n.startswith(f"stream_{split}.json.tmp"):
            try:
                os.remove(path("work", n))
            except OSError:
                pass


def write_stream_shards(split, x, events, texts, sources, small):
    """Grava o áudio em shards e depois seus embeddings, com os eventos em tempo do stream inteiro.

    Cada geração tem nomes exclusivos (`stream_<split>_<geração>_<i>.npz`): nenhum arquivo de
    um manifesto já publicado é reescrito. Só o manifesto (`stream_<split>.json`, trocado por
    `os.replace`, por último) publica o conjunto novo, e só então a geração velha é apagada.

    Nenhum caminho de falha apaga arquivo. Uma interrupção antes da troca do manifesto deixa sem
    referência o que esta tentativa gravou (shards, `.emb.npz`, o temporário do manifesto), e o
    manifesto segue como estava: cita a geração anterior, ou não existe numa primeira
    publicação. Uma interrupção depois da troca efetiva, antes de a varredura terminar, deixa o
    manifesto citando a geração nova; sem referência fica o que a varredura não chegou a apagar:
    a geração anterior e as sobras de tentativas mais antigas.
    Nos dois casos nenhum leitor vê esses arquivos, e a publicação seguinte que termina bem
    remove os que ficaram sem referência. Assim o manifesto em disco, quando existe, sempre cita
    uma geração inteira, a anterior ou a nova.
    """
    max_n = stream_shard_seconds(small)
    parts = audio_shards(x, max_n)
    hours = len(x) / SR / 3600
    starts, off = [], 0
    for p in parts:
        starts.append(off)
        off += len(p)
    os.makedirs(path("work"), exist_ok=True)
    gen = uuid.uuid4().hex[:12]
    names = [f"stream_{split}_{gen}_{i}.npz" for i in range(len(parts))]
    files = [path("work", n) for n in names]
    man = stream_manifest_path(split)
    mtmp = f"{man}.tmp{os.getpid()}"
    for i, p in enumerate(parts):
        a, b = starts[i], starts[i] + len(p)
        ev = [e for e in events if a <= int(round(e[1] * SR)) < b]
        tx = [t for e, t in zip(events, texts) if a <= int(round(e[1] * SR)) < b]
        src = [(max(s, a / SR), min(e, b / SR), name_)
               for s, e, name_ in sources if min(e, b / SR) > max(s, a / SR)]
        np.savez(files[i], x=p, offset=a, events=json.dumps(ev), texts=json.dumps(tx),
                 sources=json.dumps(src), hours=hours)
    shards = load_audio_shards(files)
    emb, times = stream_embeddings_shards(shards)
    del shards  # solta o que o leitor abriu antes de reescrever os arquivos
    # Cada quadro mora no shard que contém o fim do seu áudio; a série juntada fica na ordem do tempo.
    idx = np.searchsorted(np.array(starts), times * SR, side="right") - 1
    idx = np.clip(idx, 0, len(parts) - 1)
    for i, fn in enumerate(files):
        d = np.load(fn)
        next_tmp = f"{fn}.emb.npz"
        np.savez(next_tmp, x=d["x"], offset=d["offset"], events=d["events"], texts=d["texts"],
                 sources=d["sources"], hours=d["hours"], emb=emb[idx == i].astype(np.float16),
                 times=times[idx == i])
        os.replace(next_tmp, fn)
    with open(mtmp, "w", encoding="utf-8") as f:
        json.dump(names, f, ensure_ascii=False)
    # O manifesto é o último arquivo trocado: antes dele, o conjunto novo não existe para o leitor.
    os.replace(mtmp, man)
    _sweep_stream_files(split, set(names))  # a geração anterior já não é lida por ninguém
    return files


def _npy_header(f):
    """(forma, tipo, quantos bytes o cabeçalho ocupa) do começo de um `.npy` aberto em binário."""
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
    else:
        shape, fortran, dtype = np.lib.format._read_array_header(f, version)
    return shape, dtype, f.tell()


def _shard_header(fn, key="x"):
    """(forma, tipo) do membro `key` de um `.npz`, sem ler o áudio dele."""
    import zipfile
    with zipfile.ZipFile(fn) as z, z.open(f"{key}.npy") as f:
        shape, dtype, _ = _npy_header(f)
    return shape, dtype


def _shard_read(path_, key, a, b):
    """Lê [a, b) amostras do membro `key` de um `.npz`, sem materializar o membro inteiro.

    `np.load(..., mmap_mode="r")` não ajuda: o áudio de um `.npz` vem como `ndarray`
    materializado. Aqui o zip é aberto e só a fatia pedida é lida; o `savez` guarda o membro
    sem compressão, então a fatia é um deslocamento no arquivo, sem ler o prefixo.
    """
    import zipfile
    with zipfile.ZipFile(path_) as z, z.open(f"{key}.npy") as f:
        # O cabeçalho do `.npy` tem tamanho variável: lê só ele para achar o início do áudio.
        _, dtype, header = _npy_header(f)
        start = header + a * dtype.itemsize
        f.seek(start)
        raw = f.read((b - a) * dtype.itemsize)
    return np.frombuffer(raw, dtype=dtype)


def load_audio_shards(paths):
    """Abre os shards sem carregar o áudio: só o tamanho, o deslocamento e o caminho.

    O áudio é lido sob demanda por `read_span`, que descomprime só o intervalo pedido. Assim o
    leitor não retém os shards inteiros na memória.
    """
    out = []
    for fn in paths:
        shape, _ = _shard_header(fn, "x")
        with np.load(fn) as d:
            offset = int(d["offset"])
        out.append({"path": fn, "n": int(shape[0]), "offset": offset})
    out.sort(key=lambda s: s["offset"])
    return out


def read_span(shards, a, b, read=None):
    """Lê [a, b) em amostras do stream inteiro, em ordem, dos shards que o contêm."""
    read = read or _shard_read
    out = []
    for s in shards:
        off, n = int(s["offset"]), int(s["n"])
        lo, hi = max(a, off) - off, min(b, off + n) - off
        if hi > lo:
            out.append(read(s["path"], "x", lo, hi))
    return np.concatenate(out) if out else np.zeros(0, np.int16)


def _stream_chunk_with(job, embed):
    seg, a, s = job
    e = embed(seg)
    end = a + 160 * (76 + 8 * np.arange(len(e)))  # fim do áudio de cada quadro
    keep = (end > s) | (a == 0)
    return e[keep], end[keep]


def _stream_chunk(job):
    return _stream_chunk_with(job, lambda seg: features(ncpu=1)._get_embeddings(seg))


def _stream_jobs(n, chunk, warm, phase, span):
    """Os lotes da passada inteira, entregues sob demanda (o `phase` é pulado uma vez).

    É um gerador: nenhum lote é lido antes de quem o consome pedi-lo.
    """
    for s in range(0, n, chunk):
        a = max(0, s - warm)
        yield (span(phase + a, phase + min(s + chunk, n)), a, s)


def stream_embeddings(F, x, chunk=120 * SR, warm=4 * SR, phase=160,
                      workers=int(os.environ.get("WW_STREAM_WORKERS", 3)), embed=None):
    """Embeddings do stream inteiro em pedaços paralelos; devolve (quadros, tempo do fim de cada quadro).

    `phase`: o streaming do openWakeWord (blocos de 80 ms) fica 160 amostras (1 quadro de mel) à
    frente do lote que começa na amostra 0; deslocado assim, o lote bate com ele (mediana 0,02 em
    valores ~13, medido). Sem isso a escolha de limiar na validação veria outra fase que o celular.
    """
    from concurrent.futures import ProcessPoolExecutor
    n = len(x) - phase
    if workers <= 1 or embed is not None:
        emb = embed or (lambda seg: features(ncpu=1)._get_embeddings(seg))
        jobs = _stream_jobs(n, chunk, warm, phase, lambda a, b: x[a:b])
        parts = [_stream_chunk_with(j, emb) for j in jobs]
    else:
        # NÃO encurtar o pedaço: com 12 s o embedding já sai diferente da passada inteira (medido) e só os
        # 120 s foram conferidos contra o streaming de verdade. A memória do ONNX cresce com a entrada:
        # 6 processos de 120 s estouraram 8 GB, por isso menos processos aqui.
        # processo novo por pedaço: o processo que fica vai juntando memória (medido 1,85 GB cada)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
            jobs = _stream_jobs(n, chunk, warm, phase, lambda a, b: x[a:b])
            parts = list(_map_window(ex, _stream_chunk, jobs, 2 * workers))
    return np.concatenate([e for e, _ in parts]), (np.concatenate([t for _, t in parts]) + phase) / SR


def _map_window(ex, fn, jobs, window):
    """`ex.map` com no máximo `window` jobs submetidos de cada vez; os resultados saem em ordem.

    O `map` do executor submete todos os jobs antes do primeiro resultado, e cada job carrega o
    áudio do seu lote. Aqui um job novo só é pedido ao gerador quando um resultado é consumido,
    então o áudio em trânsito fica limitado à janela, e não ao stream inteiro.
    """
    jobs = iter(jobs)
    pend = collections.deque(ex.submit(fn, j) for j in itertools.islice(jobs, window))
    while pend:
        res = pend.popleft().result()
        pend.extend(ex.submit(fn, j) for j in itertools.islice(jobs, 1))
        yield res


def stream_embeddings_shards(shards, chunk=120 * SR, warm=4 * SR, phase=160,
                             workers=int(os.environ.get("WW_STREAM_WORKERS", 3)), embed=None,
                             read=None):
    """A mesma passada, lendo cada lote dos shards que o contêm (nenhum shard guarda prefixo)."""
    from concurrent.futures import ProcessPoolExecutor
    n = sum(int(s["n"]) for s in shards) - phase
    span = lambda a, b: read_span(shards, a, b, read=read)
    if workers <= 1 or embed is not None:
        emb = embed or (lambda seg: features(ncpu=1)._get_embeddings(seg))
        parts = [_stream_chunk_with(j, emb) for j in _stream_jobs(n, chunk, warm, phase, span)]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
            parts = list(_map_window(ex, _stream_chunk, _stream_jobs(n, chunk, warm, phase, span),
                                     2 * workers))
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


def model_scores(x, onnx_fn, scorer=None):
    """O caminho do celular: `openwakeword.Model` em blocos de 80 ms."""
    n = len(x) // FRAME
    if scorer is not None:
        sc = np.asarray(scorer(x), np.float32)[:n]
        return sc, (np.arange(len(sc)) + 1) * FRAME / SR
    from openwakeword.model import Model
    m = Model(wakeword_models=[onnx_fn], inference_framework="onnx")
    key = list(m.models.keys())[0]
    sc = np.zeros(n, np.float32)
    for i in range(n):
        sc[i] = m.predict(x[i * FRAME: (i + 1) * FRAME])[key]
    return sc, (np.arange(n) + 1) * FRAME / SR


def _model_job(job):
    x, onnx_fn, skip, scorer = job
    return model_scores(x, onnx_fn, scorer)[0][skip:]


def model_scores_par(x, onnx_fn, seg=1800 * SR, warm=12 * SR, workers=WORKERS, scorer=None):
    """model_scores em pedaços paralelos; cada um começa `warm` antes (os buffers do Model guardam ~10 s)."""
    from concurrent.futures import ProcessPoolExecutor
    assert seg % FRAME == 0 and warm % FRAME == 0
    jobs = ((x[max(0, s - warm): s + seg], onnx_fn, (s - max(0, s - warm)) // FRAME, scorer)
            for s in range(0, len(x), seg))
    if workers <= 1 or scorer is not None:
        sc = np.concatenate([_model_job(j) for j in jobs])
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            sc = np.concatenate(list(_map_window(ex, _model_job, jobs, 2 * workers)))
    return sc, (np.arange(len(sc)) + 1) * FRAME / SR


def _model_jobs_shards(shards, seg, warm, onnx_fn, scorer, read=None):
    """Os lotes do `Model`, um de cada vez: nenhum áudio é lido antes de o lote ser pedido."""
    total = sum(int(s["n"]) for s in shards)
    for s in range(0, total, seg):
        a = max(0, s - warm)
        yield (read_span(shards, a, s + seg, read=read), onnx_fn, (s - a) // FRAME, scorer)


def model_scores_shards(shards, onnx_fn, seg=1800 * SR, warm=12 * SR, workers=WORKERS, scorer=None,
                        read=None):
    """A passada do `Model` lendo cada lote dos shards, com os mesmos grids da passada inteira.

    Os lotes saem de um gerador: só o áudio de um lote (no caminho paralelo, o de uma janela
    de `2 * workers` lotes) fica em memória por vez, em vez da lista inteira de lotes de áudio.
    """
    from concurrent.futures import ProcessPoolExecutor
    assert seg % FRAME == 0 and warm % FRAME == 0
    jobs = _model_jobs_shards(shards, seg, warm, onnx_fn, scorer, read=read)
    if workers <= 1 or scorer is not None:
        sc = np.concatenate([_model_job(j) for j in jobs])
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            sc = np.concatenate(list(_map_window(ex, _model_job, jobs, 2 * workers)))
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


def _fa_by_source(sources, events, dur_h, listen_h, alarm_times, fa_sent, tol):
    """Alarmes e horas de escuta por fonte; a soma fecha o total do placar.

    Com `sources` (os trechos de áudio do stream), a escuta de cada fonte é a duração dela menos
    as janelas da palavra e das parecidas que caem nela. Sem isso, o cache v1, só há o total:
    a fonte `real` leva a fala real e `tts` leva as frases comuns e os alarmes delas.
    """
    dur_s = dur_h * 3600
    if sources is None:
        tts_h = sum(min(dur_s, e + tol) - max(0.0, s) for k, s, e, _ in events if k == "sent") / 3600
        tts_h = max(0.0, min(tts_h, listen_h))
        per = {"real": {"alarms": len(alarm_times), "listen_h": listen_h - tts_h},
               "tts": {"alarms": fa_sent, "listen_h": tts_h}}
    else:
        spans = []
        for a, b, name in sources:
            a, b = max(0.0, float(a)), min(dur_s, float(b))
            if b > a:
                spans.append((a, b, name))
        if not spans:
            spans = [(0.0, dur_s, "real")]
        ordered = sorted(spans)  # (a, b, fonte), em ordem de tempo
        starts = [a for a, _, _ in ordered]
        listen = {}
        for a, b, name in ordered:
            listen[name] = listen.get(name, 0.0) + (b - a)
        # Tira as janelas da palavra/parecida que caem em cada fonte, só pelas fontes vizinhas.
        for kind, s, e, _ in events:
            if kind == "sent":
                continue  # a frase comum é fonte própria e escuta; só palavra/parecida sai
            ws, we = s, e + tol
            i = max(0, bisect.bisect_right(starts, ws) - 1)
            while i < len(ordered) and ordered[i][0] < we:
                a, b, name = ordered[i]
                ov = min(b, we) - max(a, ws)
                if ov > 0:
                    listen[name] -= ov
                i += 1
        per = {name: {"alarms": 0, "listen_h": max(0.0, sec) / 3600}
               for name, sec in listen.items()}

        def at(t):
            i = bisect.bisect_right(starts, t) - 1
            return ordered[i][2] if i >= 0 and t <= ordered[i][1] else ordered[-1][2]
        for t in alarm_times:
            name = at(float(t))
            per.setdefault(name, {"alarms": 0, "listen_h": 0.0})["alarms"] += 1
        per.setdefault("tts", {"alarms": 0, "listen_h": 0.0})["alarms"] += fa_sent
    out = {}
    for name, d in per.items():
        h, a = float(d["listen_h"]), int(d["alarms"])
        if h > 0:
            lo, hi = fa_ci(a, h)
            rate = a / h
        else:
            lo = hi = rate = 0.0
        out[name] = {"alarms": a, "listen_h": h, "fa_per_h": rate, "lo": lo, "hi": hi}
    return out


def score_stream(sc, times, events, dur_h, thr, tol=1.0, patience=1, sources=None):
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
            "listen_h": listen_h, "fa_by_source": _fa_by_source(sources, events, dur_h, listen_h,
                                                               list(trig[~used]), fa_sent, tol),
            "fa_real_speech": fa, "fa_tts_sentences": fa_sent, "hard_neg_fired": hit["neg"] / max(tot["neg"], 1),
            "n_pos": tot["pos"], "n_hard_neg": tot["neg"], "n_sent": tot["sent"], "hours": dur_h}


THRS = [round(t, 2) for t in np.arange(0.3, 0.96, 0.05)] + [0.97, 0.98, 0.99, 0.995]


def load_stream(split, with_x=False):
    """Lê o stream dos shards e junta as séries na ordem do tempo; o cache v1 (um arquivo) também vale."""
    paths = stream_shard_files(split)
    if not paths:
        fn = path("work", f"stream_{split}.npz")
        if not os.path.exists(fn):
            raise FileNotFoundError(fn)
        d = np.load(fn)
        # cache v1: sem voz e sem fontes. A ordem dos eventos não é confirmável, então o recorte
        # por voz fica indisponível; o agregado sai igual ao da base.
        return {"x": d["x"] if with_x else None, "emb": d["emb"].astype(np.float32), "times": d["times"],
                "events": normalize_events(json.loads(str(d["events"]))),
                "texts": json.loads(str(d["texts"])) if "texts" in d.files else None,
                "sources": None, "hours": float(d["hours"]), "shards": []}
    emb, times, events, texts, sources = [], [], [], [], []
    for fn in paths:
        with np.load(fn) as d:
            emb.append(d["emb"].astype(np.float32))
            times.append(d["times"])
            events += json.loads(str(d["events"]))
            texts += json.loads(str(d["texts"]))
            sources += [(a, b, n) for a, b, n in json.loads(str(d["sources"]))]
    # O áudio não é carregado: o tamanho vem do cabeçalho do `.npy` e as passadas leem
    # intervalos sob demanda.
    shards = load_audio_shards(paths)
    total = sum(int(s["n"]) for s in shards)
    return {"x": _LazyShards(shards) if with_x else None,
            "emb": np.concatenate(emb), "times": np.concatenate(times),
            "events": normalize_events(events), "texts": texts, "sources": sources,
            "hours": total / SR / 3600, "shards": paths}


class _LazyShards:
    """O áudio de um stream em shards, lido por intervalo: `x[a:b]` nunca carrega o todo."""

    def __init__(self, shards):
        self.shards = shards
        self.n = sum(int(s["n"]) for s in shards)

    def __len__(self):
        return self.n

    def __getitem__(self, key):
        if not isinstance(key, slice):
            a = int(key)
            if a < 0:
                a += self.n
            return read_span(self.shards, a, a + 1)[0]
        a, b, step = key.indices(self.n)
        if step != 1:
            # Um passo diferente leria intervalos fora de ordem; melhor falhar que devolver
            # uma série errada para uma medição.
            raise IndexError("_LazyShards só lê fatias de passo 1")
        if b <= a:
            return np.zeros(0, np.int16)
        return read_span(self.shards, a, b)


def streams(small, splits=("val", "test"), with_x=False):
    out = {}
    for split in splits:
        if not stream_shard_files(split) and not os.path.exists(path("work", f"stream_{split}.npz")):
            x, events, texts, sources = build_stream_ex(split, small,
                                                        np.random.default_rng({"val": 11, "test": 13, "fixture": 17}[split]))
            record_stream(split, write_stream_shards(split, x, events, texts, sources, small), small)
            p(f"stream {split}: {len(x) / SR / 3600:.2f} h, {len(events)} falas")
            del x
        out[split] = load_stream(split, with_x=with_x)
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


# As partes novas do treino (T25): o nome, a variável que a liga e quantas das 576 linhas de `speech` ela toma.
EXTRA_PARTS = (("musan", "WW_MUSAN_TRAIN", 64), ("mined", "WW_MINE", 128))


def train_parts():
    """As partes de work/ que o treino lê: as cinco da R0 e as partes novas com a variável em 1."""
    return ["pos", "neg", "sent", "speech", "noise"] + [k for k, env, _ in EXTRA_PARTS if os.environ.get(env) == "1"]


def train_mix(sizes):
    """Quantas linhas por parte entram nas 1.024 negativas de um lote; `sizes` é {parte: linhas}.

    O lote da R0 é 256 `neg`, 128 `sent`, 576 `speech` e 64 `noise`, nesta ordem, que é a dos sorteios. As
    partes novas com linhas tomam as delas das 576 de `speech`; vazia ou ausente, a parte fica fora do lote.
    """
    mix = {"neg": 256, "sent": 128, "speech": 576, "noise": 64}
    for k, _, n in EXTRA_PARTS:
        if sizes.get(k):
            mix[k] = n
            mix["speech"] -= n
    return mix


def mine_inputs():
    """As partes negativas de treino que o `mine` pontua, e de que o feat_mined é feito: nunca dev nem teste."""
    return [f for f in ("feat_speech.npy", "feat_sent.npy", "feat_noise.npy", "feat_musan.npy")
            if os.path.exists(path("work", f))]


def mine_windows(names, score, thr=0.5, chunk=50000):
    """As janelas das partes `names` de work/ que `score` pontua com ≥ `thr`, em float16 `(n, 16, 96)`."""
    out = []
    for n in names:
        a = np.load(path("work", n), mmap_mode="r")
        for i in range(0, len(a), chunk):
            w = np.asarray(a[i: i + chunk])
            out.append(w[np.asarray(score(w.astype(np.float32))) >= thr])
    return np.concatenate(out).astype(np.float16)


def head_scorer(fn):
    """A nota (sigmoide) da cabeça salva em `fn` para janelas float32 `(n, 16, 96)`, na CPU, como no `eval`."""
    import torch
    net = build_head()
    net.load_state_dict(torch.load(fn))
    net.eval()

    def score(x):
        with torch.no_grad():
            return torch.sigmoid(net(torch.from_numpy(x))).squeeze(1).numpy()
    return score


def cmd_mine(small):
    """R2 (T25): grava em work/feat_mined.npy as janelas negativas de treino que a cabeça de WW_MINE_HEAD
    pontua com ≥ 0,5. Zero janelas dá um arquivo vazio, e o treino segue com o lote sem mineração.
    """
    head = os.environ.get("WW_MINE_HEAD", "")
    if not os.path.isfile(head):
        raise SystemExit("BLOQUEIO: WW_MINE_HEAD precisa ser o arquivo head.pt da cabeça que minera")
    fn = path("work", "feat_mined.npy")
    if not os.path.exists(fn):  # um feat_mined que passou no drop é desta cabeça e destas partes
        np.save(fn, mine_windows(mine_inputs(), head_scorer(head)))
        record_files(["feat_mined.npy"], small)
    print(f"mine_head: {sha256_file(head)}")
    print(f"mined: {len(np.load(fn, mmap_mode='r'))}", flush=True)


def cmd_train(small):
    import torch
    torch.manual_seed(0)
    dev = device()
    st = streams(small, ("val",))["val"]  # antes das features: o stream é o pico de memória
    # fp16 como está no disco (metade da memória); cada lote vira float32 na hora
    T = {k: torch.from_numpy(np.load(path("work", f"feat_{k}.npy"))).to(dev) for k in train_parts()}
    p("treino:", {k: len(v) for k, v in T.items()})
    net = build_head().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    bce = torch.nn.BCEWithLogitsLoss()
    steps = 1500 if small else 20000
    mix = train_mix({k: len(v) for k, v in T.items()})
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
    return [score_stream(sc, times, st["events"], st["hours"], t, patience=k, sources=st.get("sources"))
            for k in PATIENCES for t in THRS]


def sha256_file(fn):
    import hashlib
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shards_sha256(split):
    return {os.path.basename(f): sha256_file(f) for f in stream_shard_files(split)}


def _source_report(fa_by_source, split):
    """Horas de escuta e falantes por fonte, sem id nenhum: só contagens."""
    src = (load_split() or {}).get(split, {}).get("sources", {})
    return {name: {"listen_h": d["listen_h"], "speakers": src.get(name, {}).get("speakers")}
            for name, d in fa_by_source.items()}


def recall_at_fa(curve):
    """O melhor ponto da curva com FA/h ≤ 0,5 e com FA/h ≤ 1,0."""
    out = {}
    for lim in (0.5, 1.0):
        ok = [r for r in curve if r["fa_per_h"] <= lim]
        out[f"fa<={lim}"] = max(ok, key=lambda r: (r["recall"], -r["thr"])) if ok else None
    return out


def _streaming_oficial(final, st, onnx_fn, thr, pat):
    """A passada do `openwakeword.Model` (80 ms) e o placar oficial do split final (teste ou fixture)."""
    t = st[final]
    p(f"{final}: {t['hours']:.2f} h; streaming de verdade (openwakeword.Model, 80 ms)…")
    t0 = time.time()
    if t["shards"]:
        msc, mtimes = model_scores_shards(load_audio_shards(t["shards"]), onnx_fn)
    else:  # cache v1, um arquivo só
        t = load_stream(final, with_x=True)
        msc, mtimes = model_scores_par(t["x"], onnx_fn)
    official = score_stream(msc, mtimes, t["events"], t["hours"], thr, patience=pat, sources=t.get("sources"))
    p(f"streaming: {time.time() - t0:.0f}s")
    return official


def cmd_eval(small):
    import torch
    onnx_fn = path("out", f"{NAME}.onnx")
    names = splits_for("eval", small, DEV_ONLY)
    final = names[-1] if len(names) > 1 else None  # o teste, o fixture (smoke) ou nada (dev-only)
    st = streams(small, tuple(names))
    net = build_head()
    net.load_state_dict(torch.load(path("out", "head.pt")))
    net.eval()
    val = curves(net, st["val"])
    best = pick(val)  # limiar + paciência escolhidos SÓ na validação
    thr, pat = (best["thr"], best["patience"]) if best else (0.99, max(PATIENCES))
    v0 = best or next((r for r in val if r["thr"] == 0.99 and r["patience"] == max(PATIENCES)), val[0])
    report = {"threshold_from_val": thr, "patience_from_val": pat, "val_at_pick": best,
              "recall_at_fa": {"val": recall_at_fa(val)}, "val_curves": val,
              "shards_sha256": {s: shards_sha256(s) for s in st},
              # o registro do que foi medido: a cabeça carregada e o ONNX da passada (T22)
              "head_sha256": sha256_file(path("out", "head.pt")), "onnx_sha256": sha256_file(onnx_fn),
              "splits": {"val": _source_report(v0["fa_by_source"], "val")}}
    tabelas = [("validação", val)]
    if final:
        test = curves(net, st[final])
        official = _streaming_oficial(final, st, onnx_fn, thr, pat)
        report[f"{final}_streaming_official"] = official
        report[f"{final}_curves_batch"] = test
        report["recall_at_fa"][final] = recall_at_fa(test)
        # o fixture usa as fontes do dev: a contagem de falantes vem do split do dev
        report["splits"][final] = _source_report(official["fa_by_source"], "val" if final == "fixture" else final)
        tabelas.append((f"{final} (lote)", test))
    if cv_enabled() and not cv_failed():
        extras = extra_streams(small, tuple(names), with_x=False)
        if extras:
            rep_ex = {}
            for split, by_kind in extras.items():
                rep_ex[split] = {}
                for kind, es in by_kind.items():
                    bsc, btimes = batch_scores(net, es["emb"], es["times"])
                    sb = score_stream(bsc, btimes, es["events"], es["hours"], thr, patience=pat, sources=es["sources"])
                    entry = {"speakers": int(es["speakers"]), "batch": sb}
                    if split == final:
                        msc, mtimes = model_scores_shards(es["shards"], onnx_fn)
                        entry["streaming_official"] = score_stream(
                            msc, mtimes, es["events"], es["hours"], thr, patience=pat, sources=es["sources"]
                        )
                    rep_ex[split][kind] = entry
            report["extra_streams"] = rep_ex
    json.dump(report, open(path("out", "report.json"), "w"), indent=1)
    for name, cv in tabelas:
        print(f"\n{name}: paciência limiar  recall  FA/h  parecidas")
        for r in cv:
            if r["thr"] in (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995):
                print(f"  {r['patience']}  {r['thr']:.3f}   {r['recall'] * 100:5.1f}%  {r['fa_per_h']:6.2f}  {r['hard_neg_fired'] * 100:5.1f}%")
    if "extra_streams" in report:
        for split, by_kind in report["extra_streams"].items():
            for kind, entry in by_kind.items():
                r = entry.get("streaming_official", entry["batch"])
                print(f"extra {split} {kind}: speakers {entry['speakers']}, recall {r['recall'] * 100:.1f}%, "
                      f"{r['fa_per_h']:.2f} FA/h em {r['hours']:.2f} h")
    if not final:
        return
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


# ---------------------------------------------------------------- bench e manifesto (T23)
WARM = 26  # quadros até as janelas do mel e do embedding terem só áudio de verdade (o mesmo `WARM` do export_tflite.py)
BENCH_S, BENCH_SMALL_S = 600, 300  # o áudio cronometrado; o shard do small tem 360 s


def bench_seconds(small):
    return BENCH_SMALL_S if small else BENCH_S


def bench_audio(small, dev_only):
    """Os `bench_seconds` s do começo do shard 0 do split final (teste; fixture no smoke; dev com `--dev-only`).

    Shard mais curto que o pedido para com o nome dele: um bench mais curto não é o bench.
    """
    split = splits_for("eval", small, dev_only)[-1]
    fn = stream_shard_path(split, 0)
    n, need = _shard_header(fn, "x")[0][0], bench_seconds(small) * SR
    if n < need:
        sys.exit(f"bench: {os.path.basename(fn)} tem {n / SR:.1f} s, e o bench pede {bench_seconds(small)} s")
    return _shard_read(fn, "x", 0, need)


def time_blocks(x, onnx_fn):
    """O tempo, em s, de cada `predict` de 80 ms do `openwakeword.Model`, com um núcleo só (`ncpu=1`)."""
    from openwakeword.model import Model
    m = Model(wakeword_models=[onnx_fn], inference_framework="onnx", ncpu=1)
    out = []
    for i in range(len(x) // FRAME):
        blk = x[i * FRAME: (i + 1) * FRAME]
        t0 = time.perf_counter()
        m.predict(blk)
        out.append(time.perf_counter() - t0)
    return out


def block_stats(times, warm=WARM):
    """p50, p95, média (ms) e RTF (média ÷ 80 ms) dos tempos em s, sem os `warm` quadros do começo."""
    t = np.asarray(times[warm:], np.float64) * 1000
    if len(t) == 0:
        sys.exit(f"bench: {len(times)} quadros não passam dos {warm} de aquecimento")
    return {"blocks": len(t), "p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
            "mean_ms": float(t.mean()), "rtf": float(t.mean() / (1000 * FRAME / SR))}


def head_params():
    return sum(q.numel() for q in build_head().parameters())


def _need(fn):
    if not os.path.exists(fn):
        sys.exit(f"falta {fn}")
    return fn


def write_manifest():
    """`out/wake.json`: o que um runtime no estilo openWakeWord precisa para carregar a cabeça.

    Os nomes são soltos porque o `save()` do run_all.sh copia os três ONNX para a mesma pasta.
    """
    rep = json.load(open(_need(path("out", "report.json")), encoding="utf-8"))
    for k in ("threshold_from_val", "patience_from_val"):
        if k not in rep:
            sys.exit(f"{path('out', 'report.json')} não tem {k}")
        if isinstance(rep[k], bool) or not isinstance(rep[k], (int, float)):
            sys.exit(f"{path('out', 'report.json')}: {k} tem que ser número")
    if f"{NAME}.onnx" in ("melspectrogram.onnx", "embedding_model.onnx"):
        sys.exit(f"{NAME}.onnx tem o nome de um modelo base: o save() copiaria um por cima do outro")
    files = {f"{NAME}.onnx": path("out", f"{NAME}.onnx"), "melspectrogram.onnx": path("models", "melspectrogram.onnx"),
             "embedding_model.onnx": path("models", "embedding_model.onnx")}
    sha = {name: sha256_file(_need(fn)) for name, fn in files.items()}
    man = {"format": "openwakeword-onnx/1", "sample_rate": SR, "block_samples": FRAME, "head": f"{NAME}.onnx",
           "melspec": "melspectrogram.onnx", "embedding": "embedding_model.onnx",
           "threshold": rep["threshold_from_val"], "patience": rep["patience_from_val"], "warmup_blocks": WARM,
           "phrase": POS_TEXTS[0], "sha256": sha}
    with open(path("out", "wake.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)


def _model_sizes():
    """Os bytes de cada arquivo que existe: a cabeça, os dois modelos de features em ONNX e os TFLite."""
    cands = [path("out", f"{NAME}.onnx"), path("models", "melspectrogram.onnx"), path("models", "embedding_model.onnx"),
             path("out", f"{NAME}_head.tflite"), path("models", "melspectrogram_1760.tflite"),
             path("models", "embedding_model.tflite")]
    return {os.path.basename(f): os.path.getsize(f) for f in cands if os.path.exists(f)}


def cmd_bench(small):
    write_manifest()  # antes de medir: um arquivo que falta para o run sem gastar o cronômetro
    x = bench_audio(small, DEV_ONLY)
    p(f"bench: {len(x) / SR:.0f} s, {len(x) // FRAME} quadros de 80 ms, 1 thread")
    res = block_stats(time_blocks(x, path("out", f"{NAME}.onnx")))
    res.update({"threads": 1, "head_params": head_params(), "bytes": _model_sizes()})
    with open(path("out", "bench.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    p(f"bench: p50 {res['p50_ms']:.2f} ms, p95 {res['p95_ms']:.2f} ms, média {res['mean_ms']:.2f} ms, RTF {res['rtf']:.4f}")


# ---------------------------------------------------------------- proveniência dos arquivos de work/
PROV_FILE = "provenance.json"
# as formas oficiais do teste: o fim do nome vem depois de `.` ou `_`, e `stream_testing.npz` fica de fora
_TEST_ARTIFACT = re.compile(r"^(clips_[a-z]+_test|stream_test)[._]")
_CLIPS = re.compile(r"^clips_(pos|neg|sent)_(train|val)(\.p\d+of\d+)?\.npz$")
_CLONE_CLIPS = re.compile(r"^clips_(pos|neg)_(train|val)_clone(\.p\d+of\d+)?\.npz$")
_DEV_STREAM = re.compile(r"^stream_(val|fixture)(\.json|_[0-9a-f]+_\d+\.npz)$")
_DEV_EXTRA = re.compile(r"^stream_(val|fixture)_extra_(\d+)\.npz$")
_ARTIFACT = re.compile(r"^(clips_.+\.npz|feat_.+\.npy|stream_.+)$")


def is_test_artifact(name):
    """Os artefatos oficiais do teste (protocolo): clipes, stream base (shards, manifesto, o `.npz` da
    v1, temporários) e streams suplementares. Um critério só para empacotar, barrar e isentar do drop."""
    return bool(_TEST_ARTIFACT.match(os.path.basename(name)))


def _files_sha(pattern, skip=()):
    names = sorted(os.path.basename(f) for f in glob.glob(path("work", pattern)))
    return {n: sha256_file(path("work", n)) for n in names if not any(k in n for k in skip)}


def _dev_clips():
    """Os clipes do dev de que o stream base é feito; um `_clone` nunca entra (tabela da T22)."""
    out = {}
    for kind in ("pos", "neg", "sent"):
        out.update(_files_sha(f"clips_{kind}_val*.npz", skip=("_clone",)))
    return out


def provenance_values(name, small):
    """Os valores de que o arquivo `name` de work/ é feito (tabela da T22), ou `None` sem regra."""
    sp = load_split() or {}
    readers = sp.get("train_readers")
    m = _CLIPS.match(name)
    if m:
        n = dict(zip(("pos", "neg", "sent"), clip_counts(m.group(2), small)))[m.group(1)]
        return {"voices": [f"{k}:{v}" for k, v in speakers(m.group(2))], "n": n}
    mc = _CLONE_CLIPS.match(name)
    if mc:
        if not clone_enabled():
            return None
        ckind, csplit = mc.group(1), mc.group(2)
        n_spk = (SMALL_CLONE_SPEAKERS if small else CLONE_SPEAKERS)[csplit]
        per = clone_clip_counts(csplit, small)[0 if ckind == "pos" else 1]
        if n_spk <= 0 or per <= 0:
            return None
        return {"clone": True, "seed": CLONE_SEED, "speakers": n_spk, "per_speaker": per}
    if name == "feat_speech.npy":
        return {"train_readers": readers, "mls_train_files": os.environ.get("WW_MLS_TRAIN_FILES", "")}
    if name in ("feat_pos.npy", "feat_neg.npy"):
        d = {"clips": _files_sha(f"clips_{name[5:8]}_train*.npz"), "train_readers": readers,
             "end_jitter": os.environ.get("WW_END_JITTER", "")}
        if clone_enabled():
            d["clone"] = 1
        return d
    if name == "feat_sent.npy":
        return {"clips": _files_sha("clips_sent_train*.npz")}
    if name == "feat_noise.npy":
        return {}
    if name == "feat_musan.npy":
        return {"musan": [sp.get(s, {}).get("musan") for s in ("val", "test")],
                "musan_train": os.environ.get("WW_MUSAN_TRAIN", "")}
    if name == "feat_mined.npy":
        head = os.environ.get("WW_MINE_HEAD", "")
        return {"mine_head": sha256_file(head) if head and os.path.exists(head) else head}
    if _DEV_STREAM.match(name):
        return {"dev": sp.get("val"), "clips": _dev_clips()}
    me = _DEV_EXTRA.match(name)
    if me:
        split_e, idx_e = me.group(1), int(me.group(2))
        base_e = "val" if split_e == "fixture" else split_e
        if idx_e == 0:
            return {"kind": "clone", "clones": _files_sha(f"clips_*_{base_e}_clone*.npz")} if clone_enabled() else None
        if idx_e == 1:
            return {"kind": "common_voice", "seed": CLONE_SEED, "small": bool(small)} if cv_enabled() else None
        return None
    return None


def provenance_from(name):
    """Os arquivos de work/ de que `name` é feito: se algum cair, ele cai junto."""
    if name in ("feat_pos.npy", "feat_neg.npy"):
        return sorted(_files_sha(f"clips_{name[5:8]}_train*.npz"))
    if name == "feat_sent.npy":
        return sorted(_files_sha("clips_sent_train*.npz"))
    if name == "feat_mined.npy":
        return mine_inputs()
    if _DEV_STREAM.match(name):
        return sorted(_dev_clips())
    me = _DEV_EXTRA.match(name)
    if me and int(me.group(2)) == 0:
        base_e = "val" if me.group(1) == "fixture" else me.group(1)
        return sorted(_files_sha(f"clips_*_{base_e}_clone*.npz"))
    return []


def _read_prov(fn):
    try:
        with open(fn, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _update_prov(mutate):
    """Lê, muda e troca `work/provenance.json` sob trava: os `gen --part` gravam juntos.

    A trava é um `flock` na própria pasta, e assim work/ não ganha arquivo extra.
    """
    import fcntl
    os.makedirs(path("work"), exist_ok=True)
    fd = os.open(path("work"), os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        fn = path("work", PROV_FILE)
        rec = {k: v for k, v in _read_prov(fn).items() if os.path.exists(path("work", k))}
        mutate(rec)
        tmp = f"{fn}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
        os.replace(tmp, fn)
    finally:
        os.close(fd)


def record_provenance(names, values, built_from=()):
    """Anota, para cada arquivo de `names`, os valores de que ele é feito e o sha256 dele.

    `built_from` são os arquivos de work/ de que ele é feito: o registro guarda o sha256 de cada um (`from`),
    porque o nome, por si só, não diz se o insumo ainda é o mesmo.

    Artefato oficial do teste não ganha registro: ele vai para o `test.tar`, e quem o restaura
    confere o sha256 do `report.json` da R0, não estes registros.
    """
    de = {f: sha256_file(path("work", f)) for f in sorted(built_from)}

    def mutate(rec):
        for n in names:
            if not is_test_artifact(n):
                rec[n] = {"values": values, "sha256": sha256_file(path("work", n)), "from": de}
    _update_prov(mutate)


def record_files(names, small):
    for n in names:
        vals = provenance_values(n, small)
        if vals is not None:
            record_provenance([n], vals, provenance_from(n))


def record_stream(split, files, small):
    """Registra o manifesto e os shards que `write_stream_shards` acabou de publicar.

    O registro vem depois da publicação: se ela cair no meio, ficam os arquivos sem registro,
    e o `drop` do próximo cache os apaga. O teste não tem registro (`record_provenance`).
    """
    man = os.path.basename(stream_manifest_path(split))
    vals = provenance_values(man, small)
    if vals is not None:
        record_provenance([os.path.basename(f) for f in files] + [man], vals, provenance_from(man))


def stale_files(records, present, expected, sha_of, groups=()):
    """Os arquivos de `present` que o cache não pode reaproveitar, por esta ordem de razões:

    sem registro, valores diferentes dos desta execução, sha256 diferente do registrado, e tudo
    o que foi feito de um arquivo que caiu, que sumiu ou que tem outro sha256 que o registrado (`from`: cada
    insumo com o sha256 dele; um registro só com nomes não prova nada). Um stream cai inteiro: o manifesto e
    os shards que ele cita formam um grupo.
    """
    shas = {}

    def sha(n):  # o sha256 dos arquivos grandes é calculado só na primeira consulta
        if n not in shas:
            shas[n] = sha_of(n)
        return shas[n]

    def insumos(n):
        de = records.get(n, {}).get("from") or {}
        return de if isinstance(de, dict) else dict.fromkeys(de)

    drop = set()
    for n in present:
        rec = records.get(n)
        vals = expected(n)
        if rec is None or vals is None or rec["values"] != vals or rec["sha256"] != sha(n):
            drop.add(n)
    while True:
        antes = len(drop)
        for g in groups:
            if drop & set(g):
                drop |= set(g)
        for n in present:
            if n not in drop and any(i in drop or i not in present or want is None or sha(i) != want
                                     for i, want in insumos(n).items()):
                drop.add(n)
        if len(drop) == antes:
            return sorted(drop)


def cmd_drop(small):
    """Apaga de work/ o que o cache restaurado não pode dar a esta execução; imprime `cache_drop: <nomes>`.

    Roda depois do `data` (que regrava o split e a lista de leitores) e antes do `gen`. O `gen` e o
    `feats` já pulam o que existe, então refazem só o que caiu. Artefatos do teste ficam de fora:
    quem os restaura confere o sha256 contra o `report.json` da R0.
    """
    os.makedirs(path("work"), exist_ok=True)
    present = sorted(n for n in os.listdir(path("work")) if _ARTIFACT.match(n) and not is_test_artifact(n))
    # O grupo de um stream é o manifesto e os shards do split, pelo nome: um manifesto ilegível não esconde
    # os shards, e eles caem com ele.
    groups = [[n] + [x for x in present if re.match(rf"^stream_{n[len('stream_'):-len('.json')]}_[0-9a-f]+_\d+\.npz$", x)]
              for n in present if re.match(r"^stream_[a-z]+\.json$", n)]
    drop = stale_files(_read_prov(path("work", PROV_FILE)), present, lambda n: provenance_values(n, small),
                       lambda n: sha256_file(path("work", n)), groups)
    for n in drop:
        os.remove(path("work", n))
    _update_prov(lambda rec: [rec.pop(n, None) for n in drop])
    print("cache_drop: " + " ".join(drop))
    return drop


# ---------------------------------------------------------------- o que cada tar leva e o que se confere
_STREAM_BASE = re.compile(r"^stream_([a-z]+)[._]")
_STREAM_EXTRA = re.compile(r"^stream_[a-z]+_extra_\d+\.npz$")


def _published_names(split, present):
    """Os shards que o manifesto do split cita, se ele publica: legível, com nomes de shard e todos presentes.

    É a regra de `stream_shard_files`, sobre a lista de nomes. Qualquer outra coisa (manifesto
    ausente, ilegível, vazio, com caminho, citando shard de outro split ou arquivo que falta) não
    publica nada.
    """
    man = f"stream_{split}.json"
    if man not in present:
        return None
    try:
        with open(path("work", man), encoding="utf-8") as f:
            names = json.load(f)
    except (OSError, ValueError):
        return None
    if not manifest_names_ok(split, names) or not all(n in present for n in names):
        return None
    return names


def cache_members(kind):
    """Os arquivos de work/ de `work.tar` (kind `work`) ou de `test.tar` (kind `test`).

    Cada stream base leva o manifesto e só os shards que ele cita: geração sem referência,
    `.emb.npz` e temporários de publicação interrompida ficam de fora dos dois tars. O arquivo
    único do cache v1 vale quando é o único cache publicado do split. Os demais arquivos seguem a
    divisão do teste (`is_test_artifact`): o oficial vai só no `test.tar`.
    """
    if not os.path.isdir(path("work")):
        return []
    present = {n for n in os.listdir(path("work")) if os.path.isfile(path("work", n)) and ".tmp" not in n and not n.startswith(".")}
    out, splits = [], set()
    for n in sorted(present):
        m = _STREAM_BASE.match(n)
        if m and not _STREAM_EXTRA.match(n):
            splits.add(m.group(1))
        elif (kind == "test") == is_test_artifact(n):
            out.append(n)
    for split in sorted(splits):
        names = _published_names(split, present)
        group = ([f"stream_{split}.json"] + names if names
                 else [f"stream_{split}.npz"] if f"stream_{split}.npz" in present else [])
        if group and (kind == "test") == is_test_artifact(group[0]):
            out += group
    return sorted(out)


_CACHE_SPLITS = {"work": ("val", "fixture"), "dev": ("val", "fixture"), "test": ("test",)}  # o tar e a flag
_MAN_MAX = 1 << 20  # um manifesto tem poucas linhas: maior que isto não é manifesto


def _read_report(folder):
    """O `report.json` da pasta de origem como dict, ou `None` se não existe, não é JSON ou não é um objeto."""
    try:
        with open(os.path.join(folder, "report.json"), encoding="utf-8") as f:
            rep = json.load(f)
    except (OSError, ValueError):
        return None
    return rep if isinstance(rep, dict) else None


def _split_problems(kind, split, rep, got, v1, sha_of, small):
    """O que difere, para um split, entre o que foi restaurado e o que o `report.json` da origem lista.

    `got` são os nomes que o manifesto do split publica, na ordem (`[]` sem manifesto que publique); `v1` diz
    se o arquivo único do cache v1 (`stream_<split>.npz`) está lá; `sha_of(nome)` é o sha256 do shard restaurado.
    Um split exigido (o `val`, o `fixture` do smoke, o `test` do `WW_TEST_CACHE`) tem que ter a lista de shards
    no report. O cache v1 não tem: o report lista `{}`, o split conta como não listado e é recusado, no dev e
    no teste. Sem hash por shard não há o que conferir, e o `drop` apagaria o arquivo (ele não tem registro de
    proveniência). Um split que o report não lista só pode estar ausente. Os dois lados (o tar, antes de
    extrair; o work/, antes do eval) usam esta mesma conferência, e a lista é comparada como lista: a ordem
    do manifesto é parte dela.
    """
    listed = rep.get("shards_sha256")
    want = listed.get(split) if isinstance(listed, dict) else None
    if not want:  # ausente, `{}` (cache v1) ou nulo
        if kind == "test" or split in splits_for("eval", small, DEV_ONLY):
            return [f"o report não lista os shards de {split} (o cache v1 não tem hash por shard)"]
        return [f"{split}: há stream e o report não lista os shards dele"] if got or v1 else []
    if not isinstance(want, dict):
        return [f"{split}: a lista de shards do report não é um objeto"]
    if got != list(want):
        return [f"{split}: o manifesto publica {got}, o report lista {list(want)}"]
    return [f"{n}: sha256 diferente do que o report lista" for n in got if want[n] != sha_of(n)]


def _tar_published(t, reg, split):
    """Os nomes que o manifesto do split, dentro do tar, publica; `[]` quando ele não publica (regra de `_published_names`)."""
    man = reg.get(f"stream_{split}.json")
    if man is None or man.size > _MAN_MAX:
        return []
    try:
        names = json.load(t.extractfile(man))
    except (OSError, ValueError):
        return []
    return names if manifest_names_ok(split, names) and all(n in reg for n in names) else []


def _tar_base(name):
    """`name` é um arquivo base de stream (manifesto, shard, `.emb.npz`, v1), e não um `extra`."""
    return bool(_STREAM_BASE.match(name)) and not _STREAM_EXTRA.match(name)


def _tar_extras(reg, split, got):
    """Os arquivos base do split que estão no tar e o manifesto dele não cita (ele mesmo e `got` ficam de fora).

    `cache_members` empacota só o manifesto e o que ele cita, então o que sobra é de outra geração, um `.emb.npz`
    ou o v1 ao lado do manifesto: nada disso pode entrar em work/ só porque os citados estão certos.
    """
    return sorted(n for n in reg if _tar_base(n) and _STREAM_BASE.match(n).group(1) == split
                  and n != f"stream_{split}.json" and n not in got)


def _tar_sha256(t, member):
    import hashlib
    h = hashlib.sha256()
    f = t.extractfile(member)
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def cache_check(kind, tar, folder=None, small=False):
    """Os motivos para não extrair o tar de `kind`: ilegível, membro que não é arquivo regular de nome plano,
    nome que não é do tar (`cache_gate`) e, com a `folder` de origem, conteúdo que não é o do `report.json` dela.

    Lê só os cabeçalhos e, para a lista e os hashes, os bytes dos shards dentro do tar: nada é extraído, e o
    que se confere é o que vai entrar em work/, não o que já estava lá."""
    try:
        with tarfile.open(tar) as t:
            infos = t.getmembers()
            bad = [f"{m.name}: não é arquivo regular" for m in infos if not m.isreg()]
            bad += [f"{m.name}: o nome não é plano" for m in infos
                    if m.isreg() and (m.name in ("", ".", "..") or m.name != os.path.basename(m.name))]
            bad += cache_gate(kind, [m.name for m in infos])
            if bad or folder is None:
                return bad
            rep = _read_report(folder)
            if rep is None:
                return [f"sem report.json legível em {folder}"]
            reg = {m.name: m for m in infos}
            splits = sorted(set(_CACHE_SPLITS[kind]) | {_STREAM_BASE.match(n).group(1) for n in reg if _tar_base(n)})
            return [p for split in splits
                    for p in (_split_problems(kind, split, rep, _tar_published(t, reg, split),
                                              f"stream_{split}.npz" in reg,
                                              lambda n: _tar_sha256(t, reg[n]), small)
                              + [f"{split}: o tar traz {n}, que o manifesto não cita"
                                 for n in _tar_extras(reg, split, _tar_published(t, reg, split))])]
    except (OSError, tarfile.TarError) as e:
        return [f"{os.path.basename(tar)} ilegível: {e}"]


def cache_gate(kind, members):
    """Os membros de um tar que não podem estar nele: nome de teste num `work.tar`, o resto num `test.tar`."""
    return [n for n in members if is_test_artifact(n) == (kind == "work")]


def cache_verify(kind, folder, small=False):
    """Confere o que a flag restaurou, já em work/ e out/, contra o `report.json` da pasta de origem; devolve as diferenças.

    `dev` (WW_CACHE): os shards do dev e do fixture; `test` (WW_TEST_CACHE): os do teste; `head`
    (WW_HEAD): a `head.pt` e o ONNX de out/. Sem `report.json` legível, não há como conferir. Cada split
    confere a lista inteira que o report publicou (`_split_problems`). Roda depois de `data`, `drop` e `gen`,
    que podem ter mexido em work/; o que entra em work/ já foi conferido no tar (`cache_check`).
    """
    rep = _read_report(folder)
    if rep is None:
        return [f"sem report.json legível em {folder}"]
    probs = []
    if kind == "head":
        for key, fn in (("head_sha256", path("out", "head.pt")), ("onnx_sha256", path("out", f"{NAME}.onnx"))):
            try:
                if rep.get(key) != sha256_file(fn):
                    probs.append(f"{os.path.basename(fn)}: sha256 diferente do {key} do report")
            except OSError as e:
                probs.append(f"{os.path.basename(fn)}: {e.strerror}")
        return probs
    for split in _CACHE_SPLITS[kind]:
        try:
            got = [os.path.basename(fn) for fn in stream_shard_files(split)]
        except (OSError, ValueError):
            got = []
        probs += _split_problems(kind, split, rep, got, os.path.exists(path("work", f"stream_{split}.npz")),
                                 lambda n: sha256_file(path("work", n)), small)
    return probs


def cmd_cache(sub, rest, small=False):
    """`ww.py cache members <work|test>`, `gate <work|test> <tar> [<pasta de origem>]` e
    `verify <dev|test|head> <pasta>`.

    Quem restaura e empacota (run_all.sh) usa o tar e o sha256sum; estas decisões leem JSON.
    Sai com 1 quando há o que apontar.
    """
    if sub == "members":
        names = cache_members(rest[0])
        if names:
            print("\n".join(names))
        return 0
    if sub == "gate":
        bad = cache_check(rest[0], rest[1], rest[2] if len(rest) > 2 else None, small)
    elif sub == "verify":
        bad = cache_verify(rest[0], rest[1], small)
    else:
        sys.exit(f"cache: subcomando desconhecido: {sub}")
    for b in bad:
        print(b, file=sys.stderr)
    return 1 if bad else 0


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


def main(argv=None):
    global PART, DEV_ONLY
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "gen", "feats", "mine", "train", "eval", "all", "real", "drop", "cache", "bench"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--dev-only", action="store_true",
                    help="sem caminho de teste: o gen não faz clipe de teste e o eval não monta nem lê stream de teste")
    ap.add_argument("--part", help="i/n: este processo do gen faz só os falantes i, i+n, i+2n… (grava clips_*.p<i>of<n>.npz)")
    ap.add_argument("--only", help="feats: só estas partes (ex.: speech,noise)")
    a = ap.parse_args(argv)
    if a.part:
        PART = tuple(int(v) for v in a.part.split("/"))
    DEV_ONLY = a.dev_only
    if a.cmd == "real":
        cmd_real(a.arg)
        return
    if a.cmd == "cache":  # decisões de quem empacota e restaura work/; roda antes de existir o stamp
        sys.exit(cmd_cache(a.arg, a.rest, a.small))
    # work/ e out/ guardam o que já foi feito e as etapas pulam o que existe: outra palavra (ou --small)
    # por cima treinaria com as falas velhas sem avisar.
    check_stamp(WORD, a.small)
    for c in (["data", "gen", "feats", "train", "eval"] if a.cmd == "all" else [a.cmd]):
        p("==", c)
        if c == "feats":
            cmd_feats(a.small, a.only.split(",") if a.only else None)
            continue
        {"data": cmd_data, "gen": cmd_gen, "mine": cmd_mine, "train": cmd_train, "eval": cmd_eval, "drop": cmd_drop,
         "bench": cmd_bench}[c](a.small)


if __name__ == "__main__":
    main()
