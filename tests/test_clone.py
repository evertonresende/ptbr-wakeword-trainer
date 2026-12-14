"""Testes da T26 (Common Voice pt-BR, clonagem com Chatterbox e streams suplementares).

Tudo sintético e leve, sem downloads reais, sem torch real e sem GPU: a suíte roda no CI
leve (Python 3.11 e 3.13) e verifica as bordas, os segredos e os limites de horas (F-b).

Roda com `.venv/bin/python -m pytest -q tests/test_clone.py`.
"""
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import urllib.error

import numpy as np
import pytest
import soundfile as sf

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import test_negatives as neg  # noqa: E402
import ww  # noqa: E402


def _wav_bytes(sec=0.5, sr=16000, freq=220.0):
    buf = io.BytesIO()
    t = np.arange(int(sec * sr), dtype=np.float32) / sr
    sf.write(buf, (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def _tar_gz_bytes(arquivos):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for nome, dados in arquivos.items():
            raw = dados.encode("utf-8") if isinstance(dados, str) else dados
            info = tarfile.TarInfo(nome)
            info.size = len(raw)
            t.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def _fake_cv_tree(base, n_speakers=80, per_spk=2, sec=0.5, include_word=False):
    """Monta data/cv/pt-BR/ sintético com TTS/wavs válidos e marcador `.complete`."""
    cv = os.path.join(base, "data", "cv", "pt-BR")
    clips = os.path.join(cv, "clips")
    os.makedirs(clips, exist_ok=True)
    wav = _wav_bytes(sec=sec)
    linhas_train, linhas_dev, linhas_test = [], [], []
    hdr = "client_id\tpath\tsentence_id\tsentence\tup_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment\n"
    for i in range(n_speakers):
        cid = f"spk_{i:04d}"
        dest = linhas_train if i % 3 == 0 else (linhas_dev if i % 3 == 1 else linhas_test)
        for j in range(per_spk):
            fn = f"cv_{i:04d}_{j}.wav"
            with open(os.path.join(clips, fn), "wb") as f:
                f.write(wav)
            sent = f"frase limpa numero {i} {j}"
            if include_word and i == 0 and j == 0:
                sent = f"fala com {ww.SPOKEN} no meio"
            dest.append(f"{cid}\t{fn}\tsid_{i}_{j}\t{sent}\t2\t0\t\t\t\t\tpt\t\n")
    for nome, linhas in (("train.tsv", linhas_train), ("dev.tsv", linhas_dev), ("test.tsv", linhas_test)):
        with open(os.path.join(cv, nome), "w", encoding="utf-8") as f:
            f.write(hdr + "".join(linhas))
    with open(os.path.join(base, "data", "cv", ".complete"), "w", encoding="utf-8") as f:
        f.write(f"{ww.URLS['cv']} 123 abc\n")


def _fake_sources_marked(base):
    for s in ("fleurs", "mls", "musan", "libri"):
        os.makedirs(os.path.join(base, "data", s), exist_ok=True)
        with open(os.path.join(base, "data", s, ".complete"), "w", encoding="utf-8") as f:
            f.write(f"ok://{s} 1 0\n")
    for s in ("train", "dev", "test"):
        with open(os.path.join(base, "data", "fleurs", f"{s}.tsv"), "w", encoding="utf-8") as f:
            f.write("0\ta.wav\tfrase comum valida para teste\t\t10\t1\n")


def _fake_voices_and_models(base):
    for v in ww.PIPER:
        for ext in ("onnx", "onnx.json"):
            p = os.path.join(base, "voices", f"pt_BR-{v}-medium.{ext}")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(b"x")
    for f in ("melspectrogram.onnx", "embedding_model.onnx"):
        p = os.path.join(base, "models", f)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(b"x")


class _FakeCloneEngine:
    def __init__(self, sr=16000, use_prepare=True, bad_once=False):
        self.sr = sr
        self.prepared = []
        self.calls = []
        self._bad_once = bad_once
        self._did_bad = False
        if not use_prepare:
            delattr_target = "prepare_conditionals"
            self.__dict__["_no_prep"] = delattr_target

    def __getattribute__(self, name):
        if name == "prepare_conditionals" and object.__getattribute__(self, "__dict__").get("_no_prep"):
            raise AttributeError(name)
        return object.__getattribute__(self, name)

    def prepare_conditionals(self, wav_fpath):
        self.prepared.append(wav_fpath)

    def generate(self, text, language_id="pt", audio_prompt_path=None):
        self.calls.append((text, language_id, audio_prompt_path))
        if self._bad_once and not self._did_bad:
            self._did_bad = True
            return np.zeros(0, dtype=np.float32)
        t = np.arange(int(0.3 * self.sr), dtype=np.float32) / self.sr
        return 0.25 * np.sin(2 * np.pi * 180.0 * t)


def _setup_torch_noop(monkeypatch):
    import types
    t = types.ModuleType("torch")
    t.set_num_threads = lambda n: None
    t.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", t)


# ---------------------------------------------------------------- sorteio e filtros Common Voice
def test_sorteio_common_voice_disjunto_e_deterministico():
    mapa = {f"cid_{i:04d}": [f"a_{i}.wav"] for i in range(202)}
    d1 = ww.draw_cv_speakers(mapa, small=False)
    d2 = ww.draw_cv_speakers({k: mapa[k] for k in reversed(list(mapa))}, small=False)
    assert d1 == d2
    c_tr, c_va, c_te = d1["clone"]["train"], d1["clone"]["val"], d1["clone"]["test"]
    f_va, f_te = d1["fa"]["val"], d1["fa"]["test"]
    assert (len(c_tr), len(c_va), len(c_te)) == (50, 5, 10)
    assert (len(f_va), len(f_te)) == (74, 78)  # 5 + 69 e 10 + 68
    assert not (set(c_tr) & (set(f_va) | set(f_te)))
    assert not (set(f_va) & set(f_te))
    assert len(set(c_tr) | set(f_va) | set(f_te)) == 202

    ds = ww.draw_cv_speakers(mapa, small=True)
    assert (len(ds["clone"]["train"]), len(ds["clone"]["val"]), len(ds["clone"]["test"])) == (5, 1, 0)
    assert not (set(ds["clone"]["train"]) & (set(ds["fa"]["val"]) | set(ds["fa"]["test"])))
    assert not (set(ds["fa"]["val"]) & set(ds["fa"]["test"]))

    with pytest.raises(SystemExit, match="BLOQUEIO"):
        ww.draw_cv_speakers({f"c_{i}": [f"{i}.wav"] for i in range(64)}, small=False)
    with pytest.raises(SystemExit, match="BLOQUEIO"):
        ww.draw_cv_speakers({f"c_{i}": [f"{i}.wav"] for i in range(5)}, small=True)


def test_cv_entries_filtra_palavra_nfc_nfd_e_rejeita_caminhos_sujos(monkeypatch, tmp_path):
    base = str(tmp_path)
    monkeypatch.setattr(ww, "ROOT", base)
    _fake_cv_tree(base, n_speakers=2, per_spk=1, include_word=True)
    # Adiciona NFD da palavra ("maçã" em NFD = c + cedilha + a + til) e caminho traversal fora de clips/
    tsv = os.path.join(base, "data", "cv", "pt-BR", "train.tsv")
    with open(os.path.join(base, "fora.wav"), "wb") as f:
        f.write(_wav_bytes(0.4))
    with open(tsv, "a", encoding="utf-8") as f:
        f.write("spk_bad\t../../fora.wav\ts1\tfrase limpa\n")
        f.write("spk_abs\t/etc/passwd\ts2\tfrase limpa\n")
        f.write("spk_nfd\tcv_0001_0.wav\ts3\tfala com mac\u0327a\u0303 aqui\n")
    got = ww._cv_entries()
    assert "spk_0000" not in got  # único clipe dele tinha SPOKEN ("jabuti")
    assert "spk_0001" in got and "spk_bad" not in got and "spk_abs" not in got
    with monkeypatch.context() as m:
        m.setattr(ww, "SPOKEN", "ma\u00e7\u00e3")
        assert "spk_nfd" not in ww._cv_entries()
    assert ww.source_of_path(got["spk_0001"][0]) == "common_voice"


# ---------------------------------------------------------------- clonagem (fake synth + contagens)
def test_gen_clonagem_contagens_completo_devonly_small_e_sem_client_id(monkeypatch, tmp_path):
    for small, dev_only, want in (
        (False, False, {"train_pos": (50, 80), "train_neg": (50, 80), "val_pos": (5, 120), "test_pos": (10, 120)}),
        (False, True, {"train_pos": (50, 80), "train_neg": (50, 80), "val_pos": (5, 120)}),
        (True, False, {"train_pos": (5, 8), "train_neg": (5, 8), "val_pos": (1, 12)}),
    ):
        base = str(tmp_path / f"run_{int(small)}_{int(dev_only)}")
        _fake_cv_tree(base, n_speakers=70, per_spk=2, sec=0.3)
        os.makedirs(os.path.join(base, "work"), exist_ok=True)
        # Deixa os clipes TTS já prontos no work/ para focar no caminho de clonagem
        for sp in ww.splits_for("gen", small, dev_only):
            for kind in ("pos", "neg", "sent"):
                ww.save_clips(os.path.join(base, "work", f"clips_{kind}_{sp}.npz"),
                              [np.zeros(1600, np.float32)], ["kokoro:pf_dora"], ["ok"])
        with monkeypatch.context() as m:
            _setup_torch_noop(m)
            m.setattr(ww, "ROOT", base)
            m.setattr(ww, "PART", None)
            m.setattr(ww, "DEV_ONLY", dev_only)
            m.setattr(ww, "sentences", lambda role: ["frase comum valida aqui"])
            eng = _FakeCloneEngine(sr=16000)
            m.setattr(ww, "load_clone_engine", lambda dev=None, e=eng: e)
            m.setenv("WW_CV", "1")
            m.setenv("WW_CLONE", "1")
            ww.cmd_gen(small)

        arquivos = sorted(n for n in os.listdir(os.path.join(base, "work")) if "_clone" in n)
        if not small and not dev_only:
            assert set(arquivos) == {
                "clips_pos_train_clone.npz", "clips_neg_train_clone.npz",
                "clips_pos_val_clone.npz", "clips_pos_test_clone.npz",
            }
        else:
            assert set(arquivos) == {"clips_pos_train_clone.npz", "clips_neg_train_clone.npz", "clips_pos_val_clone.npz"}
            assert not [n for n in os.listdir(os.path.join(base, "work")) if "_test" in n]
        assert len(eng.prepared) == sum(n_s for n_s, _ in want.values())
        assert all(lang == "pt" and prompt is None for _, lang, prompt in eng.calls)

        for key, (n_spk, per_spk) in want.items():
            sp, kind = key.split("_")
            clips, who = ww.load_clips(os.path.join(base, "work", f"clips_{kind}_{sp}_clone.npz"))
            assert len(clips) == n_spk * per_spk
            assert len(set(who)) == n_spk
            assert all(re.fullmatch(rf"clone_{sp}_\d+", w) for w in who)
            assert not any("spk_" in w for w in who)


def test_synth_clones_24khz_fallback_sem_prepare_e_guarda_tamanho():
    eng = _FakeCloneEngine(sr=24000, use_prepare=False, bad_once=True)
    clips, who, said, dt = ww.synth_clones("val", "pos", ["ref0.wav"], ["jabuti"], 2, np.random.default_rng(1), eng)
    assert len(clips) == 2 and who == ["clone_val_0", "clone_val_0"]
    assert all(0 < len(c) < 8 * ww.SR for c in clips)
    assert all(prompt == "ref0.wav" and lang == "pt" for _, lang, prompt in eng.calls)
    assert dt >= 0.0


def test_cv_sem_ww_clone_nao_gera_clones(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _fake_cv_tree(base, n_speakers=20, per_spk=2, sec=0.3)
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    for sp in ("train", "val"):
        for kind in ("pos", "neg", "sent"):
            ww.save_clips(os.path.join(base, "work", f"clips_{kind}_{sp}.npz"),
                          [np.zeros(1600, np.float32)], ["kokoro:pf_dora"], ["ok"])
    _setup_torch_noop(monkeypatch)
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "PART", None)
    monkeypatch.setattr(ww, "DEV_ONLY", True)
    monkeypatch.setattr(ww, "sentences", lambda role: ["frase comum valida"])
    monkeypatch.setattr(ww, "load_clone_engine", lambda dev=None: (_ for _ in ()).throw(AssertionError("não deve clonar")))
    monkeypatch.setenv("WW_CV", "1")
    monkeypatch.delenv("WW_CLONE", raising=False)
    ww.cmd_gen(True)
    assert not [n for n in os.listdir(os.path.join(base, "work")) if "_clone" in n]


# ---------------------------------------------------------------- download e sigilo de MDC_API_KEY
def _resp_falsa(body, headers=None, status=200):
    class _R:
        def __init__(self):
            self.status = status
            self.headers = dict(headers or {"Content-Length": str(len(body))})
            self._b = io.BytesIO(body)

        def read(self, n=-1):
            return self._b.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    return _R()


def test_download_cv_le_chave_do_ambiente_valida_borda_e_nao_vaza_segredos(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.delenv("MDC_API_KEY", raising=False)
    with pytest.raises(OSError, match="MDC_API_KEY"):
        ww.download_cv()

    segredo = "mdc_SECRET_TOKEN_987654"
    url_sig = "https://cdn.example.invalid/cv.tar.gz?X-Amz-Signature=PRESIGNED_SECRET_XYZ"
    monkeypatch.setenv("MDC_API_KEY", segredo)

    # Resposta JSON malformada / downloadUrl inválido / sha256 errado
    for bad_body in (b"{not json", json.dumps([]).encode(), json.dumps({"downloadUrl": "ftp://bad"}).encode()):
        with pytest.raises(OSError) as ex:
            ww.download_cv(urlopen=lambda req, timeout=60: _resp_falsa(bad_body))
        assert segredo not in str(ex.value)

    # Erro HTTP com URL pré-assinada não vaza token nem assinatura na exceção
    def fail_dl(req, timeout=60):
        u = req.full_url if hasattr(req, "full_url") else req
        if "mozilladatacollective.com" in u:
            assert req.get_header("Authorization") == f"Bearer {segredo}"
            assert req.get_header("User-agent") == "Mozilla/5.0"
            return _resp_falsa(json.dumps({"downloadUrl": url_sig}).encode())
        raise urllib.error.HTTPError(u, 403, f"Forbidden {segredo}", {}, None)

    with pytest.raises(OSError) as ex:
        ww.download_cv(urlopen=fail_dl)
    assert "403" in str(ex.value) and segredo not in str(ex.value) and "PRESIGNED_SECRET_XYZ" not in str(ex.value)
    assert not os.path.exists(os.path.join(base, "data", "cv", ".complete"))

    # SHA incorreto
    tar_bytes = _tar_gz_bytes({"pt-BR/train.tsv": "client_id\tpath\tsentence\n", "pt-BR/clips/a.wav": _wav_bytes()})
    def wrong_sha_dl(req, timeout=60):
        u = req.full_url if hasattr(req, "full_url") else req
        if "mozilladatacollective.com" in u:
            return _resp_falsa(json.dumps({"downloadUrl": url_sig}).encode())
        return _resp_falsa(tar_bytes)

    with pytest.raises(OSError, match="sha256"):
        ww.download_cv(urlopen=wrong_sha_dl, expected_sha256="0" * 64)
    assert not os.path.exists(os.path.join(base, "data", "cv", ".complete"))

    # Caminho feliz
    want_sha = hashlib.sha256(tar_bytes).hexdigest()
    capsys.readouterr()
    line = ww.download_cv(urlopen=wrong_sha_dl, expected_sha256=want_sha)
    out = capsys.readouterr()
    assert segredo not in out.out and segredo not in out.err
    assert "PRESIGNED_SECRET_XYZ" not in out.out and "PRESIGNED_SECRET_XYZ" not in out.err
    assert segredo not in line and "PRESIGNED_SECRET_XYZ" not in line
    assert os.path.isfile(os.path.join(base, "data", "cv", "pt-BR", "clips", "a.wav"))
    assert ww._marked("cv")


def test_t27_falha_cv_com_ww_head_segue_sem_clone_nem_extra_e_sem_ww_head_falha(monkeypatch, tmp_path):
    base = str(tmp_path / "sem_head")
    _fake_sources_marked(base)
    _fake_voices_and_models(base)
    with monkeypatch.context() as m:
        import types
        m.setattr(ww, "ROOT", base)
        m.delenv("WW_HEAD", raising=False)
        m.setenv("WW_CV", "1")
        oww_d = os.path.join(base, "fake_oww")
        os.makedirs(oww_d, exist_ok=True)
        oww_m = types.ModuleType("openwakeword")
        oww_m.__file__ = os.path.join(oww_d, "__init__.py")
        m.setitem(sys.modules, "openwakeword", oww_m)
        m.setattr(ww, "download_cv", lambda *a, **k: (_ for _ in ()).throw(OSError("falhou de proposito")))
        with pytest.raises(SystemExit, match="BLOQUEIO: download do Common Voice falhou"):
            ww.cmd_data(True)

    # Com WW_HEAD: cmd_data grava work/.cv_failed, cmd_gen não clona e cmd_eval ignora extra restaurado
    import types
    base2 = str(tmp_path / "com_head")
    _fake_sources_marked(base2)
    _fake_voices_and_models(base2)
    oww_dir = os.path.join(base2, "fake_oww")
    os.makedirs(oww_dir, exist_ok=True)
    oww_mod = types.ModuleType("openwakeword")
    oww_mod.__file__ = os.path.join(oww_dir, "__init__.py")
    os.makedirs(os.path.join(base2, "work"), exist_ok=True)
    # Planta stream suplementar pré-existente e clipes base do smoke
    x = np.zeros(50 * ww.SR, np.int16)
    neg._publica(monkeypatch, base2, "val", x)
    neg._publica(monkeypatch, base2, "fixture", x)
    for idx, kind in ((0, "clone"), (1, "common_voice")):
        np.savez(os.path.join(base2, "work", f"stream_val_extra_{idx}.npz"),
                 x=x, offset=0, events="[]", texts="[]", sources="[]", hours=50 / 3600,
                 emb=np.zeros((20, 96), np.float16), times=np.arange(20, dtype=np.float64), kind=kind, speakers=3)
    for sp in ("train", "val"):
        for kind in ("pos", "neg", "sent"):
            ww.save_clips(os.path.join(base2, "work", f"clips_{kind}_{sp}.npz"),
                          [np.zeros(1600, np.float32)], ["kokoro:pf_dora"], ["ok"])
    with monkeypatch.context() as m:
        _setup_torch_noop(m)
        m.setitem(sys.modules, "openwakeword", oww_mod)
        m.setattr(ww, "ROOT", base2)
        m.setattr(ww, "PART", None)
        m.setattr(ww, "DEV_ONLY", True)
        m.setattr(ww, "build_split", lambda small: {})
        m.setattr(ww, "_libri_files", lambda: ["l.flac"])
        m.setenv("WW_HEAD", str(tmp_path / "head_dir"))
        m.setenv("WW_CV", "1")
        m.setenv("WW_CLONE", "1")
        m.setattr(ww, "download_cv", lambda *a, **k: (_ for _ in ()).throw(OSError("rede caiu")))
        m.setattr(ww, "sentences", lambda role: ["frase comum valida"])
        m.setattr(ww, "load_clone_engine", lambda dev=None: (_ for _ in ()).throw(AssertionError("não deve clonar")))
        ww.cmd_data(True)
        assert os.path.exists(os.path.join(base2, "work", ww.CV_FAILED_FILE))
        assert ww.cv_failed()
        assert ".cv_failed" not in ww.cache_members("work")
        assert ".cv_failed" not in ww.cache_members("test")
        ww.cmd_gen(True)
        assert not [n for n in os.listdir(os.path.join(base2, "work")) if "_clone" in n]
        neg._modelos_falsos(m, base2, neg._zeros_scorer)
        m.setattr(ww, "ROOT", base2)
        ww.cmd_eval(True)
    rep = json.load(open(os.path.join(base2, "out", "report.json"), encoding="utf-8"))
    assert "extra_streams" not in rep


# ---------------------------------------------------------------- drop de cache R0 -> R3 e T27
def test_cache_drop_r3_sobre_r0_derruba_so_feat_pos_e_neg_e_r3_sobre_r3_nada(monkeypatch, tmp_path, capsys):
    base = str(tmp_path / "r0_para_r3")
    _fake_cv_tree(base, n_speakers=20, per_spk=1, sec=0.3)
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "DEV_ONLY", True)
    monkeypatch.delenv("WW_MLS_TRAIN_FILES", raising=False)
    monkeypatch.delenv("WW_MINE_HEAD", raising=False)
    monkeypatch.delenv("WW_CV", raising=False)
    monkeypatch.delenv("WW_CLONE", raising=False)

    # Monta cache equivalente ao da R0
    import test_cache as tc
    tc._work_com_registros(monkeypatch, base)
    monkeypatch.setenv("WW_CV", "1")
    monkeypatch.setenv("WW_CLONE", "1")
    caiu = tc._derruba(monkeypatch, base, capsys)
    assert caiu == ["feat_neg.npy", "feat_pos.npy"]
    resto = set(os.listdir(os.path.join(base, "work")))
    assert {"feat_speech.npy", "feat_sent.npy", "feat_noise.npy", "stream_val.json", "clips_pos_train.npz"} <= resto

    # Ciclo R3 -> feat_pos/feat_neg com TTS + clones -> T27 drop vazio (mesmo com .cv_failed)
    base_s = str(tmp_path / "r3_para_t27")
    _fake_cv_tree(base_s, n_speakers=15, per_spk=2, sec=0.3)
    with monkeypatch.context() as m:
        _setup_torch_noop(m)
        m.setattr(ww, "ROOT", base_s)
        m.setattr(ww, "PART", None)
        m.setattr(ww, "DEV_ONLY", True)
        m.delenv("WW_CV", raising=False)
        m.delenv("WW_CLONE", raising=False)
        tc._split(base_s, tc.READERS)
        tc._gen_falso(m, base_s, [])
        ww.cmd_gen(True)
        tc._feats_falsas(m)
        ww.cmd_feats(True)
        # Substitui gen pelo caminho real de clonagem mantendo os clipes TTS já gravados
        m.setattr(ww, "sentences", lambda role: ["frase comum valida"])
        m.setattr(ww, "load_clone_engine", lambda dev=None: _FakeCloneEngine(sr=16000))
        m.setenv("WW_CV", "1")
        m.setenv("WW_CLONE", "1")
        capsys.readouterr()
        assert ww.cmd_drop(True) == ["feat_neg.npy", "feat_pos.npy"]
        ww.cmd_gen(True)
        clips_pos_mix, _ = ww.load_train_clips("pos")
        assert len(clips_pos_mix) == 1 + 5 * 8  # 1 falso TTS + 40 clones small
        ww.cmd_feats(True)
        # Re-drop sobre R3 (inclusive em T27 com .cv_failed) derruba zero arquivos
        assert ww.cmd_drop(True) == []
        open(os.path.join(base_s, "work", ww.CV_FAILED_FILE), "w").close()
        assert ww.cmd_drop(True) == []


# ---------------------------------------------------------------- streams suplementares + teto 28 h + report.json
def test_stream_suplementar_teto_28h_f_b(monkeypatch, tmp_path):
    base = str(tmp_path)
    _fake_cv_tree(base, n_speakers=70, per_spk=2, sec=0.2)
    monkeypatch.setattr(ww, "ROOT", base)
    # Cada arquivo finge ter 10 h: em modo completo, `take_whole` corta em 2 arquivos (20 h <= 28 h)
    monkeypatch.setattr(ww, "file_seconds", lambda fn: 10 * 3600.0)
    files, n_spk = ww.cv_fa_files("val", small=False)
    assert len(files) == 2 and n_spk <= 2

    monkeypatch.setattr(ww, "EXTRA_MAX_H", 0.0001)  # 0.36 s
    with pytest.raises(SystemExit, match="passou de"):
        ww.write_extra_stream("val", 1, "common_voice", np.zeros(ww.SR, np.int16), [], [], [], 2, True)


def test_eval_pontua_streams_suplementares_sem_client_id_e_sem_test_no_dev_only(monkeypatch, tmp_path):
    base = str(tmp_path)
    _fake_cv_tree(base, n_speakers=70, per_spk=2, sec=0.6)
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    x = np.zeros(50 * ww.SR, np.int16)
    neg._publica(monkeypatch, base, "val", x)
    # Cria clipes clone de val + speech fake para background
    ww.save_clips(os.path.join(base, "work", "clips_pos_val_clone.npz"),
                  [np.zeros(8000, np.float32)] * 4, ["clone_val_0"] * 4, ["jabuti"] * 4)
    bg_dir = os.path.join(base, "bg")
    os.makedirs(bg_dir, exist_ok=True)
    for k in range(3):
        with open(os.path.join(bg_dir, f"b{k}.wav"), "wb") as f:
            f.write(_wav_bytes(sec=2.0))
    monkeypatch.setattr(ww, "speech_files", lambda role, small: [os.path.join(bg_dir, f"b{k}.wav") for k in range(3)])
    monkeypatch.setattr(ww, "stream_embeddings_shards", neg._emb_ok)
    neg._modelos_falsos(monkeypatch, base, neg._zeros_scorer)
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "DEV_ONLY", True)
    monkeypatch.setenv("WW_CV", "1")
    monkeypatch.setenv("WW_CLONE", "1")
    ww.cmd_eval(False)
    texto = open(os.path.join(base, "out", "report.json"), encoding="utf-8").read()
    assert '"test' not in texto and "spk_" not in texto
    rep = json.loads(texto)
    assert set(rep["extra_streams"]) == {"val"}
    assert set(rep["extra_streams"]["val"]) == {"clone", "common_voice"}
    assert rep["extra_streams"]["val"]["clone"]["batch"]["recall_by_voice"].keys() == {"clone_val_0"}
    assert rep["extra_streams"]["val"]["common_voice"]["speakers"] >= 1
    assert "common_voice" in rep["extra_streams"]["val"]["common_voice"]["batch"]["fa_by_source"]


def test_eval_smoke_e_completo_pontuam_streaming_official_nos_suplementares(monkeypatch, tmp_path):
    base = str(tmp_path)
    _fake_cv_tree(base, n_speakers=70, per_spk=2, sec=0.6)
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    x = np.zeros(50 * ww.SR, np.int16)
    neg._publica(monkeypatch, base, "val", x)
    neg._publica(monkeypatch, base, "fixture", x)
    ww.save_clips(os.path.join(base, "work", "clips_pos_val_clone.npz"),
                  [np.zeros(8000, np.float32)] * 4, ["clone_val_0"] * 4, ["jabuti"] * 4)
    bg_dir = os.path.join(base, "bg")
    os.makedirs(bg_dir, exist_ok=True)
    with open(os.path.join(bg_dir, "b0.wav"), "wb") as f:
        f.write(_wav_bytes(sec=2.0))
    monkeypatch.setattr(ww, "speech_files", lambda role, small: [os.path.join(bg_dir, "b0.wav")])
    monkeypatch.setattr(ww, "stream_embeddings_shards", neg._emb_ok)
    neg._modelos_falsos(monkeypatch, base, neg._zeros_scorer)
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "DEV_ONLY", True)
    monkeypatch.setenv("WW_CV", "1")
    monkeypatch.setenv("WW_CLONE", "1")
    ww.cmd_eval(True)
    rep = json.load(open(os.path.join(base, "out", "report.json"), encoding="utf-8"))
    assert '"test' not in json.dumps(rep)
    assert set(rep["extra_streams"]) == {"val", "fixture"}
    assert "streaming_official" in rep["extra_streams"]["fixture"]["clone"]
    assert "streaming_official" in rep["extra_streams"]["fixture"]["common_voice"]
    assert "streaming_official" not in rep["extra_streams"]["val"]["clone"]


def test_eval_completo_e_cv_sem_clone(monkeypatch, tmp_path):
    # Execução completa (`small=False, DEV_ONLY=False`) pontua streaming_official de `test` nos suplementares
    base = str(tmp_path / "full")
    _fake_cv_tree(base, n_speakers=70, per_spk=2, sec=0.6)
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    x = np.zeros(50 * ww.SR, np.int16)
    for sp in ("val", "test"):
        neg._publica(monkeypatch, base, sp, x)
        ww.save_clips(os.path.join(base, "work", f"clips_pos_{sp}_clone.npz"),
                      [np.zeros(8000, np.float32)] * 2, [f"clone_{sp}_0"] * 2, ["jabuti"] * 2)
    bg_dir = os.path.join(base, "bg")
    os.makedirs(bg_dir, exist_ok=True)
    with open(os.path.join(bg_dir, "b0.wav"), "wb") as f:
        f.write(_wav_bytes(sec=2.0))
    with monkeypatch.context() as m:
        m.setattr(ww, "speech_files", lambda role, small: [os.path.join(bg_dir, "b0.wav")])
        m.setattr(ww, "stream_embeddings_shards", neg._emb_ok)
        neg._modelos_falsos(m, base, neg._zeros_scorer)
        m.setattr(ww, "ROOT", base)
        m.setattr(ww, "DEV_ONLY", False)
        m.setenv("WW_CV", "1")
        m.setenv("WW_CLONE", "1")
        ww.cmd_eval(False)
    rep = json.load(open(os.path.join(base, "out", "report.json"), encoding="utf-8"))
    assert set(rep["extra_streams"]) == {"val", "test"}
    assert "streaming_official" in rep["extra_streams"]["test"]["clone"]
    assert "streaming_official" in rep["extra_streams"]["test"]["common_voice"]
    assert "clone_test_0" in rep["extra_streams"]["test"]["clone"]["streaming_official"]["recall_by_voice"]

    # Somente WW_CV=1 (sem WW_CLONE): pontua só common_voice, nunca clone
    base2 = str(tmp_path / "cv_only")
    _fake_cv_tree(base2, n_speakers=70, per_spk=2, sec=0.6)
    os.makedirs(os.path.join(base2, "work"), exist_ok=True)
    neg._publica(monkeypatch, base2, "val", x)
    with monkeypatch.context() as m:
        m.setattr(ww, "stream_embeddings_shards", neg._emb_ok)
        neg._modelos_falsos(m, base2, neg._zeros_scorer)
        m.setattr(ww, "ROOT", base2)
        m.setattr(ww, "DEV_ONLY", True)
        m.setenv("WW_CV", "1")
        m.delenv("WW_CLONE", raising=False)
        ww.cmd_eval(False)
    rep2 = json.load(open(os.path.join(base2, "out", "report.json"), encoding="utf-8"))
    assert set(rep2["extra_streams"]) == {"val"}
    assert set(rep2["extra_streams"]["val"]) == {"common_voice"}


def test_third_party_tem_linhas_chatterbox_e_common_voice():
    texto = open(os.path.join(RAIZ, "THIRD_PARTY.md"), encoding="utf-8").read()
    cb = [l for l in texto.splitlines() if l.startswith("| Chatterbox Multilingual")]
    cv = [l for l in texto.splitlines() if l.startswith("| Common Voice Scripted Speech")]
    assert cb and "MIT" in cb[0] and "0.1.7" in cb[0]
    assert cv and "CC0" in cv[0] and "cmruxo9ew00d3md07veethj6k" in cv[0]
