"""Caches de work/, execução só com o dev, fixture do smoke e a cabeça escolhida (T22).

Tudo sintético e pequeno, sem download e sem torch de verdade: os módulos pesados entram como
objetos falsos, e o resto do caminho (streams, placar, relatório) é o de verdade.

Roda com `.venv/bin/python -m pytest -q tests/test_cache.py`.
"""
import hashlib
import json
import os
import sys
import types

import numpy as np
import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import export_tflite as ex  # noqa: E402
import test_export  # noqa: E402
import test_negatives as neg  # noqa: E402
import ww  # noqa: E402


# ---------------------------------------------------------------- quais splits cada etapa usa
def test_splits_do_gen_e_do_eval_sem_teste_no_smoke_e_no_dev_only():
    esperado = {
        # (small, dev_only): (gen, eval)
        (False, False): (["train", "val", "test"], ["val", "test"]),
        (True, False): (["train", "val"], ["val", "fixture"]),
        (False, True): (["train", "val"], ["val"]),
        (True, True): (["train", "val"], ["val", "fixture"]),
    }
    for (small, dev_only), (gen, aval) in esperado.items():
        assert ww.splits_for("gen", small, dev_only) == gen, (small, dev_only)
        assert ww.splits_for("eval", small, dev_only) == aval, (small, dev_only)
        if small or dev_only:
            assert "test" not in ww.splits_for("gen", small, dev_only)
            assert "test" not in ww.splits_for("eval", small, dev_only)


# ---------------------------------------------------------------- gen
def _gen_falso(monkeypatch, base, feitos):
    """Os módulos de TTS e o torch são falsos; `synth_all` só anota o split que lhe pediram."""
    class Torch(types.ModuleType):
        cuda = types.SimpleNamespace(is_available=lambda: False)

        def set_num_threads(self, n):
            pass

    class Kokoro(types.ModuleType):
        KPipeline = staticmethod(lambda **kw: object())

    class Piper(types.ModuleType):
        PiperVoice = types.SimpleNamespace(load=lambda fn: object())

    for nome, mod in (("torch", Torch("torch")), ("kokoro", Kokoro("kokoro")),
                      ("piper", Piper("piper")), ("spacy", types.ModuleType("spacy"))):
        monkeypatch.setitem(sys.modules, nome, mod)
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "PART", None)
    monkeypatch.setattr(ww, "sentences", lambda role: ["frase de teste longa"])

    def synth(split, texts, n, rng, engines):
        feitos.append(split)
        return [np.zeros(1600, np.float32)], ["kokoro:x"], ["fala"]
    monkeypatch.setattr(ww, "synth_all", synth)


def test_gen_nao_faz_clipe_de_teste_no_smoke_nem_no_dev_only(monkeypatch, tmp_path):
    esperado = {(False, False): {"train", "val", "test"}, (True, False): {"train", "val"},
                (False, True): {"train", "val"}, (True, True): {"train", "val"}}
    for (small, dev_only), splits in esperado.items():
        base = str(tmp_path / f"s{int(small)}d{int(dev_only)}")
        os.makedirs(os.path.join(base, "work"))
        feitos = []
        with monkeypatch.context() as m:
            _gen_falso(m, base, feitos)
            m.setattr(ww, "DEV_ONLY", dev_only)
            ww.cmd_gen(small)
        assert set(feitos) == splits, (small, dev_only, feitos)
        arquivos = os.listdir(os.path.join(base, "work"))
        assert {n.split("_")[2].split(".")[0] for n in arquivos} == splits, arquivos
        if small or dev_only:
            assert not [n for n in arquivos if "_test" in n], arquivos


# ---------------------------------------------------------------- fixture do smoke
def _clipes_do_dev(base):
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    for kind in ("pos", "neg", "sent"):
        np.savez(os.path.join(base, "work", f"clips_{kind}_val.npz"),
                 audio=np.zeros(100, np.int16), offs=np.array([0, 100]),
                 who=np.array(["voz:dev"]), text=np.array([f"{kind} do dev"]))


def test_fixture_e_um_stream_do_dev_com_a_semente_17(monkeypatch, tmp_path):
    base = str(tmp_path)
    _clipes_do_dev(base)
    monkeypatch.setattr(ww, "ROOT", base)
    papeis, sementes = [], []
    monkeypatch.setattr(ww, "speech_files", lambda role, small: papeis.append(role) or ["a.wav", "b.wav"])
    monkeypatch.setattr(ww, "read", lambda f: np.zeros(4800, np.float32))
    monkeypatch.setattr(ww, "stream_embeddings_shards", neg._emb_ok)
    real = np.random.default_rng

    def semente(s):
        sementes.append(s)
        return real(s)
    monkeypatch.setattr(ww.np.random, "default_rng", semente)
    st = ww.streams(True, ("fixture",))["fixture"]
    assert papeis == ["val"]  # as fontes são as do dev, nunca as do teste
    assert sementes[0] == 17
    nomes = os.listdir(os.path.join(base, "work"))
    assert "stream_fixture.json" in nomes
    assert not [n for n in nomes if n.startswith("stream_test") or n.startswith("stream_val")]
    assert {e[3] for e in st["events"]} == {"voz:dev"}  # as falas são as do dev
    assert [os.path.basename(p) for p in st["shards"]][0].startswith("stream_fixture_")


def test_fixture_nao_le_clipe_de_teste(monkeypatch, tmp_path):
    # Só os clipes do dev existem: se o fixture pedisse `clips_*_fixture` ou `clips_*_test`, falharia.
    base = str(tmp_path)
    _clipes_do_dev(base)
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "speech_files", lambda role, small: ["a.wav"])
    monkeypatch.setattr(ww, "read", lambda f: np.zeros(4800, np.float32))
    monkeypatch.setattr(ww, "stream_embeddings_shards", neg._emb_ok)
    ww.streams(True, ("fixture",))
    assert not [n for n in os.listdir(os.path.join(base, "work")) if "_test" in n]


# ---------------------------------------------------------------- eval
def _texto_do_relatorio(base):
    with open(os.path.join(base, "out", "report.json"), encoding="utf-8") as f:
        return f.read()


def _publica_streams(monkeypatch, base, splits):
    x = np.zeros(50 * ww.SR, np.int16)
    for split in splits:
        neg._publica(monkeypatch, base, split, x)
    neg._modelos_falsos(monkeypatch, base, neg._zeros_scorer)


def test_eval_do_smoke_roda_o_caminho_final_no_fixture(monkeypatch, tmp_path):
    base = str(tmp_path)
    _publica_streams(monkeypatch, base, ("val", "fixture"))
    monkeypatch.setattr(ww, "DEV_ONLY", False)
    ww.cmd_eval(True)
    texto = _texto_do_relatorio(base)
    assert '"test' not in texto and "test_" not in texto
    rel = json.loads(texto)
    assert set(rel["shards_sha256"]) == {"val", "fixture"} and len(rel["shards_sha256"]["fixture"]) == 3
    assert set(rel["recall_at_fa"]) == {"val", "fixture"} and set(rel["splits"]) == {"val", "fixture"}
    assert np.isclose(rel["fixture_streaming_official"]["hours"], 50 / 3600)
    assert len(rel["fixture_curves_batch"]) == len(rel["val_curves"])
    assert not [n for n in os.listdir(os.path.join(base, "work")) if n.startswith("stream_test")]


def test_eval_dev_only_nao_monta_nem_le_stream_de_teste(monkeypatch, tmp_path):
    base = str(tmp_path)
    _publica_streams(monkeypatch, base, ("val",))
    monkeypatch.setattr(ww, "DEV_ONLY", True)
    # Um stream de teste plantado no work/: o eval não pode abri-lo.
    np.savez(os.path.join(base, "work", "stream_test.npz"), x=np.zeros(10, np.int16))
    abertos = []
    real_load = ww.load_stream
    monkeypatch.setattr(ww, "load_stream", lambda split, **kw: abertos.append(split) or real_load(split, **kw))
    ww.cmd_eval(False)
    assert abertos == ["val"]
    texto = _texto_do_relatorio(base)
    assert '"test' not in texto and "test_" not in texto and "fixture" not in texto
    rel = json.loads(texto)
    assert set(rel["shards_sha256"]) == {"val"} and set(rel["recall_at_fa"]) == {"val"}
    assert "val_curves" in rel and "val_at_pick" in rel


def test_eval_smoke_com_dev_only_tambem_roda_o_fixture(monkeypatch, tmp_path):
    base = str(tmp_path)
    _publica_streams(monkeypatch, base, ("val", "fixture"))
    monkeypatch.setattr(ww, "DEV_ONLY", True)
    ww.cmd_eval(True)
    texto = _texto_do_relatorio(base)
    assert '"test' not in texto and "fixture_streaming_official" in texto


def test_eval_completo_continua_com_as_chaves_de_teste(monkeypatch, tmp_path):
    base = str(tmp_path)
    _publica_streams(monkeypatch, base, ("val", "test"))
    monkeypatch.setattr(ww, "DEV_ONLY", False)
    ww.cmd_eval(False)
    rel = json.loads(_texto_do_relatorio(base))
    assert {"test_streaming_official", "test_curves_batch"} <= set(rel)
    assert set(rel["shards_sha256"]) == {"val", "test"} and "fixture" not in json.dumps(rel)


def test_eval_grava_o_sha256_da_cabeca_e_do_onnx_em_toda_execucao(monkeypatch, tmp_path):
    base = str(tmp_path)
    for small, dev_only, splits in ((False, False, ("val", "test")), (True, False, ("val", "fixture")),
                                    (False, True, ("val",))):
        _publica_streams(monkeypatch, base, splits)
        with open(os.path.join(base, "out", "head.pt"), "wb") as f:
            f.write(b"cabeca %d" % len(splits))
        with open(os.path.join(base, "out", f"{ww.NAME}.onnx"), "wb") as f:
            f.write(b"onnx %d" % dev_only)
        with monkeypatch.context() as m:
            m.setattr(ww, "DEV_ONLY", dev_only)
            ww.cmd_eval(small)
        rel = json.loads(_texto_do_relatorio(base))
        assert rel["head_sha256"] == hashlib.sha256(b"cabeca %d" % len(splits)).hexdigest()
        assert rel["onnx_sha256"] == hashlib.sha256(b"onnx %d" % dev_only).hexdigest()


# ---------------------------------------------------------------- sample
def test_sample_do_smoke_le_o_shard_0_do_fixture(monkeypatch, tmp_path):
    src, _, _ = test_export.stream_sintetico(tmp_path)
    pedidos = []
    monkeypatch.setattr(ww, "stream_shard_path", lambda split, i: pedidos.append((split, i)) or src)
    dst = os.path.join(str(tmp_path), "check.wav")
    ex.sample(dst, small=True)
    ex.sample(dst)
    assert pedidos == [("fixture", 0), ("test", 0)]
