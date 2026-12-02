"""Caches de work/, execução só com o dev, fixture do smoke e a cabeça escolhida (T22).

Tudo sintético e pequeno, sem download e sem torch de verdade: os módulos pesados entram como
objetos falsos, e o resto do caminho (streams, placar, relatório) é o de verdade.

Roda com `.venv/bin/python -m pytest -q tests/test_cache.py`.
"""
import concurrent.futures
import hashlib
import json
import os
import sys
import time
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
        arquivos = [n for n in os.listdir(os.path.join(base, "work")) if n.startswith("clips_")]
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
    with open(os.path.join(base, "work", ww.PROV_FILE), encoding="utf-8") as f:
        rec = json.load(f)  # `streams` registra o que publicou: o manifesto e os shards
    assert set(rec) == {"stream_fixture.json"} | {os.path.basename(p) for p in st["shards"]}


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


# ---------------------------------------------------------------- proveniência
READERS = [1, 2, 3]


def _work_com_registros(monkeypatch, base, mined=False):
    """O work/ de um run: clipes, features, streams do dev e do fixture, tudo com registro.

    Os clipes, os streams e o split passam pelos mesmos caminhos de gravação do código (o
    `save_clips`, o `write_stream_shards` e o `cmd_feats` com as passadas pesadas trocadas), então
    o registro é o que as etapas de verdade gravam.
    """
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "DEV_ONLY", True)
    monkeypatch.delenv("WW_MLS_TRAIN_FILES", raising=False)
    monkeypatch.delenv("WW_MINE_HEAD", raising=False)
    _split(base, READERS)
    feitos = []
    _gen_falso(monkeypatch, base, feitos)
    ww.cmd_gen(False)
    assert feitos  # o gen de verdade gravou os clipes e os registros deles
    _feats_falsas(monkeypatch)
    ww.cmd_feats(False)
    if mined:
        np.save(os.path.join(base, "work", "feat_mined.npy"), np.zeros((2, 16, 96), np.float16))
        ww.record_provenance(["feat_mined.npy"], ww.provenance_values("feat_mined.npy", False),
                             ww.provenance_from("feat_mined.npy"))
    x = np.zeros(50 * ww.SR, np.int16)
    for split in ("val", "fixture"):
        ww.record_stream(split, neg._publica(monkeypatch, base, split, x), False)


def _split(base, readers):
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    with open(os.path.join(base, "work", "split.json"), "w", encoding="utf-8") as f:
        json.dump({"train_readers": readers, "val": {"readers": [9], "musan": ["data/m/a.wav"]},
                   "test": {"readers": [8], "musan": ["data/m/b.wav"]}}, f)


def _feats_falsas(monkeypatch):
    """Só a extração é falsa: cada parte grava um `.npy` pequeno pelo `cmd_feats` de verdade."""
    monkeypatch.setattr(ww, "speech_files", lambda role, small: [])
    monkeypatch.setattr(ww, "parallel_windows", lambda *a, **k: (np.zeros((3, 16, 96), np.float32), {}))
    monkeypatch.setattr(ww, "features", lambda ncpu=None: types.SimpleNamespace(
        embed_clips=lambda x, **kw: np.zeros((len(x), 16, 96), np.float32)))
    monkeypatch.setattr(ww, "Backgrounds", lambda files, rng, max_files=300: None)
    monkeypatch.setattr(ww, "place", lambda *a, **k: np.zeros(ww.CLIP, np.float32))
    monkeypatch.setattr(ww, "colored_noise", lambda n, rng, alpha: np.zeros(n))


def _nomes_do_work(base):
    return sorted(os.listdir(os.path.join(base, "work")))


def _derruba(monkeypatch, base, capsys):
    """Chama o `drop` de verdade e devolve os nomes que ele apagou e a linha que o run_all grava."""
    capsys.readouterr()
    ww.cmd_drop(False)
    linha = [l for l in capsys.readouterr().out.splitlines() if l.startswith("cache_drop:")]
    assert len(linha) == 1
    return linha[0][len("cache_drop:"):].split()


def test_cada_etapa_grava_o_registro_do_que_escreveu(monkeypatch, tmp_path):
    base = str(tmp_path)
    _work_com_registros(monkeypatch, base)
    with open(os.path.join(base, "work", ww.PROV_FILE), encoding="utf-8") as f:
        rec = json.load(f)
    nomes = set(_nomes_do_work(base))
    for n in nomes - {"stamp.json", "split.json", ww.PROV_FILE}:
        assert n in rec, n
        assert rec[n]["sha256"] == ww.sha256_file(os.path.join(base, "work", n)), n
    assert rec["feat_pos.npy"]["from"] == sorted(n for n in nomes if n.startswith("clips_pos_train"))
    assert rec["feat_speech.npy"]["values"]["train_readers"] == READERS


def test_mesmos_valores_nada_cai_e_gen_e_feats_nao_refazem(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _work_com_registros(monkeypatch, base)
    antes = _nomes_do_work(base)
    assert _derruba(monkeypatch, base, capsys) == []
    assert _nomes_do_work(base) == antes
    # `gen` e `feats` pulam o que existe: nada é sintetizado nem extraído de novo
    def proibido(*a, **k):
        raise AssertionError("reconstruiu um arquivo que o cache tinha")
    monkeypatch.setattr(ww, "synth_all", proibido)
    monkeypatch.setattr(ww.np, "save", proibido)
    ww.cmd_gen(False)
    ww.cmd_feats(False)
    assert _nomes_do_work(base) == antes


def test_mudar_o_numero_de_arquivos_de_mls_derruba_so_o_feat_speech(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _work_com_registros(monkeypatch, base)
    monkeypatch.setenv("WW_MLS_TRAIN_FILES", "all")
    assert _derruba(monkeypatch, base, capsys) == ["feat_speech.npy"]
    assert "feat_speech.npy" not in _nomes_do_work(base)
    assert "feat_pos.npy" in _nomes_do_work(base)


def test_mudar_a_lista_de_leitores_derruba_speech_pos_e_neg(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _work_com_registros(monkeypatch, base)
    _split(base, READERS + [4])
    assert _derruba(monkeypatch, base, capsys) == ["feat_neg.npy", "feat_pos.npy", "feat_speech.npy"]
    resto = _nomes_do_work(base)
    assert "feat_sent.npy" in resto and "feat_noise.npy" in resto
    assert any(n.startswith("stream_val_") for n in resto)  # o stream do dev não depende dos leitores de treino


def test_feat_mined_cai_com_a_cabeca_ou_com_um_feat_que_ela_pontuou(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    # a cabeça de mineração mudou
    _work_com_registros(monkeypatch, base, mined=True)
    cabeca = os.path.join(base, "nova.pt")
    with open(cabeca, "wb") as f:
        f.write(b"outra cabeca")
    monkeypatch.setenv("WW_MINE_HEAD", cabeca)
    assert _derruba(monkeypatch, base, capsys) == ["feat_mined.npy"]
    # um feat que ela pontuou caiu: o feat_mined cai junto
    base2 = str(tmp_path / "b")
    os.makedirs(base2)
    _work_com_registros(monkeypatch, base2, mined=True)
    monkeypatch.setenv("WW_MLS_TRAIN_FILES", "all")
    assert _derruba(monkeypatch, base2, capsys) == ["feat_mined.npy", "feat_speech.npy"]


def test_arquivo_sem_registro_cai(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _work_com_registros(monkeypatch, base)
    np.save(os.path.join(base, "work", "feat_extra.npy"), np.zeros(2))
    assert _derruba(monkeypatch, base, capsys) == ["feat_extra.npy"]


def test_lista_de_vozes_muda_cai_o_clipe_e_tudo_que_saiu_dele(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _work_com_registros(monkeypatch, base)
    monkeypatch.setattr(ww, "KOKORO", dict(ww.KOKORO, val=ww.KOKORO["val"][:-1]))
    caiu = _derruba(monkeypatch, base, capsys)
    assert {"clips_pos_val.npz", "clips_neg_val.npz", "clips_sent_val.npz"} <= set(caiu)
    assert "clips_pos_train.npz" not in caiu and "feat_pos.npy" not in caiu
    assert [n for n in caiu if n.startswith("stream_val")]  # o dev base cai inteiro: manifesto e shards
    nomes = _nomes_do_work(base)
    assert not [n for n in nomes if n.startswith("stream_val")]
    assert not [n for n in nomes if n.startswith("stream_fixture")]  # o fixture sai das mesmas falas do dev


def test_clipe_de_clone_nao_derruba_o_stream_do_dev(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _work_com_registros(monkeypatch, base)
    clone = os.path.join(base, "work", "clips_pos_val_clone.npz")
    np.savez(clone, audio=np.zeros(10, np.int16))
    caiu = _derruba(monkeypatch, base, capsys)
    assert caiu == ["clips_pos_val_clone.npz"]  # sem registro; o dev e o fixture seguem
    assert "stream_val.json" in _nomes_do_work(base) and "stream_fixture.json" in _nomes_do_work(base)


def test_artefato_oficial_de_teste_nunca_e_candidato_ao_drop(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _work_com_registros(monkeypatch, base)
    teste = ["clips_pos_test.npz", "clips_sent_test.p0of3.npz", "stream_test_abc_0.npz", "stream_test.json",
             "stream_test.npz", "stream_test_abc_0.npz.emb.npz"]
    for n in teste:
        with open(os.path.join(base, "work", n), "wb") as f:
            f.write(b"x")
    ww.record_provenance(["clips_pos_test.npz"], {})  # um artefato de teste nunca ganha registro
    assert all(ww.is_test_artifact(n) for n in teste)
    assert not any(ww.is_test_artifact(n) for n in ("clips_pos_val.npz", "stream_val.json", "feat_pos.npy"))
    assert _derruba(monkeypatch, base, capsys) == []
    assert set(teste) <= set(_nomes_do_work(base))
    with open(os.path.join(base, "work", ww.PROV_FILE), encoding="utf-8") as f:
        assert not [k for k in json.load(f) if ww.is_test_artifact(k)]


def test_registros_de_processos_em_paralelo_nao_se_perdem(monkeypatch, tmp_path):
    # Os `gen --part` gravam o registro ao mesmo tempo. O sha256 lento alarga a janela entre ler
    # e trocar o arquivo: sem a trava, a última gravação apagaria as outras.
    base = str(tmp_path)
    os.makedirs(os.path.join(base, "work"))
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "sha256_file", lambda fn: time.sleep(0.05) or "sha")
    nomes = [f"clips_pos_train.p{i}of6.npz" for i in range(6)]
    for n in nomes:
        with open(os.path.join(base, "work", n), "wb") as f:
            f.write(b"x")
    with concurrent.futures.ThreadPoolExecutor(6) as ex_:
        list(ex_.map(lambda n: ww.record_provenance([n], {"v": n}), nomes))
    with open(os.path.join(base, "work", ww.PROV_FILE), encoding="utf-8") as f:
        assert sorted(json.load(f)) == nomes


# ---------------------------------------------------------------- sample
def test_sample_do_smoke_le_o_shard_0_do_fixture(monkeypatch, tmp_path):
    src, _, _ = test_export.stream_sintetico(tmp_path)
    pedidos = []
    monkeypatch.setattr(ww, "stream_shard_path", lambda split, i: pedidos.append((split, i)) or src)
    dst = os.path.join(str(tmp_path), "check.wav")
    ex.sample(dst, small=True)
    ex.sample(dst)
    assert pedidos == [("fixture", 0), ("test", 0)]
