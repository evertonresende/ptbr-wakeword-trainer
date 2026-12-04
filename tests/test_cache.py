"""Caches de work/, execução só com o dev, fixture do smoke e a cabeça escolhida (T22).

Tudo sintético e pequeno, sem download e sem torch de verdade: os módulos pesados entram como
objetos falsos, e o resto do caminho (streams, placar, relatório) é o de verdade.

Roda com `.venv/bin/python -m pytest -q tests/test_cache.py`.
"""
import concurrent.futures
import hashlib
import io
import json
import os
import sys
import tarfile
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
    assert sorted(rec["feat_pos.npy"]["from"]) == sorted(n for n in nomes if n.startswith("clips_pos_train"))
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


def test_feat_mined_registra_e_confere_a_identidade_dos_insumos(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _work_com_registros(monkeypatch, base, mined=True)
    with open(os.path.join(base, "work", ww.PROV_FILE), encoding="utf-8") as f:
        de = json.load(f)["feat_mined.npy"]["from"]
    assert set(de) == {"feat_speech.npy", "feat_sent.npy", "feat_noise.npy"}  # cada insumo, com o sha256 dele
    assert de["feat_speech.npy"] == ww.sha256_file(os.path.join(base, "work", "feat_speech.npy"))
    # o insumo sumiu do work/: o feat_mined não tem como dizer de que foi feito
    os.remove(os.path.join(base, "work", "feat_speech.npy"))
    assert _derruba(monkeypatch, base, capsys) == ["feat_mined.npy"]
    # o insumo foi trocado por outro arquivo, com o registro próprio e válido: o feat_mined é de outro
    base2 = str(tmp_path / "b")
    os.makedirs(base2)
    _work_com_registros(monkeypatch, base2, mined=True)
    np.save(os.path.join(base2, "work", "feat_speech.npy"), np.ones((3, 16, 96), np.float16))
    ww.record_files(["feat_speech.npy"], False)
    assert _derruba(monkeypatch, base2, capsys) == ["feat_mined.npy"]
    assert "feat_speech.npy" in _nomes_do_work(base2)  # o novo arquivo, que é válido, fica
    # um registro de `from` só com nomes (sem sha256) não prova nada: cai
    antigo = {"feat_speech.npy": {"values": 1, "sha256": "a", "from": []},
              "feat_mined.npy": {"values": 2, "sha256": "b", "from": ["feat_speech.npy"]}}
    assert ww.stale_files(antigo, ["feat_speech.npy", "feat_mined.npy"], lambda n: {"feat_speech.npy": 1, "feat_mined.npy": 2}[n],
                          lambda n: {"feat_speech.npy": "a", "feat_mined.npy": "b"}[n]) == ["feat_mined.npy"]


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


def test_manifesto_ilegivel_no_work_restaurado_cai_sem_quebrar_o_drop(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _work_com_registros(monkeypatch, base)
    with open(os.path.join(base, "work", "stream_val.json"), "w", encoding="utf-8") as f:
        f.write("[nao json")
    caiu = _derruba(monkeypatch, base, capsys)
    assert "stream_val.json" in caiu  # o arquivo mudou: o sha256 não é o do registro
    assert not [n for n in _nomes_do_work(base) if n.startswith("stream_val")]  # e leva os shards junto
    assert any(n.startswith("stream_fixture") for n in _nomes_do_work(base))  # o fixture não depende dele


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


# ---------------------------------------------------------------- o que entra em cada tar
def _publica_e_interrompe(monkeypatch, base, split, x):
    """A segunda publicação do split, que morre antes da troca do manifesto.

    Fica sem referência a geração nova (shards e o temporário do manifesto), e o manifesto segue
    citando a geração publicada antes.
    """
    real = os.replace

    def troca(src, dst, *a, **k):
        if str(dst).endswith(f"stream_{split}.json"):
            raise OSError("interrompido antes da troca do manifesto")
        return real(src, dst, *a, **k)
    with monkeypatch.context() as m:
        m.setattr(os, "replace", troca)
        with pytest.raises(OSError):
            neg._publica(m, base, split, x)


def _work_de_um_run_completo(monkeypatch, base):
    """work/ com dev e teste publicados e re-publicação interrompida nos dois, mais os outros arquivos."""
    x = np.zeros(50 * ww.SR, np.int16)
    publicados = {s: [os.path.basename(f) for f in neg._publica(monkeypatch, base, s, x)] for s in ("val", "test")}
    for s in ("val", "test"):
        _publica_e_interrompe(monkeypatch, base, s, x)
    for n in ("clips_pos_val.npz", "clips_pos_test.npz", "clips_sent_test.p1of3.npz", "feat_pos.npy",
              "stamp.json", "split.json", ww.PROV_FILE):
        with open(os.path.join(base, "work", n), "wb") as f:
            f.write(b"x")
    return publicados


def test_membros_do_tar_so_levam_o_publicado_e_dividem_dev_e_teste(monkeypatch, tmp_path):
    base = str(tmp_path)
    publicados = _work_de_um_run_completo(monkeypatch, base)
    todos = set(_nomes_do_work(base))
    # a publicação interrompida deixou geração sem referência e o temporário do manifesto
    assert len([n for n in todos if n.startswith("stream_val_")]) > len(publicados["val"])
    assert [n for n in todos if ".json.tmp" in n]
    work = ww.cache_members("work")
    teste = ww.cache_members("test")
    assert sorted(work) == sorted(publicados["val"] + ["stream_val.json", "clips_pos_val.npz", "feat_pos.npy",
                                                      "stamp.json", "split.json", ww.PROV_FILE])
    assert sorted(teste) == sorted(publicados["test"] + ["stream_test.json", "clips_pos_test.npz",
                                                        "clips_sent_test.p1of3.npz"])
    assert not set(work) & set(teste) and not [n for n in work if ww.is_test_artifact(n)]
    assert all(ww.is_test_artifact(n) for n in teste)


def test_cache_v1_de_arquivo_unico_vale_so_quando_e_o_unico_publicado(monkeypatch, tmp_path):
    base = str(tmp_path)
    os.makedirs(os.path.join(base, "work"))
    monkeypatch.setattr(ww, "ROOT", base)
    for n in ("stream_val.npz", "stream_test.npz", "feat_pos.npy"):
        with open(os.path.join(base, "work", n), "wb") as f:
            f.write(b"x")
    assert sorted(ww.cache_members("work")) == ["feat_pos.npy", "stream_val.npz"]
    assert ww.cache_members("test") == ["stream_test.npz"]
    # um manifesto que cita um arquivo que não existe não publica nada: o v1 segue valendo
    with open(os.path.join(base, "work", "stream_val.json"), "w", encoding="utf-8") as f:
        json.dump(["stream_val_abc_0.npz"], f)
    assert sorted(ww.cache_members("work")) == ["feat_pos.npy", "stream_val.npz"]
    # um manifesto inteiro publica o stream, e o v1 sai
    with open(os.path.join(base, "work", "stream_val_abc_0.npz"), "wb") as f:
        f.write(b"x")
    assert sorted(ww.cache_members("work")) == ["feat_pos.npy", "stream_val.json", "stream_val_abc_0.npz"]
    # só sobra de publicação, sem manifesto nem v1: nada
    os.remove(os.path.join(base, "work", "stream_val.json"))
    os.remove(os.path.join(base, "work", "stream_val.npz"))
    assert ww.cache_members("work") == ["feat_pos.npy"]


def test_manifesto_ilegivel_ou_com_nome_estranho_nao_publica(monkeypatch, tmp_path):
    base = str(tmp_path)
    os.makedirs(os.path.join(base, "work"))
    monkeypatch.setattr(ww, "ROOT", base)
    with open(os.path.join(base, "work", "stream_val_abc_0.npz"), "wb") as f:
        f.write(b"x")
    for conteudo in ("[nao json", json.dumps(["../fora.npz"]), json.dumps({"a": 1}), json.dumps([])):
        with open(os.path.join(base, "work", "stream_val.json"), "w", encoding="utf-8") as f:
            f.write(conteudo)
        assert ww.cache_members("work") == [], conteudo


def test_porta_do_work_tar_barra_nome_de_teste_e_a_do_test_tar_barra_o_resto():
    limpo = ["stamp.json", "clips_pos_val.npz", "stream_val.json"]
    assert ww.cache_gate("work", limpo) == []
    for n in ("clips_pos_test.npz", "stream_test.json", "stream_test_ab_0.npz", "stream_test.npz",
              "clips_neg_test.p0of3.npz", "./stream_test.json"):
        assert ww.cache_gate("work", limpo + [n]) == [n], n
    assert ww.cache_gate("test", ["stream_test.json", "clips_pos_test.npz"]) == []
    assert ww.cache_gate("test", ["stream_test.json", "feat_pos.npy", "stamp.json"]) == ["feat_pos.npy", "stamp.json"]


def test_predicado_de_teste_so_pega_as_formas_oficiais():
    oficiais = ["stream_test.json", "stream_test.npz", "stream_test_aaaaaaaaaaaa_0.npz",
                "stream_test_aaaaaaaaaaaa_0.npz.emb.npz", "stream_test.json.tmp123", "stream_test_extra_0.npz",
                "clips_pos_test.npz", "clips_sent_test.p0of3.npz", "clips_pos_test_clone.p0of3.npz"]
    outros = ["stream_testing.npz", "stream_test2.json", "stream_val.json", "clips_pos_testing.npz", "feat_pos.npy"]
    assert all(ww.is_test_artifact(n) for n in oficiais)
    assert not any(ww.is_test_artifact(n) for n in outros)
    assert ww.cache_gate("work", outros) == []  # um nome parecido não é barrado no work.tar
    assert ww.cache_gate("test", ["stream_test.json", "stream_testing.npz"]) == ["stream_testing.npz"]


def test_manifesto_so_publica_shard_do_proprio_split(monkeypatch, tmp_path):
    base = str(tmp_path)
    os.makedirs(os.path.join(base, "work"))
    monkeypatch.setattr(ww, "ROOT", base)
    teste, val = ["stream_test_aaaaaaaaaaaa_0.npz"], ["stream_val_bbbbbbbbbbbb_0.npz"]
    arq = {n: b"x" for n in teste + val + ["stream_testing.npz", "clips_pos_val.npz"]}
    arq["stream_val.json"] = json.dumps(teste).encode()  # o manifesto do dev cita um shard do teste
    arq["stream_test.json"] = json.dumps(val).encode()  # e o do teste cita um shard do dev
    for n, d in arq.items():
        with open(os.path.join(base, "work", n), "wb") as f:
            f.write(d)
    assert ww.cache_members("work") == ["clips_pos_val.npz", "stream_testing.npz"]
    assert ww.cache_members("test") == []
    assert ww.stream_shard_files("val") == [] and ww.stream_shard_files("test") == []  # nem o leitor
    with open(os.path.join(base, "work", "stream_val.json"), "w", encoding="utf-8") as f:
        json.dump(val, f)
    assert ww.cache_members("work") == sorted(["clips_pos_val.npz", "stream_testing.npz", "stream_val.json"] + val)
    # o nome numerado da rodada anterior (`stream_<split>_<i>.npz`) segue valendo
    with open(os.path.join(base, "work", "stream_val_0.npz"), "wb") as f:
        f.write(b"x")
    with open(os.path.join(base, "work", "stream_val.json"), "w", encoding="utf-8") as f:
        json.dump(["stream_val_0.npz"], f)
    assert "stream_val_0.npz" in ww.cache_members("work") and "stream_val.json" in ww.cache_members("work")


def _tar_de(tar, itens):
    with tarfile.open(tar, "w") as t:
        for nome, tipo, dados in itens:
            info = tarfile.TarInfo(nome)
            if tipo == "arq":
                info.size = len(dados)
                t.addfile(info, io.BytesIO(dados))
            else:
                info.type = {"link": tarfile.SYMTYPE, "hard": tarfile.LNKTYPE, "dir": tarfile.DIRTYPE,
                             "chr": tarfile.CHRTYPE, "blk": tarfile.BLKTYPE, "fifo": tarfile.FIFOTYPE}[tipo]
                info.linkname = dados
                t.addfile(info)


def test_confere_o_tar_pelo_tipo_e_pelo_nome_antes_de_extrair(tmp_path):
    tar = str(tmp_path / "t.tar")
    _tar_de(tar, [("stamp.json", "arq", b"x"), ("clips_pos_val.npz", "arq", b"x")])
    assert ww.cache_check("work", tar) == []
    for ruim in (("notes.json", "link", "/etc/hostname"), ("notes.json", "hard", "stamp.json"),
                 ("../fora.txt", "arq", b"x"), ("/abs.txt", "arq", b"x"), ("sub/a.json", "arq", b"x"),
                 ("sub", "dir", "")):
        _tar_de(tar, [("stamp.json", "arq", b"x"), ruim])
        assert ww.cache_check("work", tar), ruim
    _tar_de(tar, [("stamp.json", "arq", b"x"), ("stream_test.json", "arq", b"x")])
    assert ww.cache_check("work", tar)  # nome de teste no work.tar
    assert ww.cache_check("test", tar)  # e o resto no test.tar
    _tar_de(tar, [("stream_test.json", "arq", b"x"), ("clips_pos_test.npz", "link", "x")])
    assert ww.cache_check("test", tar)
    with open(tar, "wb") as f:
        f.write(b"isto nao e um tar" * 100)
    assert ww.cache_check("work", tar)  # ilegível


def test_membro_de_dispositivo_ou_fifo_e_recusado_nos_dois_tars(tmp_path):
    # O nome é válido para o tar (plano, e do tar certo): só o tipo do cabeçalho é o que sobra para recusar.
    tar = str(tmp_path / "t.tar")
    for kind, bom, nome in (("work", "stamp.json", "clips_pos_val.npz"), ("test", "stream_test.json", "clips_pos_test.npz")):
        _tar_de(tar, [(bom, "arq", b"x"), (nome, "arq", b"x")])
        assert ww.cache_check(kind, tar) == [], kind  # o controle: os mesmos nomes, como arquivos
        for tipo in ("chr", "blk", "fifo"):
            _tar_de(tar, [(bom, "arq", b"x"), (nome, tipo, "")])
            assert [nome in p and "arquivo regular" in p for p in ww.cache_check(kind, tar)] == [True], (kind, tipo)


# ---------------------------------------------------------------- o que o tar traz contra o report.json da origem
def _sha(dados):
    return hashlib.sha256(dados).hexdigest()


def _stream_em_bytes(split, n=3, geracao="aaaaaaaaaaaa"):
    """Os arquivos de um stream publicado (manifesto e `n` shards, com bytes quaisquer) e a lista de nomes."""
    nomes = [f"stream_{split}_{geracao}_{i}.npz" for i in range(n)]
    arq = {nome: nome.encode() for nome in nomes}
    arq[f"stream_{split}.json"] = json.dumps(nomes).encode()
    return arq, nomes


def _grava_tar(tar, arq):
    _tar_de(tar, [(n, "arq", d) for n, d in arq.items()])


def test_gate_confere_a_lista_e_os_hashes_do_que_o_tar_traz(tmp_path):
    # Cada defeito deixa o tar legível, com nomes planos e do tipo certo; só o conteúdo não é o do report.
    for kind, split in (("work", "val"), ("test", "test")):
        arq, nomes = _stream_em_bytes(split)
        arq = dict(arq, **({"stamp.json": b"x"} if kind == "work" else {}))
        man = f"stream_{split}.json"
        origem = str(tmp_path / f"origem-{kind}")
        _relatorio_de(origem, shards_sha256={split: {n: _sha(arq[n]) for n in nomes}})
        tar = str(tmp_path / f"{kind}.tar")
        _grava_tar(tar, arq)
        assert ww.cache_check(kind, tar, origem) == [], kind  # o controle
        sem = lambda *fora: {k: v for k, v in arq.items() if k not in fora}  # noqa: E731
        casos = {
            "shard ausente": sem(nomes[2]),
            "manifesto ausente": sem(man),
            "lista truncada": dict(sem(nomes[2]), **{man: json.dumps(nomes[:2]).encode()}),
            "ordem trocada": dict(arq, **{man: json.dumps(nomes[::-1]).encode()}),
            "shard com outros bytes": dict(arq, **{nomes[1]: b"outro"}),
            "manifesto que cita um shard que o tar não traz": dict(arq, **{man: json.dumps(nomes + [f"stream_{split}_aaaaaaaaaaaa_9.npz"]).encode()}),
            "manifesto ilegível": dict(arq, **{man: b"{"}),
        }
        for caso, a in casos.items():
            _grava_tar(tar, a)
            assert ww.cache_check(kind, tar, origem), (kind, caso)
    os.remove(os.path.join(origem, "report.json"))  # sem report não há como conferir
    _grava_tar(tar, arq)
    assert ww.cache_check("test", tar, origem)
    with open(os.path.join(origem, "report.json"), "w", encoding="utf-8") as f:
        f.write("[]")  # um JSON que não é um objeto
    assert ww.cache_check("test", tar, origem)


def test_gate_recusa_shard_base_a_mais_no_tar_mesmo_com_os_citados_certos(tmp_path):
    # O tar traz o manifesto e cada shard que ele cita, com o hash do report; o que sobra é um shard base da
    # mesma divisão que ninguém cita. Ele entraria em work/ (e o eval de teste o leria).
    for kind, split in (("work", "val"), ("test", "test")):
        arq, nomes = _stream_em_bytes(split)
        arq = dict(arq, **({"stamp.json": b"x"} if kind == "work" else {}))
        origem = str(tmp_path / f"origem-{kind}")
        _relatorio_de(origem, shards_sha256={split: {n: _sha(arq[n]) for n in nomes}})
        tar = str(tmp_path / f"{kind}.tar")
        _grava_tar(tar, arq)
        assert ww.cache_check(kind, tar, origem) == [], kind  # o controle
        extras = {
            "outra geração": f"stream_{split}_bbbbbbbbbbbb_0.npz",
            "shard numerado da rodada antiga": f"stream_{split}_7.npz",
            "embeddings de um shard": f"{nomes[0]}.emb.npz",
            "arquivo único v1 ao lado do manifesto": f"stream_{split}.npz",
            # um split que as etapas não leem: sem a união dos splits do próprio tar, entraria sem conferência
            "shard base de outro split": "stream_train_aaaaaaaaaaaa_0.npz",
        }
        for caso, nome in extras.items():
            _grava_tar(tar, dict(arq, **{nome: b"a mais"}))
            assert [nome in p for p in ww.cache_check(kind, tar, origem)] == [True], (kind, caso)


def test_gate_exige_a_lista_do_split_no_report_e_recusa_o_v1(tmp_path):
    arq, nomes = _stream_em_bytes("val")
    com_val = {n: _sha(arq[n]) for n in nomes}
    tar, origem = str(tmp_path / "work.tar"), str(tmp_path / "origem")
    _grava_tar(tar, dict(arq, **{"stamp.json": b"x"}))
    sem_stream = {"stamp.json": b"x", "clips_pos_val.npz": b"c"}
    v1 = dict(sem_stream, **{"stream_val.npz": b"v1"})

    def gate(shards, conteudo, kind="work", small=False):
        _relatorio_de(origem, shards_sha256=shards)
        _grava_tar(tar, conteudo)
        return ww.cache_check(kind, tar, origem, small)

    assert gate({"val": com_val}, dict(arq)) == []
    # O report sem a lista de `val` não prova nada sobre o stream que o eval pontuaria: recusa, com ou sem stream.
    assert gate({}, sem_stream) and gate({}, arq) and gate({"fixture": {}}, sem_stream)
    # O v1 (o report lista `{}`) não tem hash por shard, e o `drop` apagaria o arquivo: recusado no dev e no teste.
    assert gate({"val": {}}, v1)
    assert gate({"val": {}}, sem_stream)
    assert gate({"val": {}}, dict(arq, **{"stream_val.npz": b"v1"}))
    assert gate({"test": {}}, {"stream_test.npz": b"v1"}, kind="test")
    # No smoke o fixture também é exigido; fora dele, um split listado confere e um não listado só pode faltar.
    fx, fx_nomes = _stream_em_bytes("fixture")
    ambos = dict(arq, **fx)
    lista = {"val": com_val, "fixture": {n: _sha(fx[n]) for n in fx_nomes}}
    assert gate(lista, ambos, small=True) == [] and gate(lista, ambos) == []
    assert gate({"val": com_val}, ambos, small=True)  # o smoke sem o fixture no report
    assert gate({"val": com_val}, ambos)  # o tar traz um fixture que o report não lista
    assert gate(lista, dict(arq))  # o report lista o fixture, e o tar não o traz


def test_o_tar_e_conferido_pelo_que_traz_e_nao_pelo_que_ja_estava_em_work(monkeypatch, tmp_path):
    # work/ já tem o stream inteiro (e o `verify` sobre ele passa); o tar restaurado não tem um shard.
    base = str(tmp_path / "run")
    _work_de_um_run_completo(monkeypatch, base)
    completo = _shards_do_work(base, "test")
    origem = str(tmp_path / "r0")
    _relatorio_de(origem, shards_sha256={"test": completo})
    assert ww.cache_verify("test", origem) == []
    lido = {n: open(os.path.join(base, "work", n), "rb").read() for n in list(completo) + ["stream_test.json"]}
    tar = str(tmp_path / "test.tar")
    _grava_tar(tar, lido)
    assert ww.cache_check("test", tar, origem) == []
    _grava_tar(tar, {n: d for n, d in lido.items() if n != sorted(completo)[2]})
    assert ww.cache_check("test", tar, origem)


def test_subcomando_gate_com_a_pasta_de_origem_sai_com_1_quando_o_conteudo_difere(tmp_path):
    arq, nomes = _stream_em_bytes("val")
    tar, origem = str(tmp_path / "work.tar"), str(tmp_path / "origem")
    _grava_tar(tar, arq)
    for lista, saida in (({n: _sha(arq[n]) for n in nomes}, 0), ({n: "0" * 64 for n in nomes}, 1)):
        _relatorio_de(origem, shards_sha256={"val": lista})
        with pytest.raises(SystemExit) as e:
            ww.main(["cache", "gate", "work", tar, origem])
        assert e.value.code == saida, lista
    with pytest.raises(SystemExit) as e:  # sem a pasta, só os membros: como antes
        ww.main(["cache", "gate", "work", tar])
    assert e.value.code == 0


# ---------------------------------------------------------------- hashes contra o report.json da origem
def _relatorio_de(pasta, **chaves):
    os.makedirs(pasta, exist_ok=True)
    with open(os.path.join(pasta, "report.json"), "w", encoding="utf-8") as f:
        json.dump(chaves, f, indent=1)


def _shards_do_work(base, split):
    return {os.path.basename(p): ww.sha256_file(p) for p in ww.stream_shard_files(split)}


def test_hash_dev_confere_cada_shard_com_o_report_do_wwcache(monkeypatch, tmp_path):
    base = str(tmp_path / "run")
    _work_de_um_run_completo(monkeypatch, base)
    origem = str(tmp_path / "origem")
    certo = {"val": _shards_do_work(base, "val"), "fixture": {}}
    _relatorio_de(origem, shards_sha256=certo)
    assert ww.cache_verify("dev", origem) == []
    errado = {"val": dict(certo["val"])}
    nome = sorted(errado["val"])[1]
    errado["val"][nome] = "0" * 64
    _relatorio_de(origem, shards_sha256=errado)
    assert [nome in p for p in ww.cache_verify("dev", origem)] == [True]
    del errado["val"][nome]  # um shard que o report não lista também é diferença
    _relatorio_de(origem, shards_sha256=errado)
    assert len(ww.cache_verify("dev", origem)) == 1
    os.remove(os.path.join(origem, "report.json"))  # sem report não há como conferir
    assert ww.cache_verify("dev", origem)


def test_hash_do_teste_le_so_os_shards_de_teste(monkeypatch, tmp_path):
    base = str(tmp_path / "run")
    _work_de_um_run_completo(monkeypatch, base)
    origem = str(tmp_path / "r0")
    _relatorio_de(origem, shards_sha256={"val": {"x": "0" * 64}, "test": _shards_do_work(base, "test")})
    assert ww.cache_verify("test", origem) == []
    _relatorio_de(origem, shards_sha256={"val": {}, "test": {n: "1" * 64 for n in _shards_do_work(base, "test")}})
    assert len(ww.cache_verify("test", origem)) == 3  # 50 s em shards de 20 s


def test_hash_exige_a_lista_inteira_que_o_report_publicou(monkeypatch, tmp_path):
    # Manifesto ausente, shard ausente e lista truncada: cada shard que sobrou tem o hash certo,
    # mas o conjunto não é o do report, e o conferido para antes de qualquer pontuação.
    for kind, split, pasta in (("dev", "val", "origem"), ("test", "test", "r0")):
        base = str(tmp_path / f"run-{kind}")
        _work_de_um_run_completo(monkeypatch, base)
        origem = str(tmp_path / pasta)
        completo = _shards_do_work(base, split)
        assert len(completo) == 3
        _relatorio_de(origem, shards_sha256={split: completo})
        assert ww.cache_verify(kind, origem) == []
        man = os.path.join(base, "work", f"stream_{split}.json")
        com_manifesto = open(man, encoding="utf-8").read()
        nomes = json.loads(com_manifesto)
        os.rename(man, man + ".fora")  # manifesto ausente, shards todos lá
        assert ww.cache_verify(kind, origem), (kind, "manifesto ausente")
        os.rename(man + ".fora", man)
        os.rename(os.path.join(base, "work", nomes[2]), os.path.join(base, "work", nomes[2] + ".fora"))
        assert ww.cache_verify(kind, origem), (kind, "shard ausente")
        os.rename(os.path.join(base, "work", nomes[2] + ".fora"), os.path.join(base, "work", nomes[2]))
        with open(man, "w", encoding="utf-8") as f:
            json.dump(nomes[:2], f)  # lista truncada: os dois shards citados têm o hash do report
        assert ww.cache_verify(kind, origem), (kind, "lista truncada")
        with open(man, "w", encoding="utf-8") as f:
            json.dump(nomes[::-1], f)  # os mesmos três shards, cada um com o hash do report, em outra ordem
        assert ww.cache_verify(kind, origem), (kind, "outra ordem")
        with open(man, "w", encoding="utf-8") as f:
            f.write(com_manifesto)
        assert ww.cache_verify(kind, origem) == []


def test_hash_do_teste_sem_shards_no_report_nao_confere_nada_e_recusa(monkeypatch, tmp_path):
    base = str(tmp_path / "run")
    os.makedirs(os.path.join(base, "work"))  # o test.tar restaurado não trouxe stream algum
    monkeypatch.setattr(ww, "ROOT", base)
    origem = str(tmp_path / "r0")
    _relatorio_de(origem, shards_sha256={"val": {}, "test": {}})
    assert ww.cache_verify("test", origem)  # um R0 sem shards de teste listados não prova nada


def test_hash_da_cabeca_e_do_onnx_contra_o_wwhead(monkeypatch, tmp_path):
    base = str(tmp_path / "run")
    os.makedirs(os.path.join(base, "out"))
    monkeypatch.setattr(ww, "ROOT", base)
    for nome, conteudo in (("head.pt", b"cabeca"), (f"{ww.NAME}.onnx", b"onnx")):
        with open(os.path.join(base, "out", nome), "wb") as f:
            f.write(conteudo)
    origem = str(tmp_path / "escolhida")
    h, o = (hashlib.sha256(b).hexdigest() for b in (b"cabeca", b"onnx"))
    _relatorio_de(origem, head_sha256=h, onnx_sha256=o)
    assert ww.cache_verify("head", origem) == []
    _relatorio_de(origem, head_sha256="0" * 64, onnx_sha256=o)
    assert len(ww.cache_verify("head", origem)) == 1
    _relatorio_de(origem, head_sha256=h, onnx_sha256="0" * 64)
    assert len(ww.cache_verify("head", origem)) == 1


def test_subcomando_cache_imprime_os_membros_e_sai_com_1_quando_ha_diferenca(monkeypatch, tmp_path, capsys):
    base = str(tmp_path / "run")
    _work_de_um_run_completo(monkeypatch, base)
    monkeypatch.setattr(ww, "DEV_ONLY", False)  # `main` troca a global; o monkeypatch a devolve ao fim
    tars = {}
    for nome, itens in (("limpo", [("stamp.json", "arq", b"x"), ("clips_pos_val.npz", "arq", b"x")]),
                        ("com-teste", [("stamp.json", "arq", b"x"), ("stream_test.json", "arq", b"x")]),
                        ("so-teste", [("stream_test.json", "arq", b"x"), ("stamp.json", "arq", b"x")]),
                        ("com-link", [("stamp.json", "arq", b"x"), ("notes.json", "link", "stamp.json")])):
        tars[nome] = str(tmp_path / f"{nome}.tar")
        _tar_de(tars[nome], itens)
    for argv, saida in ((["cache", "members", "test"], 0),
                        (["cache", "gate", "work", tars["limpo"]], 0),
                        (["cache", "gate", "work", tars["com-teste"]], 1),
                        (["cache", "gate", "work", tars["com-link"]], 1),
                        (["cache", "gate", "test", tars["so-teste"]], 1),
                        (["cache", "gate", "work", str(tmp_path / "nao-existe.tar")], 1),
                        (["cache", "verify", "dev", str(tmp_path / "sem-report")], 1)):
        with pytest.raises(SystemExit) as e:
            ww.main(argv + ["--small", "--dev-only"])
        assert e.value.code == saida, argv
    saida_stdout = capsys.readouterr().out
    assert "stream_test.json" in saida_stdout.splitlines()  # o `members test` imprimiu um nome por linha


# ---------------------------------------------------------------- sample
def test_sample_completo_le_so_o_shard_0_do_teste(monkeypatch, tmp_path):
    # O smoke lê o fixture inteiro (F-04, em test_negatives); a execução completa, só o shard 0 do teste.
    src, _, _ = test_export.stream_sintetico(tmp_path)
    pedidos = []
    monkeypatch.setattr(ww, "stream_shard_path", lambda split, i: pedidos.append((split, i)) or src)
    ex.sample(os.path.join(str(tmp_path), "check.wav"))
    assert pedidos == [("test", 0)]
