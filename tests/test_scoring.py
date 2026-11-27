"""O placar do teste (o que decide se um modelo presta). Roda com `python -m pytest tests` ou `python tests/test_scoring.py`."""
import json
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ww  # noqa: E402

DT = ww.FRAME / ww.SR  # 80 ms por bloco


def blocos(notas):
    sc = np.array(notas, np.float32)
    return sc, (np.arange(len(sc)) + 1) * DT


def test_paciencia_pede_blocos_seguidos():
    sc, t = blocos([0, 1, 0, 1, 1, 0, 1, 1, 1, 0])
    assert len(ww.triggers(sc, t, 0.5, patience=1)) == 1  # 1 s surdo engole os outros
    disparos = ww.triggers(sc, t, 0.5, patience=3)
    assert len(disparos) == 1 and np.isclose(disparos[0], t[8])  # só no 3º bloco seguido


def test_um_segundo_surdo_depois_de_disparar():
    sc, t = blocos([1] * 40)  # 3,2 s de nota alta
    disparos = ww.triggers(sc, t, 0.5)
    assert np.allclose(np.diff(disparos), 1.04)  # 13 blocos de 80 ms
    assert len(disparos) == 4


def test_placar_acerto_alarme_falso_e_horas_de_escuta():
    n = int(3600 / DT)  # 1 h de stream
    sc = np.zeros(n, np.float32)
    t = (np.arange(n) + 1) * DT
    eventos = [("pos", 100.0, 101.0), ("pos", 200.0, 201.0), ("neg", 300.0, 301.0), ("sent", 400.0, 403.0)]
    for seg in (100.5, 300.5, 1000.0, 2000.0):  # acerta 1 palavra, 1 parecida dispara, 2 alarmes soltos
        sc[int(seg / DT)] = 1
    r = ww.score_stream(sc, t, eventos, 1.0, 0.5)
    assert r["recall"] == 0.5 and r["hard_neg_fired"] == 1.0
    assert r["fa_real_speech"] == 2 and r["fa_tts_sentences"] == 0
    # as janelas da palavra e das parecidas (com 1 s de tolerância) não contam como escuta
    assert np.isclose(r["listen_h"], 1 - 3 * 2 / 3600)
    assert np.isclose(r["fa_per_h"], 2 / r["listen_h"])


def test_paciencia_nao_recomeca_depois_do_disparo():
    # nota alta sem parar, paciência 4: dispara no 4º bloco e depois a cada 13 (1 s surdo)
    sc, t = blocos([1] * 40)
    disparos = ww.triggers(sc, t, 0.5, patience=4)
    assert np.allclose(disparos, t[[3, 16, 29]])


def test_cada_disparo_numa_frase_comum_e_um_alarme_falso():
    n = int(3600 / DT)
    sc = np.zeros(n, np.float32)
    t = (np.arange(n) + 1) * DT
    eventos = [("sent", 400.0, 406.0)]
    for seg in (400.5, 402.5, 404.5):  # 3 disparos (2 s entre eles) dentro da MESMA frase
        sc[int(seg / DT)] = 1
    r = ww.score_stream(sc, t, eventos, 1.0, 0.5)
    assert r["fa_tts_sentences"] == 3 and r["fa_real_speech"] == 0
    assert np.isclose(r["fa_per_h"], 3 / r["listen_h"])


def test_dois_disparos_na_mesma_palavra_e_tolerancia():
    n = int(3600 / DT)
    sc = np.zeros(n, np.float32)
    t = (np.arange(n) + 1) * DT
    eventos = [("pos", 100.0, 101.0)]
    for seg in (100.5, 101.9):  # os dois dentro de [100, 101 + 1 s]: 1 acerto, 0 alarme
        sc[int(seg / DT)] = 1
    r = ww.score_stream(sc, t, eventos, 1.0, 0.5)
    assert r["recall"] == 1.0 and r["fa_real_speech"] == 0
    sc[:] = 0
    sc[int(102.3 / DT)] = 1  # depois da tolerância: não acerta, vira alarme falso
    r = ww.score_stream(sc, t, eventos, 1.0, 0.5)
    assert r["recall"] == 0.0 and r["fa_real_speech"] == 1


def test_palavra_invalida_falha_cedo(tmp_path=None):
    import tempfile
    d = tmp_path or tempfile.mkdtemp()
    f = os.path.join(str(d), "ruim.json")
    json.dump({"name": "Ruim!", "positives": "Ruim", "hard_negatives": ["x"]}, open(f, "w"))
    try:
        ww.load_word(f)
    except AssertionError:
        return
    raise AssertionError("aceitou palavra inválida")


def test_arquivos_de_palavra_bem_formados():
    for f in glob.glob(os.path.join(ww.ROOT, "words", "*.json")):
        w = json.load(open(f, encoding="utf-8"))
        assert w["name"] and w["positives"] and w["hard_negatives"], f
        palavra = w["positives"][0].lower()
        assert all(palavra in p.lower() for p in w["positives"]), f"{f}: positivo sem a palavra"
        assert not [n for n in w["hard_negatives"] if palavra in n.lower().split()], f"{f}: parecida com a palavra exata"


if __name__ == "__main__":
    for nome, fn in list(globals().items()):
        if nome.startswith("test_"):
            fn()
            print("ok", nome)
