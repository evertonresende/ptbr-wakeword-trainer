"""A amostra de áudio do `check` e a comparação de disparos, sem GPU e sem TFLite.

O `sample` monta o wav a partir de um `stream_test.npz` sintético; os asserts olham o arquivo
escrito (16 kHz, até 3 min) e as falas usadas com as margens. A comparação de disparos é uma
função pura sobre numpy. Nada aqui importa tensorflow, tflite ou ai-edge-litert.

Roda com `.venv/bin/python -m pytest -q tests/test_export.py` ou `python tests/test_export.py`.
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import export_tflite as ex  # noqa: E402


def eventos():
    """5 positivas e 5 parecidas, cada uma com 1 s antes e 1,5 s depois; o resto é fala livre."""
    ev = [("pos", float(t), float(t) + 1.0) for t in (5, 15, 25, 35, 45)]
    ev += [("neg", float(t), float(t) + 1.0) for t in (60, 70, 80, 90, 100)]
    return ev


def stream_sintetico(tmp_path, dur=120.0):
    """Um npz no formato de work/stream_test.npz: x int16 mono e os eventos em JSON."""
    rng = np.random.default_rng(0)
    n = int(dur * 16000)
    x = (rng.standard_normal(n) * 1000).astype(np.int16)
    ev = eventos()
    src = os.path.join(str(tmp_path), "stream_test.npz")
    np.savez(src, x=x, events=json.dumps(ev), hours=dur / 3600)
    return src, x, ev


def test_amostra_sai_em_16k_com_ate_3min_e_as_margens(tmp_path):
    src, _, ev = stream_sintetico(tmp_path)
    dst = os.path.join(str(tmp_path), "check.wav")
    usadas = ex.sample(dst, src=src)

    info = sf.info(dst)
    assert info.samplerate == 16000
    assert info.channels == 1
    dur = info.frames / info.samplerate
    assert dur <= 180.0

    pos = [u for u in usadas if u["kind"] == "pos"]
    neg = [u for u in usadas if u["kind"] == "neg"]
    assert len(pos) >= 5 and len(neg) >= 5
    # cada fala usada veio do stream e tem a margem inteira dentro do wav
    for u in usadas:
        assert any(u["start"] == e[1] and u["end"] == e[2] for e in ev), u
        assert u["new_start"] - ex.SAMPLE_BEFORE >= -1e-9, u
        assert u["new_end"] + ex.SAMPLE_AFTER <= dur + 1e-9, u
        for v in usadas:
            if v is u:
                continue
            # nenhuma outra fala entra na margem desta
            assert not (v["new_start"] < u["new_end"] + ex.SAMPLE_AFTER
                        and v["new_end"] > u["new_start"] - ex.SAMPLE_BEFORE), (u, v)


def test_amostra_tem_30s_de_fala_livre_sem_evento(tmp_path):
    src, _, ev = stream_sintetico(tmp_path)
    d = np.load(src)
    audio, usadas, fala_livre = ex.build_sample(d["x"], json.loads(str(d["events"])))
    dur = len(audio) / 16000
    assert d["x"].dtype == np.int16
    # os trechos livres vêm dos vãos entre eventos: não cobrem nenhum evento original
    for a, b in fala_livre:
        assert b - a >= 1.0
        assert not any(e[1] < b and e[2] > a for e in ev), (a, b)
    # e, no wav montado, sobra tempo fora das margens de todas as falas usadas
    coberto = sum(u["new_end"] + ex.SAMPLE_AFTER - (u["new_start"] - ex.SAMPLE_BEFORE) for u in usadas)
    assert dur - coberto >= 30.0, (dur, coberto)


def test_amostra_falha_sem_5_de_cada_tipo(tmp_path):
    rng = np.random.default_rng(1)
    n = int(60 * 16000)
    x = (rng.standard_normal(n) * 1000).astype(np.int16)
    src = os.path.join(str(tmp_path), "stream_test.npz")
    np.savez(src, x=x, events=json.dumps([("pos", 10.0, 11.0)]), hours=60 / 3600)
    dst = os.path.join(str(tmp_path), "check.wav")
    try:
        ex.sample(dst, src=src)
    except SystemExit:
        return
    raise AssertionError("montou a amostra sem 5 positivas")


def test_disparos_iguais_quando_as_series_sao_iguais():
    sc = np.zeros(300, np.float32)
    sc[[50, 51, 52, 200, 201, 202]] = 1.0
    t = (np.arange(len(sc)) + 1) * 0.08
    r = ex.compare_triggers(sc, t, sc.copy(), t, 0.5, patience=1)
    assert r["same"] is True
    assert len(r["tflite"]) == len(r["official"]) == 2


def test_disparos_diferentes_quando_falta_um_lado():
    sc = np.zeros(300, np.float32)
    sc[[50, 51, 52, 200, 201, 202]] = 1.0
    outro = sc.copy()
    outro[200:203] = 0.0  # o segundo disparo só existe de um lado
    t = (np.arange(len(sc)) + 1) * 0.08
    r = ex.compare_triggers(sc, t, outro, t, 0.5, patience=1)
    assert r["same"] is False
    assert len(r["tflite"]) == 2 and len(r["official"]) == 1


def test_disparos_com_paciencia():
    sc = np.zeros(120, np.float32)
    sc[[10, 11]] = 1.0  # dois blocos seguidos: dispara com paciência 2
    sc[[60]] = 1.0  # um só: não dispara com paciência 2
    t = (np.arange(len(sc)) + 1) * 0.08
    r = ex.compare_triggers(sc, t, sc.copy(), t, 0.5, patience=2)
    assert r["same"] is True
    assert len(r["tflite"]) == 1


def test_importa_sem_tensorflow_tflite_litert():
    code = (
        "import sys\n"
        "class Bloqueia:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in {'tensorflow', 'tflite', 'ai_edge_litert'}:\n"
        "            raise ImportError('bloqueado: ' + name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Bloqueia())\n"
        "import export_tflite\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=RAIZ, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "ok" in r.stdout


if __name__ == "__main__":
    import tempfile

    for nome, fn in list(globals().items()):
        if nome.startswith("test_"):
            if nome in ("test_disparos_iguais_quando_as_series_sao_iguais",
                        "test_disparos_diferentes_quando_falta_um_lado", "test_disparos_com_paciencia",
                        "test_importa_sem_tensorflow_tflite_litert"):
                fn()
            else:
                with tempfile.TemporaryDirectory() as d:
                    fn(d)
            print("ok", nome)
