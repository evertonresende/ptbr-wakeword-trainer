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
    assert info.subtype == "PCM_16"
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
    assert audio.dtype == np.int16
    # os trechos livres vêm dos vãos entre eventos: não cobrem nenhum evento original
    for a, b in fala_livre:
        assert b - a >= 1.0
        assert not any(e[1] < b and e[2] > a for e in ev), (a, b)
    # e, no wav montado, sobra tempo fora das margens de todas as falas usadas
    coberto = sum(u["new_end"] + ex.SAMPLE_AFTER - (u["new_start"] - ex.SAMPLE_BEFORE) for u in usadas)
    assert dur - coberto >= 30.0, (dur, coberto)


def test_amostra_poe_o_aquecimento_antes_do_primeiro_evento(tmp_path):
    # Uma positiva em 1,2 s: o vão antes dela é curto demais para as margens, mas tem que haver
    # pelo menos WARM blocos de fala livre ANTES dela no wav, ou ela cai no aquecimento do check.
    ev = [("pos", 1.2, 2.2), ("pos", 30.0, 31.0), ("pos", 40.0, 41.0), ("pos", 50.0, 51.0),
          ("pos", 60.0, 61.0)]
    ev += [("neg", float(t), float(t) + 1.0) for t in (80, 90, 100, 110, 120)]
    rng = np.random.default_rng(2)
    dur = 160.0
    n = int(dur * 16000)
    x = (rng.standard_normal(n) * 1000).astype(np.int16)
    src = os.path.join(str(tmp_path), "stream_test.npz")
    np.savez(src, x=x, events=json.dumps(ev), hours=dur / 3600)
    dst = os.path.join(str(tmp_path), "check.wav")
    usadas = ex.sample(dst, src=src)

    warm = ex.WARM * ex.FRAME / 16000
    # `new_start` já vem depois das 1 s de margem; o que tem que valer WARM blocos é o áudio
    # livre antes da margem, ou um evento cairia no aquecimento que o `check` descarta.
    assert all(u["new_start"] - ex.SAMPLE_BEFORE >= warm - 1e-6 for u in usadas), usadas
    info = sf.info(dst)
    assert info.frames / info.samplerate <= 180.0


def test_amostra_nao_passa_de_180s_nem_aborta_com_vaos_de_4s(tmp_path):
    # 10 falas de 12,4 s com margem formam janelas de 14,9 s (duas coladas, as outras com 4 s de
    # vão). As janelas ocupam 149 s, então `room` = 31 s, e nove vãos de 4 s não cabem inteiros
    # (só dão 28 s). Antes o código pulava o vão que não cabia e abortava com 28 s; agora trunca
    # os 3 s restantes e fecha em 180 s exatos em amostras, sem passar do teto por arredondamento.
    dur_ev, win = 12.4, 14.9
    wins, w0 = [], 0.0
    for k in range(10):
        wins.append((w0, w0 + win))
        w0 += win + (0.0 if k == 0 else 4.0)  # a janela 1 cola na 0; as demais têm 4 s de vão
    ev = []
    for k, (wa, _) in enumerate(wins):
        a = wa + 1.0
        ev.append(("pos" if k % 2 == 0 else "neg", a, a + dur_ev))
    dur = wins[-1][1] + 0.5  # folga para o último evento não cair no teste de `b + after > dur`
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(int(dur * 16000)) * 1000).astype(np.int16)
    src = os.path.join(str(tmp_path), "stream_test.npz")
    np.savez(src, x=x, events=json.dumps(ev), hours=dur / 3600)

    d = np.load(src)
    audio, usadas, fala_livre = ex.build_sample(d["x"], json.loads(str(d["events"])))
    assert len(audio) <= int(ex.SAMPLE_MAX * 16000)
    assert len(usadas) == 10
    assert sum(b - a for a, b in fala_livre) >= 30.0


def test_amostra_fecha_vao_curto_sem_quebrar_o_aquecimento(tmp_path):
    # Primeiro vão de 1,5 s: um passo de aquecimento tira 1 s e sobra 0,5 s, e o vão seguinte
    # (15,5 s) fecharia os `WARM` blocos. Antes o resto < 1 s fazia o `break` e o head parava em
    # 1,5 s, abaixo dos 2,08 s. O certo é levar o vão inteiro de 1,5 s e seguir no seguinte.
    ev = [("pos", float(t), float(t) + 1.0) for t in (2.5, 12.5, 22.5, 32.5, 42.5)]
    ev += [("neg", float(t), float(t) + 1.0) for t in (60, 70, 80, 90, 100)]
    dur = 120.0
    rng = np.random.default_rng(4)
    x = (rng.standard_normal(int(dur * 16000)) * 1000).astype(np.int16)
    audio, usadas, fala_livre = ex.build_sample(x, ev)

    warm = ex.WARM * ex.FRAME / 16000
    assert min(u["new_start"] for u in usadas) - ex.SAMPLE_BEFORE >= warm - 1e-6
    assert sum(b - a for a, b in fala_livre) >= 30.0
    assert len(usadas) == 10


def test_amostra_usa_vaos_de_2s5_sem_descartar_sobra(tmp_path):
    # Dez falas de 12,47 s com margem ocupam 149,7 s, então `room` = 30,3 s e os vãos de 2,5 s
    # somam exatamente 30,0 s. O aquecimento precisa de 2,08 s, mas tirar 2,08 s do primeiro vão
    # deixaria 0,42 s, e um resto < 1 s seria descartado no corpo. Então, quando a sobra seria
    # < 1 s, o aquecimento leva o vão inteiro de 2,5 s, e a fala livre fecha os 30 s.
    dur_ev = 12.47
    ev = [("pos" if k % 2 == 0 else "neg", 3.5 + 17.47 * k, 3.5 + 17.47 * k + dur_ev)
          for k in range(10)]
    dur = ev[-1][2] + 1.5 + 5.0
    rng = np.random.default_rng(5)
    x = (rng.standard_normal(int(dur * 16000)) * 1000).astype(np.int16)
    audio, usadas, fala_livre = ex.build_sample(x, ev)

    assert len(audio) <= int(ex.SAMPLE_MAX * 16000)
    assert sum(b - a for a, b in fala_livre) >= 30.0
    assert len(usadas) == 10


def test_amostra_fecha_o_piso_quando_sobra_menos_de_1s(tmp_path):
    # Dez falas de 12,42 s com margem ocupam 149,2 s, então `room` = 30,8 s e os vãos somam
    # 61,63 s: o corpo chega a 29,9 s e o que sobra para o piso é < 1 s. Antes esse resto era
    # descartado e a amostra abortava com 29,9 s; agora ele fecha os 30 s mínimos.
    dur_ev = 12.42
    vaos = [7.69, 5.5, 6.22, 6.65, 4.78, 7.63, 7.81, 6.84, 6.59, 2.92]
    ev, t = [], 2.73
    for k in range(10):
        ev.append(("pos" if k % 2 == 0 else "neg", t, t + dur_ev))
        t += dur_ev + vaos[k]
    dur = ev[-1][2] + 1.5 + 0.5
    rng = np.random.default_rng(6)
    x = (rng.standard_normal(int(dur * 16000)) * 1000).astype(np.int16)
    audio, usadas, fala_livre = ex.build_sample(x, ev)

    assert len(audio) <= int(ex.SAMPLE_MAX * 16000)
    assert sum(b - a for a, b in fala_livre) >= 30.0
    assert len(usadas) == 10


def test_amostra_aceita_eventos_de_3_e_de_4_campos(tmp_path):
    # O cache v1 grava (kind, a, b, ...) só com três campos; o atual grava também a voz.
    # O `sample` do colab tem que montar o wav nos dois formatos.
    for i, com_voz in enumerate((False, True)):
        rng = np.random.default_rng(10 + i)
        n = int(120 * 16000)
        x = (rng.standard_normal(n) * 1000).astype(np.int16)
        ev = eventos()
        if com_voz:
            ev = [e + ("voz_a",) for e in ev]
        src = os.path.join(str(tmp_path), f"stream_{i}.npz")
        np.savez(src, x=x, events=json.dumps(ev), hours=120 / 3600)
        dst = os.path.join(str(tmp_path), f"check_{i}.wav")
        usadas = ex.sample(dst, src=src)
        assert len(usadas) >= 10, (com_voz, usadas)
        assert sf.info(dst).samplerate == 16000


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


def test_disparos_diferentes_quando_um_bloco_atrasa():
    # Mesma quantidade de disparos, mas um lado dispara um bloco depois: é `não`, porque o
    # instante mudou. Exercita a tolerância do `allclose` (até 1e-6 s), que separa os dois.
    sc = np.zeros(300, np.float32)
    sc[[50, 51, 52, 200, 201, 202]] = 1.0
    outro = np.zeros(300, np.float32)
    outro[[51, 52, 53, 201, 202, 203]] = 1.0  # os mesmos disparos, um bloco adiante
    t = (np.arange(len(sc)) + 1) * 0.08
    r = ex.compare_triggers(sc, t, outro, t, 0.5, patience=1)
    assert r["same"] is False
    assert len(r["tflite"]) == len(r["official"]) == 2
    assert np.allclose(r["official"] - r["tflite"], 0.08)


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
                        "test_disparos_diferentes_quando_falta_um_lado",
                        "test_disparos_diferentes_quando_um_bloco_atrasa",
                        "test_disparos_com_paciencia",
                        "test_importa_sem_tensorflow_tflite_litert"):
                fn()
            else:
                with tempfile.TemporaryDirectory() as d:
                    fn(d)
            print("ok", nome)
