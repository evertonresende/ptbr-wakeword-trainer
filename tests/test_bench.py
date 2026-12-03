"""O `ww.py bench` e o manifesto `out/wake.json` (T23).

Tudo sintético e pequeno: o `openwakeword.Model` e o torch são objetos falsos, e o relógio também. O que
roda de verdade é o cálculo das estatísticas, o tamanho pedido ao shard, o manifesto e o JSON escrito.
O laço de tempo e a contagem de parâmetros com os módulos de verdade rodam antes de tudo no smoke da T24.

Roda com `.venv/bin/python -m pytest -q tests/test_bench.py`.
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
import ww  # noqa: E402

MEL, EMB = "melspectrogram.onnx", "embedding_model.onnx"


def _escreve(caminho, dados):
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    with open(caminho, "wb") as f:
        f.write(dados)
    return dados


def _pasta(monkeypatch, base, report=None, faltando=()):
    """Os três ONNX e o report.json de um run, em `base`; devolve os bytes de cada arquivo."""
    monkeypatch.setattr(ww, "ROOT", base)
    arq = {f"{ww.NAME}.onnx": ("out", b"cabeca"), MEL: ("models", b"mel"), EMB: ("models", b"embedding")}
    dados = {}
    for nome, (pasta, d) in arq.items():
        if nome not in faltando:
            dados[nome] = _escreve(os.path.join(base, pasta, nome), d)
    if report is not False:
        rel = {"threshold_from_val": 0.995, "patience_from_val": 3} if report is None else report
        _escreve(os.path.join(base, "out", "report.json"), json.dumps(rel).encode())
    return dados


# ---------------------------------------------------------------- estatísticas
def test_estatisticas_de_lista_fixa_de_tempos_sem_o_aquecimento():
    # 26 tempos enormes de aquecimento (fora das contas) e depois 1 ms, 2 ms … 100 ms.
    tempos = [5.0] * ww.WARM + [k / 1000 for k in range(1, 101)]
    st = ww.block_stats(tempos)
    assert st["blocks"] == 100
    assert st["p50_ms"] == pytest.approx(50.5)
    assert st["p95_ms"] == pytest.approx(95.05)
    assert st["mean_ms"] == pytest.approx(50.5)
    assert st["rtf"] == pytest.approx(50.5 / 80)  # a média dividida pelos 80 ms de cada quadro
    assert set(st) == {"blocks", "p50_ms", "p95_ms", "mean_ms", "rtf"}


def test_estatisticas_sem_quadro_depois_do_aquecimento_param():
    with pytest.raises(SystemExit):
        ww.block_stats([0.001] * ww.WARM)


def test_aquecimento_do_bench_e_o_mesmo_do_export():
    assert ww.WARM == ex.WARM


# ---------------------------------------------------------------- o tamanho pedido ao shard
def _shard_falso(monkeypatch, segundos, nome="stream_test_aaaaaaaaaaaa_0.npz", menos=0):
    pedidos, lidos = [], []
    monkeypatch.setattr(ww, "stream_shard_path", lambda split, i: pedidos.append((split, i)) or os.path.join("work", nome))
    monkeypatch.setattr(ww, "_shard_header", lambda fn, key="x": ((segundos * ww.SR - menos,), np.dtype(np.int16)))
    monkeypatch.setattr(ww, "_shard_read", lambda fn, key, a, b: lidos.append((a, b)) or np.zeros(b - a, np.int16))
    return pedidos, lidos


def test_o_bench_pede_600_s_do_shard_0_do_teste_sem_small(monkeypatch):
    pedidos, lidos = _shard_falso(monkeypatch, 600)
    x = ww.bench_audio(False, False)
    assert pedidos == [("test", 0)] and lidos == [(0, 600 * ww.SR)]
    assert len(x) == 600 * ww.SR and x.dtype == np.int16


def test_o_bench_pede_300_s_do_shard_0_do_fixture_com_small(monkeypatch):
    pedidos, lidos = _shard_falso(monkeypatch, 360)  # o shard do small tem 360 s (T21)
    x = ww.bench_audio(True, False)
    assert pedidos == [("fixture", 0)] and lidos == [(0, 300 * ww.SR)]
    assert len(x) == 300 * ww.SR


def test_o_bench_do_dev_only_le_o_shard_0_do_dev_e_o_smoke_com_dev_only_le_o_fixture(monkeypatch):
    for small, dev, split, seg in ((False, True, "val", 600), (True, True, "fixture", 300)):
        pedidos, lidos = _shard_falso(monkeypatch, seg)
        ww.bench_audio(small, dev)
        assert pedidos == [(split, 0)] and lidos == [(0, seg * ww.SR)], (small, dev)


def test_shard_mais_curto_que_o_pedido_para_com_o_nome_dele_e_nada_e_lido(monkeypatch):
    # nunca um bench mais curto: 1 amostra a menos já para
    for small, seg in ((False, 600), (True, 300)):
        nome = f"stream_x_{seg}_0.npz"
        _, lidos = _shard_falso(monkeypatch, seg, nome, menos=1)
        with pytest.raises(SystemExit) as e:
            ww.bench_audio(small, False)
        assert nome in str(e.value), (small, str(e.value))
        assert lidos == [], small


# ---------------------------------------------------------------- o manifesto
def test_manifesto_tem_todas_as_chaves_com_o_sha256_de_cada_arquivo(monkeypatch, tmp_path):
    base = str(tmp_path)
    dados = _pasta(monkeypatch, base)
    ww.write_manifest()
    with open(os.path.join(base, "out", "wake.json"), encoding="utf-8") as f:
        m = json.load(f)
    assert m == {
        "format": "openwakeword-onnx/1", "sample_rate": 16000, "block_samples": 1280,
        "head": f"{ww.NAME}.onnx", "melspec": MEL, "embedding": EMB,
        "threshold": 0.995, "patience": 3, "warmup_blocks": ww.WARM, "phrase": ww.POS_TEXTS[0],
        "sha256": {n: hashlib.sha256(d).hexdigest() for n, d in dados.items()},
    }
    assert set(m["sha256"]) == {f"{ww.NAME}.onnx", MEL, EMB}  # nomes soltos: o save() copia os três para a mesma pasta


def test_manifesto_usa_o_limiar_e_a_paciencia_do_report(monkeypatch, tmp_path):
    base = str(tmp_path)
    _pasta(monkeypatch, base, report={"threshold_from_val": 0.9, "patience_from_val": 1, "val_curves": []})
    ww.write_manifest()
    m = json.load(open(os.path.join(base, "out", "wake.json"), encoding="utf-8"))
    assert (m["threshold"], m["patience"]) == (0.9, 1)


def test_manifesto_sem_report_ou_sem_arquivo_para_com_o_nome_dele(monkeypatch, tmp_path):
    base = str(tmp_path / "sem-report")
    _pasta(monkeypatch, base, report=False)
    with pytest.raises(SystemExit) as e:
        ww.write_manifest()
    assert "report.json" in str(e.value)
    assert not os.path.exists(os.path.join(base, "out", "wake.json"))
    for nome in (f"{ww.NAME}.onnx", MEL, EMB):
        base = str(tmp_path / f"sem-{nome}")
        _pasta(monkeypatch, base, faltando=(nome,))
        with pytest.raises(SystemExit) as e:
            ww.write_manifest()
        assert nome in str(e.value), nome
        assert not os.path.exists(os.path.join(base, "out", "wake.json")), nome


def test_manifesto_de_report_sem_limiar_para_com_o_nome_da_chave(monkeypatch, tmp_path):
    base = str(tmp_path)
    _pasta(monkeypatch, base, report={"val_curves": []})
    with pytest.raises(SystemExit) as e:
        ww.write_manifest()
    assert "threshold_from_val" in str(e.value)


def test_manifesto_com_limiar_ou_paciencia_de_outro_tipo_para_com_o_nome_da_chave(monkeypatch, tmp_path):
    ruins = [("threshold_from_val", {"threshold_from_val": "0.9", "patience_from_val": 3}),
             ("patience_from_val", {"threshold_from_val": 0.9, "patience_from_val": None}),
             ("threshold_from_val", {"threshold_from_val": True, "patience_from_val": 3}),
             ("patience_from_val", {"threshold_from_val": 0.9, "patience_from_val": [3]})]
    for i, (chave, rel) in enumerate(ruins):
        base = str(tmp_path / f"r{i}")
        _pasta(monkeypatch, base, report=rel)
        with pytest.raises(SystemExit) as e:
            ww.write_manifest()
        assert chave in str(e.value), rel
        assert not os.path.exists(os.path.join(base, "out", "wake.json")), rel


def test_manifesto_com_o_nome_da_palavra_igual_ao_de_um_modelo_base_para_com_o_nome(monkeypatch, tmp_path):
    # O save() copia os três ONNX para a mesma pasta: com o mesmo nome, o modelo base cobriria a cabeça.
    for nome in ("melspectrogram", "embedding_model"):
        base = str(tmp_path / nome)
        _pasta(monkeypatch, base)
        monkeypatch.setattr(ww, "NAME", nome)
        _escreve(os.path.join(base, "out", f"{nome}.onnx"), b"cabeca")
        with pytest.raises(SystemExit) as e:
            ww.write_manifest()
        assert f"{nome}.onnx" in str(e.value), nome
        assert not os.path.exists(os.path.join(base, "out", "wake.json")), nome


# ---------------------------------------------------------------- o bench inteiro, com o Model e o relógio falsos
def _model_falso(monkeypatch, quadros, passo=0.002):
    """`openwakeword.model.Model` falso e um relógio que anda `passo` s a cada `predict`."""
    reg = {"init": None, "janelas": []}
    relogio = [0.0]

    class Model:
        def __init__(self, **kw):
            reg["init"] = kw
            self.models = {ww.NAME: object()}

        def predict(self, janela):
            reg["janelas"].append(np.array(janela))
            relogio[0] += passo
            return {ww.NAME: 0.0}

    mod = types.ModuleType("openwakeword.model")
    mod.Model = Model
    pacote = types.ModuleType("openwakeword")
    pacote.model = mod
    monkeypatch.setitem(sys.modules, "openwakeword", pacote)
    monkeypatch.setitem(sys.modules, "openwakeword.model", mod)
    monkeypatch.setattr(ww.time, "perf_counter", lambda: relogio[0])
    x = (np.arange(quadros * ww.FRAME) % 30000).astype(np.int16)
    monkeypatch.setattr(ww, "bench_audio", lambda small, dev_only: x)
    monkeypatch.setattr(ww, "head_params", lambda: 213889)
    return reg, x


def test_o_bench_mede_cada_quadro_de_80_ms_em_1_thread_e_grava_o_json(monkeypatch, tmp_path):
    base = str(tmp_path)
    _pasta(monkeypatch, base)
    _escreve(os.path.join(base, "models", "melspectrogram_1760.tflite"), b"1234567")
    reg, x = _model_falso(monkeypatch, 40)
    monkeypatch.setattr(ww, "DEV_ONLY", False)
    ww.cmd_bench(False)
    # o Model é aberto como o do eval, mas com um núcleo só
    assert reg["init"]["inference_framework"] == "onnx" and reg["init"]["ncpu"] == 1
    assert reg["init"]["wakeword_models"] == [os.path.join(base, "out", f"{ww.NAME}.onnx")]
    # todo quadro de 1280 amostras, em ordem, sem pular quadro
    assert len(reg["janelas"]) == 40 and all(len(j) == ww.FRAME for j in reg["janelas"])
    assert all(np.array_equal(j, x[i * ww.FRAME: (i + 1) * ww.FRAME]) for i, j in enumerate(reg["janelas"]))
    b = json.load(open(os.path.join(base, "out", "bench.json"), encoding="utf-8"))
    assert b["blocks"] == 40 - ww.WARM and b["threads"] == 1 and b["head_params"] == 213889
    assert b["p50_ms"] == pytest.approx(2.0) and b["p95_ms"] == pytest.approx(2.0)
    assert b["mean_ms"] == pytest.approx(2.0) and b["rtf"] == pytest.approx(2.0 / 80)
    # só os arquivos que existem: a cabeça, os dois ONNX e o TFLite do mel, e mais nada
    assert b["bytes"] == {f"{ww.NAME}.onnx": 6, MEL: 3, EMB: 9, "melspectrogram_1760.tflite": 7}
    # o manifesto sai junto, antes da medição
    assert os.path.exists(os.path.join(base, "out", "wake.json"))


def test_o_bench_sem_arquivo_do_manifesto_para_antes_de_medir(monkeypatch, tmp_path):
    base = str(tmp_path)
    _pasta(monkeypatch, base, faltando=(EMB,))
    reg, _ = _model_falso(monkeypatch, 40)
    with pytest.raises(SystemExit) as e:
        ww.cmd_bench(False)
    assert EMB in str(e.value) and reg["janelas"] == [] and reg["init"] is None
    assert not os.path.exists(os.path.join(base, "out", "bench.json"))


def test_o_bench_leva_o_small_e_o_dev_only_ao_audio(monkeypatch, tmp_path):
    base = str(tmp_path)
    _pasta(monkeypatch, base)
    _model_falso(monkeypatch, 40)
    pedidos = []
    monkeypatch.setattr(ww, "bench_audio", lambda small, dev_only: pedidos.append((small, dev_only)) or np.zeros(40 * ww.FRAME, np.int16))
    monkeypatch.setattr(ww, "DEV_ONLY", True)
    ww.cmd_bench(True)
    assert pedidos == [(True, True)]


def test_contagem_de_parametros_soma_o_numel_da_cabeca(monkeypatch):
    p = lambda n: types.SimpleNamespace(numel=lambda: n)  # noqa: E731
    monkeypatch.setattr(ww, "build_head", lambda: types.SimpleNamespace(parameters=lambda: [p(10), p(5), p(1)]))
    assert ww.head_params() == 16


# ---------------------------------------------------------------- a linha de comando
def test_bench_e_um_comando_do_ww_e_vai_ao_cmd_bench_com_o_small_e_o_dev_only(monkeypatch, tmp_path):
    monkeypatch.setattr(ww, "ROOT", str(tmp_path))
    monkeypatch.setattr(ww, "DEV_ONLY", False)
    visto = []
    monkeypatch.setattr(ww, "cmd_bench", lambda small: visto.append((small, ww.DEV_ONLY)))
    ww.main(["bench"])
    os.remove(os.path.join(str(tmp_path), "work", "stamp.json"))  # o stamp prende o --small da chamada anterior
    ww.main(["bench", "--small", "--dev-only"])
    assert visto == [(False, False), (True, True)]
