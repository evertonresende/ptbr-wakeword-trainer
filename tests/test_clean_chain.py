"""Cadeia limpa de features: só numpy. O CI instala só requirements-dev.txt (sem onnx, torch ou tensorflow).

Roda com `.venv/bin/python -m pytest -q tests/test_clean_chain.py`. O que usa torch, TensorFlow ou
onnxruntime (build, check) fica sem teste aqui; devcheck e devgate rodam com torch falso.
"""
import hashlib
import os
import re
import sys

import numpy as np
import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import clean_chain as cc  # noqa: E402


def test_max_diff():
    a = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
    b = a + np.array([[0.0, 5e-5], [-2e-4, 0.0]], np.float32)
    assert abs(cc.max_diff(a, b) - 2e-4) < 1e-6
    assert cc.max_diff(a, a) == 0.0


def test_mel_quadros():
    assert cc.mel_ref(np.zeros(1760, np.float32)).shape == (8, 32)  # 1 + (1760 - 512) // 160
    assert cc.mel_ref(np.zeros(16000, np.float32)).shape == (97, 32)


def test_mel_silencio_fica_no_piso():
    assert np.allclose(cc.mel_ref(np.zeros(4000, np.float32)), -100.0)  # 10·log10(1e-10)


def test_mel_seno_cai_na_banda_que_cobre_a_frequencia():
    t = np.arange(16000) / 16000
    x = (10000 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    banda = int(np.argmax(cc.mel_ref(x).mean(axis=0)))
    bordas = cc.mel_edges_hz()
    assert bordas[banda] < 1000 < bordas[banda + 2]


def test_mel_piso_de_80_db_relativo_ao_maximo():
    t = np.arange(16000) / 16000
    x = np.concatenate([20000 * np.sin(2 * np.pi * 500 * t), np.zeros(8000)]).astype(np.float32)
    m = cc.mel_ref(x)
    assert m.min() >= m.max() - 80.0 - 1e-6
    assert np.isclose(m.min(), m.max() - 80.0)


def test_mel_bordas_vao_de_60_a_3800_hz():
    e = cc.mel_edges_hz()
    assert len(e) == 34 and np.isclose(e[0], 60.0) and np.isclose(e[-1], 3800.0)
    assert np.all(np.diff(e) > 0)


def test_kernel_dft_e_o_espectro_de_potencia_da_janela():
    f = np.random.default_rng(0).standard_normal(512) * 1000
    k = cc._dft_kernel() @ f
    esperado = np.abs(np.fft.rfft(f * cc.window())) ** 2
    assert np.allclose(k[:257] ** 2 + k[257:] ** 2, esperado, rtol=1e-4, atol=1e-6 * esperado.max())


def test_janela_periodica_de_400_no_meio_de_512():
    w = cc.window()
    assert len(w) == 512 and w[56] == 0 and w[:56].sum() == 0 and w[456:].sum() == 0
    assert np.isclose(w[256], 1.0)


def test_escala_mel_linear_ate_1_khz_e_log_acima():
    assert cc._hz_to_mel(1000) == 15
    assert np.isclose(cc._hz_to_mel(500), 7.5)
    assert np.isclose(cc._hz_to_mel(6400), 42)  # 15 + 27 passos de log(6,4) ÷ 27
    f = np.array([100.0, 900.0, 1000.0, 2500.0])
    assert np.allclose(cc._mel_to_hz(cc._hz_to_mel(f)), f)


def test_cada_filtro_mel_tem_area_1_em_hz():
    area = cc.mel_matrix().sum(1) * cc.SR / cc.N_FFT  # soma × largura de um bin
    assert area.shape == (32,) and np.allclose(area, 1.0, rtol=0.02)


def test_constantes_da_rede_do_notebook_de_origem():
    assert cc.BN_EPS == 1e-3 and cc.LEAKY == 0.2 and cc.FLOOR == -0.4


def test_centra_o_kernel_inicial():
    w = np.random.default_rng(0).standard_normal((3, 3, 1, 24)).astype(np.float32) + 0.5
    c = cc.centre_kernel(w)
    assert np.abs(c.mean(axis=(0, 1))).max() < 1e-6
    assert np.allclose(c - w, (c - w)[0, 0])  # só desloca, sem mudar a escala


def test_regra_de_sala_limpa():
    src = open(os.path.join(RAIZ, "clean_chain.py"), encoding="utf-8").read()
    assert not re.search(r"onnx\.load|numpy_helper|initializer|get_tensor_details", src)


def test_arquivo_de_origem_fixo():
    assert cc.ARCHIVE_SHA256 == "0f626c42009c1eb916401b7b2800229a211e43100115bc591b9afbf1b60da27f"
    assert cc.ARCHIVE_BYTES == 1336273


def test_origem_confere_tamanho_e_sha256(tmp_path, monkeypatch):
    f = tmp_path / "a.tar.gz"
    f.write_bytes(b"x" * 10)
    monkeypatch.setattr(cc, "ARCHIVE_BYTES", 10)
    monkeypatch.setattr(cc, "ARCHIVE_SHA256", hashlib.sha256(b"x" * 10).hexdigest())
    assert cc.check_archive(str(f)) == cc.ARCHIVE_SHA256
    monkeypatch.setattr(cc, "ARCHIVE_SHA256", "0" * 64)  # mesmo tamanho, outro conteúdo
    with pytest.raises(SystemExit, match="BLOQUEIO"):
        cc.check_archive(str(f))
    monkeypatch.setattr(cc, "ARCHIVE_BYTES", 11)
    with pytest.raises(SystemExit, match="BLOQUEIO"):
        cc.check_archive(str(f))


# Formas lidas do índice do checkpoint de origem em 2026-12-04 (decodificado em Python puro, sem TensorFlow).
CONV_SHAPES = [(3, 3, 1, 24), (1, 3, 24, 24), (3, 1, 24, 24), (1, 3, 24, 48), (3, 1, 48, 48), (1, 3, 48, 48),
               (3, 1, 48, 48), (1, 3, 48, 72), (3, 1, 72, 72), (1, 3, 72, 72), (3, 1, 72, 72), (1, 3, 72, 96)] + \
              [(3, 1, 96, 96), (1, 3, 96, 96)] * 3 + [(3, 1, 96, 96)] * 2
BN_CHANNELS = [24, 24, 24, 48, 48, 48, 48, 72, 72, 72, 72] + [96] * 8


def test_variaveis_batem_com_o_checkpoint_de_origem():
    sh = cc.variable_shapes()
    nomes = ["ZeroMeanConv2d", "Conv"] + [f"Conv_{i}" for i in range(1, 19)]
    assert [sh[n + "/weights"] for n in nomes] == CONV_SHAPES
    bn = ["BatchNorm"] + [f"BatchNorm_{i}" for i in range(1, 19)]
    for n, c in zip(bn, BN_CHANNELS):
        for parte in ("beta", "gamma", "moving_mean", "moving_variance"):
            assert sh[n + "/" + parte] == (c,)
    assert len(sh) == 20 + 19 * 4  # sem variável sobrando nem faltando


def test_rede_termina_em_um_vetor_de_96():
    assert cc.out_hw(76, 32) == (1, 1)
    assert cc.CHANNELS[-1] == 96


def test_load_arrays_dobra_a_normalizacao_e_centra_o_kernel_de_entrada():
    rng = np.random.default_rng(1)
    vars_ = {n: rng.uniform(0.5, 1.5, s).astype(np.float32) for n, s in cc.variable_shapes().items()}
    convs, bns = cc.load_arrays(vars_.__getitem__)
    assert len(convs) == 20 and len(bns) == 19
    assert np.abs(convs[0].mean(axis=(0, 1))).max() < 1e-6
    assert np.array_equal(convs[1], vars_["Conv/weights"])
    p = "BatchNorm_3/"
    s = vars_[p + "gamma"] / np.sqrt(vars_[p + "moving_variance"] + cc.BN_EPS)
    assert np.allclose(bns[3][0], s) and np.allclose(bns[3][1], vars_[p + "beta"] - vars_[p + "moving_mean"] * s)


def test_load_arrays_recusa_forma_errada():
    vars_ = {n: np.zeros(s, np.float32) for n, s in cc.variable_shapes().items()}
    vars_["Conv_5/weights"] = np.zeros((3, 1, 48, 72), np.float32)
    with pytest.raises(SystemExit, match="BLOQUEIO"):
        cc.load_arrays(vars_.__getitem__)


def test_trechos_de_15_s():
    sr = cc.SR
    assert cc.chunk_ranges(40 * sr, "cuts15") == [(0, 15 * sr), (15 * sr, 30 * sr), (30 * sr, 40 * sr)]
    # resto de menos de 3 s vai junto do trecho anterior
    assert cc.chunk_ranges(31 * sr, "cuts15") == [(0, 15 * sr), (15 * sr, 31 * sr)]
    assert cc.chunk_ranges(1 * sr, "cuts15") == []  # menos de 2 s fica sem janela
    # o corte vale também com resto de 2,5 s; com 3 s exatos o resto já é trecho próprio
    assert cc.chunk_ranges(int(32.5 * sr), "cuts15") == [(0, 15 * sr), (15 * sr, int(32.5 * sr))]
    assert cc.chunk_ranges(33 * sr, "cuts15") == [(0, 15 * sr), (15 * sr, 30 * sr), (30 * sr, 33 * sr)]


def test_trechos_de_120_s_com_aquecimento_e_fase():
    sr, n = cc.SR, 300 * cc.SR
    r = cc.chunk_ranges(n, "chunks120")
    assert r[0] == (160, 160 + 120 * sr)
    assert r[1] == (160 + 116 * sr, 160 + 240 * sr)  # 4 s de aquecimento antes do segundo lote
    assert r[-1][1] == n  # a passada cobre o fim do áudio


def test_trechos_do_streaming_de_80_ms():
    r = cc.chunk_ranges(10 * 1280, "steps1760")
    assert r[0] == (2560 - 1760, 2560) and r[-1] == (12800 - 1760, 12800)
    assert all(b - a == 1760 for a, b in r)


def test_pior_diferenca_sobre_os_trechos():
    x = np.zeros(40 * cc.SR, np.float32)
    a = lambda seg: seg[:3]
    b = lambda seg: seg[:3] + (1e-3 if len(seg) == 10 * cc.SR else 1e-6)  # só o último trecho (10 s) foge
    assert cc.worst_over_chunks(a, b, x, "cuts15") == pytest.approx(1e-3, rel=1e-3)


def test_passo_de_float16():
    a = np.array([1.0, 2.0, 100.0], np.float16)
    um_passo = a + np.spacing(a)
    assert cc.f16_diff(a, a) == (0, 0, 0.0)
    assert cc.f16_diff(a, um_passo)[:2] == (3, 0)  # diferem, mas por um passo só
    dois = um_passo + np.spacing(um_passo)
    assert cc.f16_diff(a, dois) == (3, 3, 0.125)  # o passo em 100 é 1/16


def test_perto_de_zero_vale_o_limite_absoluto():
    f = np.float16
    assert cc.f16_diff(f(1e-3), f(1.02e-3))[:2] == (1, 0)  # muitos passos de float16, mas só 2e-5
    assert cc.f16_diff(f(-1e-5), f(1e-5))[:2] == (1, 0)  # troca de sinal
    assert cc.f16_diff(f(1e-3), f(1.2e-3))[:2] == (1, 1)  # 2e-4 passa do limite
    assert cc.f16_diff(f(1.0), f(np.nan))[:2] == (1, 1)  # NaN conta como além
    assert cc.f16_diff(f(0.9990234375), f(1.0))[:2] == (1, 0)  # o passo do limite é o de 1,0, o maior dos dois


def test_float32_a_ate_tol_fica_dentro_depois_do_float16():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(200000) * 10.0 ** rng.uniform(-6, 1.3, 200000)).astype(np.float32)
    y = x + rng.uniform(-cc.TOL, cc.TOL, x.shape).astype(np.float32)
    assert cc.f16_diff(x, y)[1] == 0
    # 9e-5 em float32 vira dois passos (1,2e-4) em float16: o limite soma o passo e `tol`
    assert cc.f16_diff(np.float32([0.1000055]), np.float32([0.1000955]))[1] == 0


def _ponto(thr, pat, recall, fa, hard=0.0):
    return {"thr": thr, "patience": pat, "recall": recall, "fa_per_h": fa, "fa_real_speech": 1,
            "fa_tts_sentences": 0, "hard_neg_fired": hard}


def _pick(curve):
    ok = [r for r in curve if r["fa_per_h"] <= 0.5]
    return max(ok, key=lambda r: (r["recall"], -r["thr"])) if ok else None


def test_curvas_iguais_e_curvas_que_mudam_o_ponto():
    ca = [_ponto(0.5, 1, 0.9, 0.9), _ponto(0.9, 2, 0.8, 0.3)]
    assert cc.compare_curves(ca, [dict(p) for p in ca], _pick)["same_counts"]
    cb = [_ponto(0.5, 1, 0.9, 0.4), _ponto(0.9, 2, 0.8, 0.3)]  # o outro ponto passa a caber no limite
    r = cc.compare_curves(ca, cb, _pick)
    assert not r["same_pick"] and not r["same_counts"] and r["curve_points_differ"] == 1
    cc_ = [_ponto(0.5, 1, 0.9, 0.9), _ponto(0.9, 2, 0.8, 0.31)]  # mesmo ponto, outra taxa de alarme
    r = cc.compare_curves(ca, cc_, _pick)
    assert r["same_pick"] and not r["same_counts"]
    assert cc.compare_curves([_ponto(0.5, 1, 0.9, 0.9)], [_ponto(0.5, 1, 0.9, 0.9)], _pick)["same_pick"]  # sem ponto válido nos dois


def _fake_run(monkeypatch, st):
    """O caminho devgate -> c5 com torch e as curvas falsos: só a decisão do `c5` roda de verdade."""
    import types
    import ww

    class Net:
        def load_state_dict(self, sd):
            pass

        def eval(self):
            pass

    fake_torch = types.SimpleNamespace(load=lambda fn: {})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(ww, "build_head", lambda: Net())
    monkeypatch.setattr(ww, "load_stream", lambda split: st)
    # a "curva" depende só do valor do embedding do início: o ponto some se o embedding mudar muito
    monkeypatch.setattr(ww, "curves", lambda net, s: [_ponto(0.5, 1, 0.9, 0.3 if abs(float(s["emb"][0, 0]) - 1) < 0.5 else 0.9)])
    monkeypatch.setattr(ww, "pick", _pick)


def test_devgate_aceita_um_passo_de_float16_e_recusa_o_resto(monkeypatch, tmp_path, capsys):
    st = {"emb": np.ones((4, 96), np.float32), "times": np.arange(4.0)}
    _fake_run(monkeypatch, st)
    ok = tmp_path / "ok.npy"
    np.save(ok, st["emb"].astype(np.float16))
    assert cc.cmd_devgate("head.pt", str(ok)) is True
    assert "C5 pass" in capsys.readouterr().out
    um_passo = st["emb"].astype(np.float16) + np.spacing(np.float16(1.0))
    um = tmp_path / "um.npy"
    np.save(um, um_passo)  # difere por um passo de float16 em todo elemento: ainda vale
    assert cc.cmd_devgate("head.pt", str(um)) is True
    longe = tmp_path / "longe.npy"
    np.save(longe, st["emb"].astype(np.float16) * 2)
    assert cc.cmd_devgate("head.pt", str(longe)) is False
    forma = tmp_path / "forma.npy"
    np.save(forma, np.ones((3, 96), np.float16))
    assert cc.cmd_devgate("head.pt", str(forma)) is False
    capsys.readouterr()
    perto = tmp_path / "perto.npy"
    np.save(perto, st["emb"].astype(np.float16) + np.float16(0.01))  # o ponto e as contagens ficam
    assert cc.cmd_devgate("head.pt", str(perto)) is False  # os elementos passam do limite
    saida = capsys.readouterr().out
    assert "C5 pass" in saida and "C5 elementos acima" in saida


def _fake_devcheck(monkeypatch, st, saida):
    """devcheck com os pontos de contato falsos: liga os arquivos, lê o stream de dev e recalcula os embeddings."""
    import ww
    _fake_run(monkeypatch, st)
    ligados = []
    monkeypatch.setattr(cc, "_link_models", ligados.append)
    monkeypatch.setattr(cc, "_upstream_pair", lambda: "pasta-upstream")
    monkeypatch.setattr(ww, "load_audio_shards", lambda shards: ("audio", tuple(shards)))
    monkeypatch.setattr(ww, "stream_embeddings_shards", lambda audio: saida)
    return ligados


def test_devcheck_salva_o_npy_em_float16_e_liga_os_arquivos_certos(monkeypatch, tmp_path, capsys):
    st = {"emb": np.ones((4, 96), np.float32), "times": np.arange(4.0), "shards": ["s0"]}
    ligados = _fake_devcheck(monkeypatch, st, (np.ones((4, 96), np.float32), np.arange(4.0)))
    out = tmp_path / "limpo.npy"
    assert cc.cmd_devcheck("pasta-limpa", "head.pt", str(out)) is True
    assert ligados == ["pasta-limpa"]
    salvo = np.load(out)
    assert salvo.dtype == np.float16 and np.array_equal(salvo, np.ones((4, 96), np.float16))
    assert "C5 pass" in capsys.readouterr().out
    assert cc.cmd_devcheck("pasta-limpa", "head.pt", str(out), upstream=True) is True  # o controle liga o par do upstream
    assert ligados[-1] == "pasta-upstream"
    assert "controle" in capsys.readouterr().out


def test_devcheck_com_tempos_diferentes_da_C5_FAIL(monkeypatch, tmp_path, capsys):
    st = {"emb": np.ones((4, 96), np.float32), "times": np.arange(4.0), "shards": ["s0"]}
    _fake_devcheck(monkeypatch, st, (np.ones((4, 96), np.float32), np.arange(4.0) + 1))  # embeddings iguais
    assert cc.cmd_devcheck("pasta-limpa", "head.pt", str(tmp_path / "limpo.npy")) is False
    assert "C5 FAIL" in capsys.readouterr().out


def test_devcheck_sem_shards_do_stream_de_dev_da_BLOQUEIO(monkeypatch, tmp_path):
    st = {"emb": np.ones((4, 96), np.float32), "times": np.arange(4.0), "shards": []}
    _fake_devcheck(monkeypatch, st, (st["emb"], st["times"]))
    with pytest.raises(SystemExit, match="BLOQUEIO"):
        cc.cmd_devcheck("pasta-limpa", "head.pt", str(tmp_path / "limpo.npy"))
    assert not (tmp_path / "limpo.npy").exists()


def _pacote_falso(monkeypatch, tmp_path):
    import types
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    monkeypatch.setitem(sys.modules, "openwakeword", types.SimpleNamespace(__file__=str(pkg / "__init__.py")))
    return pkg / "resources" / "models"


def test_link_models_troca_um_link_velho(monkeypatch, tmp_path):
    res = _pacote_falso(monkeypatch, tmp_path)
    nova = tmp_path / "nova"
    nova.mkdir()
    res.mkdir(parents=True)
    (tmp_path / "velho.onnx").write_bytes(b"velho")
    os.symlink(tmp_path / "velho.onnx", res / "melspectrogram.onnx")
    cc._link_models(str(nova))
    for f in ("melspectrogram.onnx", "embedding_model.onnx"):
        assert os.path.islink(res / f) and os.readlink(res / f) == str(nova / f)
    assert (tmp_path / "velho.onnx").read_bytes() == b"velho"  # só o link some, nunca o alvo


def test_link_models_grava_o_caminho_absoluto_mesmo_com_pasta_relativa(monkeypatch, tmp_path):
    res = _pacote_falso(monkeypatch, tmp_path)
    (tmp_path / "rel").mkdir()
    monkeypatch.chdir(tmp_path)
    cc._link_models("rel")  # um link relativo apontaria para dentro da pasta do pacote
    assert os.readlink(res / "embedding_model.onnx") == str(tmp_path / "rel" / "embedding_model.onnx")


def test_link_models_recusa_um_arquivo_de_verdade(monkeypatch, tmp_path):
    res = _pacote_falso(monkeypatch, tmp_path)
    res.mkdir(parents=True)
    (res / "embedding_model.onnx").write_bytes(b"do pacote")
    with pytest.raises(SystemExit, match="BLOQUEIO"):
        cc._link_models(str(tmp_path))
    assert (res / "embedding_model.onnx").read_bytes() == b"do pacote"
    assert not os.path.islink(res / "embedding_model.onnx")


def test_devgate_recusa_curvas_sem_ponto_de_operacao(monkeypatch, tmp_path, capsys):
    st = {"emb": np.full((4, 96), 5.0, np.float32), "times": np.arange(4.0)}  # o falso só tem ponto perto de 1
    _fake_run(monkeypatch, st)
    npy = tmp_path / "igual.npy"
    np.save(npy, st["emb"].astype(np.float16))  # embeddings iguais, mas sem ponto de operação nos dois
    assert cc.cmd_devgate("head.pt", str(npy)) is False
    assert "C5 FAIL" in capsys.readouterr().out
