"""O `mine` da R2 e o lote com o feat_mined (T25).

Tudo sintético: as features são arrays pequenos, e a nota da cabeça é falsa (a média da janela), então
o torch fica de fora. Os registros e o `drop` são os de verdade.

Roda com `.venv/bin/python -m pytest -q tests/test_mining.py`.
"""
import builtins
import contextlib
import json
import os
import shutil
import sys

import numpy as np
import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import test_cache as cache  # noqa: E402
import test_negatives as neg  # noqa: E402
import ww  # noqa: E402


def _media(x):
    """A nota falsa: a média da janela, então o valor gravado nela é a nota."""
    return x.mean(axis=(1, 2))


def _work(monkeypatch, base, partes):
    """work/ com as janelas dos valores dados por parte, e a cabeça que minera; a nota é `_media`."""
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    monkeypatch.setattr(ww, "ROOT", base)
    for k, vals in partes.items():
        a = np.stack([np.full((16, 96), v, np.float16) for v in vals]) if vals else np.zeros((0, 16, 96), np.float16)
        np.save(os.path.join(base, "work", f"feat_{k}.npy"), a)
    cabeca = os.path.join(base, "head.pt")
    with open(cabeca, "wb") as f:
        f.write(b"cabeca que minera")
    monkeypatch.setenv("WW_MINE_HEAD", cabeca)
    monkeypatch.setattr(ww, "head_scorer", lambda fn: _media)
    return cabeca


def test_mine_guarda_so_as_janelas_com_nota_de_pelo_menos_0_5(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    cabeca = _work(monkeypatch, base, {"speech": [0.2, 0.5, 0.7], "sent": [0.49, 0.9], "noise": [0.1],
                                       "musan": [0.6], "neg": [0.95], "pos": [0.99]})
    ww.cmd_mine(False)
    minado = np.load(os.path.join(base, "work", "feat_mined.npy"))
    assert minado.dtype == np.float16 and minado.shape == (4, 16, 96)
    # 0,5 entra e 0,49 fica fora; as parecidas (neg) e as positivas nunca são mineradas
    assert sorted(minado[:, 0, 0].tolist()) == sorted(np.float16([0.5, 0.6, 0.7, 0.9]).tolist())
    saida = capsys.readouterr().out.splitlines()
    assert "mined: 4" in saida and f"mine_head: {ww.sha256_file(cabeca)}" in saida
    with open(os.path.join(base, "work", ww.PROV_FILE), encoding="utf-8") as f:
        rec = json.load(f)["feat_mined.npy"]
    assert rec["values"] == {"mine_head": ww.sha256_file(cabeca)}
    assert sorted(rec["from"]) == ["feat_musan.npy", "feat_noise.npy", "feat_sent.npy", "feat_speech.npy"]


def test_mine_nao_abre_arquivo_de_dev_nem_de_teste(monkeypatch, tmp_path):
    base = str(tmp_path)
    _work(monkeypatch, base, {"speech": [0.7], "sent": [0.7], "noise": [0.7], "neg": [0.7]})
    outros = ["stream_val.json", "stream_val_aaaaaaaaaaaa_0.npz", "stream_fixture_aaaaaaaaaaaa_0.npz",
              "stream_test_aaaaaaaaaaaa_0.npz", "clips_pos_val.npz", "clips_pos_test.npz", "feat_neg.npy"]
    for n in outros[:-1]:
        with open(os.path.join(base, "work", n), "wb") as f:
            f.write(b"x")
    abertos, real = [], builtins.open

    def espia(f, *a, **k):
        abertos.append(os.path.basename(str(f)))
        return real(f, *a, **k)
    monkeypatch.setattr(builtins, "open", espia)
    ww.cmd_mine(False)
    monkeypatch.setattr(builtins, "open", real)
    assert {"feat_speech.npy", "feat_sent.npy", "feat_noise.npy"} <= set(abertos)  # o espião vê as leituras
    assert not set(abertos) & set(outros), abertos


def test_sem_janela_de_0_5_o_mine_grava_vazio_e_o_lote_fica_sem_mineracao(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    _work(monkeypatch, base, {"pos": [0.9], "neg": [0.1], "speech": [0.2], "sent": [0.3], "noise": [0.4]})
    ww.cmd_mine(False)
    minado = np.load(os.path.join(base, "work", "feat_mined.npy"))
    assert minado.shape == (0, 16, 96) and minado.dtype == np.float16
    assert "mined: 0" in capsys.readouterr().out.splitlines()
    monkeypatch.setenv("WW_MINE", "1")
    sizes = {k: len(np.load(ww.path("work", f"feat_{k}.npy"))) for k in ww.train_parts()}
    assert ww.train_mix(sizes) == neg.R0_LOTE


def test_lote_da_r2_sobre_a_r0_e_sobre_a_r1_tem_1024_negativas(monkeypatch, tmp_path):
    base = str(tmp_path)
    partes = {k: 5 for k in ("pos", "neg", "sent", "speech", "noise", "musan", "mined")}
    r2 = neg._lote(monkeypatch, base, partes, WW_MINE="1")
    assert r2 == dict(neg.R0_LOTE, speech=448, mined=128) and sum(r2.values()) == 1024
    r12 = neg._lote(monkeypatch, base, partes, WW_MINE="1", WW_MUSAN_TRAIN="1")
    assert r12 == dict(neg.R0_LOTE, speech=384, musan=64, mined=128) and sum(r12.values()) == 1024
    vazio = neg._lote(monkeypatch, base, dict(partes, mined=0), WW_MINE="1", WW_MUSAN_TRAIN="1")
    assert vazio == dict(neg.R0_LOTE, speech=512, musan=64)


def test_mine_windows_da_o_mesmo_resultado_em_qualquer_lote(monkeypatch, tmp_path):
    base = str(tmp_path)
    _work(monkeypatch, base, {"speech": [0.1, 0.6, 0.2, 0.8, 0.5]})
    tudo = ww.mine_windows(["feat_speech.npy"], _media)
    assert len(tudo) == 3
    for chunk in (1, 2, 3):
        assert np.array_equal(ww.mine_windows(["feat_speech.npy"], _media, chunk=chunk), tudo)


def test_mine_sem_a_cabeca_para_com_bloqueio_e_nao_grava_nada(monkeypatch, tmp_path):
    base = str(tmp_path)
    _work(monkeypatch, base, {"speech": [0.7]})
    for valor in ("", os.path.join(base, "ausente.pt")):
        monkeypatch.setenv("WW_MINE_HEAD", valor)
        with pytest.raises(SystemExit) as e:
            ww.cmd_mine(False)
        assert "BLOQUEIO" in str(e.value)
    assert not os.path.exists(os.path.join(base, "work", "feat_mined.npy"))


def test_feat_mined_do_mine_passa_no_drop_com_os_mesmos_bytes_da_cabeca(monkeypatch, tmp_path, capsys):
    base = str(tmp_path)
    cache._work_com_registros(monkeypatch, base)
    cabeca = os.path.join(base, "head.pt")
    with open(cabeca, "wb") as f:
        f.write(b"cabeca vencedora")
    monkeypatch.setenv("WW_MINE_HEAD", cabeca)
    monkeypatch.setattr(ww, "head_scorer", lambda fn: lambda x: np.ones(len(x), np.float32))
    ww.cmd_mine(False)
    assert cache._derruba(monkeypatch, base, capsys) == []
    # a mesma cabeça noutro caminho (a T27 lê a cópia do Drive): nada cai, e o mine pula a nota
    os.makedirs(os.path.join(base, "copia"))
    copia = os.path.join(base, "copia", "head.pt")
    shutil.copy(cabeca, copia)
    monkeypatch.setenv("WW_MINE_HEAD", copia)
    monkeypatch.setattr(ww, "head_scorer", lambda fn: pytest.fail("pontuou de novo um feat_mined válido"))
    assert cache._derruba(monkeypatch, base, capsys) == []
    ww.cmd_mine(False)
    # outra cabeça: o feat_mined cai
    with open(copia, "wb") as f:
        f.write(b"outra cabeca")
    assert cache._derruba(monkeypatch, base, capsys) == ["feat_mined.npy"]


def test_feat_musan_da_r1_cai_sem_a_variavel_e_leva_o_feat_mined_junto(monkeypatch, tmp_path, capsys):
    # sem WW_MUSAN_TRAIN=1 o mine nunca pontua o MUSAN: o feat_musan de um cache da R1 cai no drop
    base = str(tmp_path)
    monkeypatch.setattr(ww, "ROOT", base)
    os.makedirs(os.path.join(base, "work"))
    with open(ww.path("work", "split.json"), "w", encoding="utf-8") as f:
        json.dump({"val": {"musan": ["a.wav"]}, "test": {"musan": ["b.wav"]}}, f)
    cabeca = os.path.join(base, "head.pt")
    with open(cabeca, "wb") as f:
        f.write(b"cabeca")
    monkeypatch.setenv("WW_MINE_HEAD", cabeca)
    monkeypatch.setenv("WW_MUSAN_TRAIN", "1")
    for k in ("musan", "mined"):
        np.save(ww.path("work", f"feat_{k}.npy"), np.zeros((1, 16, 96), np.float16))
    ww.record_files(["feat_musan.npy", "feat_mined.npy"], False)
    assert ww.cmd_drop(False) == []
    monkeypatch.delenv("WW_MUSAN_TRAIN")
    assert ww.cmd_drop(False) == ["feat_mined.npy", "feat_musan.npy"]


def test_head_scorer_poe_a_rede_em_eval_aplica_a_sigmoide_e_recebe_float32(monkeypatch, tmp_path):
    # torch falso, mas o caminho é o de verdade: mine_windows -> head_scorer -> rede -> sigmoide
    import types
    base = str(tmp_path)
    os.makedirs(os.path.join(base, "work"))
    monkeypatch.setattr(ww, "ROOT", base)
    janelas = np.stack([np.full((16, 96), v, np.float16) for v in (0.0, 1.0, 2.0)])
    np.save(os.path.join(base, "work", "feat_speech.npy"), janelas)
    modos = []

    class T:
        def __init__(self, a):
            self.a = a

        def squeeze(self, d):
            return T(self.a.squeeze(d))

        def numpy(self):
            return self.a

    class Rede:
        eval_ligado = False

        def load_state_dict(self, sd):
            assert sd == "pesos"

        def eval(self):
            self.eval_ligado = True

        def __call__(self, t):
            modos.append(self.eval_ligado)
            return T((t.a.mean(axis=(1, 2)) - 1)[:, None])  # logits -1, 0, 1

    def de_numpy(x):
        assert x.dtype == np.float32  # float16 quebraria a rede real
        return T(x)

    fake = types.SimpleNamespace(
        load=lambda fn: "pesos", no_grad=lambda: contextlib.nullcontext(), from_numpy=de_numpy,
        sigmoid=lambda t: T(1 / (1 + np.exp(-t.a))))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(ww, "build_head", Rede)
    score = ww.head_scorer(os.path.join(base, "head.pt"))
    achado = ww.mine_windows(["feat_speech.npy"], score)
    assert modos == [True]  # eval ligado antes da primeira nota
    # com a sigmoide as notas são 0,27, 0,5 e 0,73; sem ela os logits -1, 0 e 1 só deixariam passar a última
    assert achado[:, 0, 0].tolist() == [1.0, 2.0]
