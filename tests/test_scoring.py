"""O placar do teste (o que decide se um modelo presta). Roda com `python -m pytest tests` ou `python tests/test_scoring.py`."""
import json
import glob
import os
import sys
import tempfile
import types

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
    eventos = [("pos", 100.0, 101.0, "voz_a"), ("pos", 200.0, 201.0, "voz_a"),
               ("neg", 300.0, 301.0, "voz_a"), ("sent", 400.0, 403.0, "voz_a")]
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
    eventos = [("sent", 400.0, 406.0, "voz_a")]
    for seg in (400.5, 402.5, 404.5):  # 3 disparos (2 s entre eles) dentro da MESMA frase
        sc[int(seg / DT)] = 1
    r = ww.score_stream(sc, t, eventos, 1.0, 0.5)
    assert r["fa_tts_sentences"] == 3 and r["fa_real_speech"] == 0
    assert np.isclose(r["fa_per_h"], 3 / r["listen_h"])


def test_dois_disparos_na_mesma_palavra_e_tolerancia():
    n = int(3600 / DT)
    sc = np.zeros(n, np.float32)
    t = (np.arange(n) + 1) * DT
    eventos = [("pos", 100.0, 101.0, "voz_a")]
    for seg in (100.5, 101.9):  # os dois dentro de [100, 101 + 1 s]: 1 acerto, 0 alarme
        sc[int(seg / DT)] = 1
    r = ww.score_stream(sc, t, eventos, 1.0, 0.5)
    assert r["recall"] == 1.0 and r["fa_real_speech"] == 0
    sc[:] = 0
    sc[int(102.3 / DT)] = 1  # depois da tolerância: não acerta, vira alarme falso
    r = ww.score_stream(sc, t, eventos, 1.0, 0.5)
    assert r["recall"] == 0.0 and r["fa_real_speech"] == 1


def test_intervalo_exato_de_poisson_por_hora():
    # 11 alarmes em 7,83 h (o teste da v1) e 0 em 24 h: os valores de "Why 24 h"
    lo, hi = ww.fa_ci(11, 7.83)
    assert round(lo, 2) == 0.70 and round(hi, 2) == 2.51
    lo, hi = ww.fa_ci(0, 24)
    assert lo == 0.0 and round(hi, 2) == 0.15


def test_intervalo_wilson_de_505_em_600():
    # o 84,2% da v1: scipy.stats.binomtest(505, 600).proportion_ci(method="wilson")
    lo, hi = ww.wilson(505, 600)
    assert round(lo, 4) == 0.8103 and round(hi, 4) == 0.8687


def test_cota_de_falas_por_falante():
    assert len(ww.speakers("test")) == 5 and len(ww.speakers("val")) == 3
    assert ww.shares(600, len(ww.speakers("test"))) == [120] * 5
    assert ww.shares(400, len(ww.speakers("val"))) == [134, 133, 133]
    # gen --part i/3: cada parte faz a cota inteira dos seus falantes; juntas dão as 600
    cotas = ww.shares(600, len(ww.speakers("test")))
    partes = [sum(cotas[k] for k in range(5) if k % 3 == i) for i in range(3)]
    assert partes == [240, 240, 120] and sum(partes) == 600


def test_recall_por_voz_e_pior_voz():
    n = int(3600 / DT)
    sc = np.zeros(n, np.float32)
    t = (np.arange(n) + 1) * DT
    eventos = [("pos", 100.0, 101.0, "voz_a"), ("pos", 200.0, 201.0, "voz_a"),
               ("pos", 300.0, 301.0, "voz_b"), ("pos", 400.0, 401.0, "voz_b")]
    for seg in (100.5, 200.5, 300.5):  # a voz_a acerta as duas; a voz_b, só uma
        sc[int(seg / DT)] = 1
    r = ww.score_stream(sc, t, eventos, 1.0, 0.5)
    a, b = r["recall_by_voice"]["voz_a"], r["recall_by_voice"]["voz_b"]
    assert (a["n"], a["hits"], a["recall"]) == (2, 2, 1.0)
    assert (b["n"], b["hits"], b["recall"]) == (2, 1, 0.5)
    assert b["lo"] < b["hi"] and r["worst_voice"] == "voz_b"


def test_recall_no_limite_de_fa():
    # Um ponto EXATAMENTE no limite (FA/h == 0,5 e == 1,0) é elegível e vence os de FA/h
    # menor. Com `<=` os recalls são 0,90 e 0,95; trocar por `<` derruba para 0,85 e 0,92.
    curva = [
        {"thr": 0.9, "patience": 1, "recall": 0.95, "fa_per_h": 2.0},
        {"thr": 0.8, "patience": 1, "recall": 0.85, "fa_per_h": 0.45},
        {"thr": 0.75, "patience": 1, "recall": 0.90, "fa_per_h": 0.5},
        {"thr": 0.7, "patience": 1, "recall": 0.80, "fa_per_h": 0.2},
        {"thr": 0.6, "patience": 1, "recall": 0.92, "fa_per_h": 0.9},
        {"thr": 0.5, "patience": 1, "recall": 0.95, "fa_per_h": 1.0},
    ]
    r = ww.recall_at_fa(curva)
    assert r["fa<=0.5"]["recall"] == 0.90
    assert r["fa<=1.0"]["recall"] == 0.95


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


def _cache(base, com_voz=False, com_clipes=True, fundo=("a.wav", "b.wav", "c.wav"),
           who_por_kind=None, com_textos=None):
    """Um `work/` sintético do split `val`: o stream e, se pedido, os clipes.

    Os eventos saem na ordem que o `build_stream` dá para a lista de fundo `fundo`.
    `com_voz` grava o formato v2, com a voz de cada um; sem ele o v1, sem voz. Um cache v2
    também grava o texto de cada fala junto do stream; `com_textos` (padrão: igual a
    `com_voz`) desliga essa gravação. Devolve `(tipo, voz, índice no arquivo, início)` por
    evento.
    """
    work = os.path.join(base, "work")
    os.makedirs(work, exist_ok=True)
    if who_por_kind is None:
        who_por_kind = {
            "pos": ["kokoro:af_nicole", "kokoro:af_nicole", "kokoro:bm_daniel", "kokoro:bm_daniel"],
            "neg": ["kokoro:af_nicole", "kokoro:bm_daniel", "kokoro:hf_beta"],
            "sent": ["kokoro:hf_beta", "kokoro:hf_beta"],
        }
    if com_clipes:
        for kind, who in who_por_kind.items():
            n = len(who)
            np.savez(os.path.join(work, f"clips_{kind}_val.npz"),
                     audio=np.zeros(n * 100, np.int16), offs=np.arange(n + 1) * 100,
                     who=np.array(who), text=np.array([f"{kind}{i}" for i in range(n)]))
    # A ordem original: a mesma sequência de chamadas que o build_stream faz ao rng.
    rng = np.random.default_rng(11)  # "val"
    rng.permutation(list(fundo))
    items = [(kind, w, j) for kind in ("pos", "neg", "sent")
             for j, w in enumerate(who_por_kind[kind])]
    items = [items[i] for i in rng.permutation(len(items))]
    events = [(kind, 10.0 + 4.0 * i, 11.0 + 4.0 * i) + ((w,) if com_voz else ())
              for i, (kind, w, _) in enumerate(items)]
    n = 2000  # 200 s de quadros: a exposição de escuta fica positiva depois das janelas
    times = (np.arange(n) + 1) * ww.FRAME / ww.SR
    emb = np.random.default_rng(0).standard_normal((n, 96)).astype(np.float16)
    extra = {}
    grava_texto = com_voz if com_textos is None else com_textos
    if grava_texto:
        extra["texts"] = json.dumps([f"{kind}{j}" for kind, _, j in items])
    np.savez(os.path.join(work, "stream_val.npz"), x=np.zeros(10, np.int16), emb=emb,
             times=times, events=json.dumps(events), hours=n * ww.FRAME / ww.SR / 3600, **extra)
    return [(kind, w, j, 10.0 + 4.0 * i) for i, (kind, w, j) in enumerate(items)]


def test_streams_cache_v1_sem_os_clipes_mantem_o_placar_e_sem_voz(tmp_path=None):
    # Antes, sem os clipes a retomada levantava FileNotFoundError; com uma lista de fundo
    # diferente, atribuía a voz errada. A voz de um evento legado não tem como ser
    # confirmada, então o recorte por voz fica indisponível e o placar agregado continua
    # igual ao da base (fcdd511), que pontuava esse cache sem olhar a voz.
    base = str(tmp_path) if tmp_path else tempfile.mkdtemp()
    raiz, fala = ww.ROOT, ww.speech_files
    ww.ROOT = base
    ww.speech_files = lambda role, small: ["a.wav", "b.wav", "c.wav"]
    try:
        _cache(base, com_clipes=False)
        st = ww.streams(False, splits=("val",))["val"]
        assert [len(e) for e in st["events"]] == [4] * 9 and all(e[3] is None for e in st["events"])
        # É esta chamada que `curves` (treino) e `cmd_eval` fazem com st["events"].
        r = ww.score_stream(np.zeros(len(st["times"]), np.float32), st["times"], st["events"], st["hours"], 0.5)
        assert (r["n_pos"], r["n_hard_neg"], r["n_sent"]) == (4, 3, 2)
        assert r["recall_by_voice"] is None and r["worst_voice"] is None
        assert "não confirmada" in r["recall_by_voice_unavailable"]
        st2 = ww.streams(False, splits=("val",), with_x=True)["val"]  # o caminho da avaliação
        assert len(st2["x"]) == 10 and all(e[3] is None for e in st2["events"])
        # O placar desta série é o que a base calculava: nenhuma coluna mudou.
        n = int(3600 / DT)
        sc = np.zeros(n, np.float32)
        t = (np.arange(n) + 1) * DT
        eventos = [("pos", 100.0, 101.0, None), ("pos", 200.0, 201.0, None),
                   ("neg", 300.0, 301.0, None), ("sent", 400.0, 403.0, None)]
        for seg in (100.5, 300.5, 1000.0, 2000.0):
            sc[int(seg / DT)] = 1
        r = ww.score_stream(sc, t, eventos, 1.0, 0.5)
        assert r["recall"] == 0.5 and r["hard_neg_fired"] == 1.0
        assert r["fa_real_speech"] == 2 and r["fa_tts_sentences"] == 0
        assert np.isclose(r["listen_h"], 1 - 3 * 2 / 3600)
        assert np.isclose(r["fa_per_h"], 2 / r["listen_h"])
        assert r["recall_by_voice"] is None
    finally:
        ww.ROOT, ww.speech_files = raiz, fala


def test_streams_cache_v1_com_os_clipes_de_outra_lista_nao_da_voz_errada(tmp_path=None):
    # Os clipes originais estão no disco, mas a lista de fundo mudou: a retomada antiga
    # refazia a ordem com a lista do momento e chutava a voz (11 de 12 eventos errados).
    # O evento legado não ganha voz nenhuma.
    base = str(tmp_path) if tmp_path else tempfile.mkdtemp()
    raiz, fala = ww.ROOT, ww.speech_files
    outra = ["d.wav", "e.wav", "f.wav", "g.wav", "h.wav"]
    ww.ROOT = base
    ww.speech_files = lambda role, small: outra
    try:
        items = _cache(base, com_clipes=True, fundo=("a.wav", "b.wav", "c.wav"))
        esperadas = [w for _, w, _, _ in items]
        # A retomada antiga, chamada agora, daria outra ordem: qualquer voz sairia errada.
        rng = np.random.default_rng(11)
        rng.permutation(outra)
        who = [w for kind in ("pos", "neg", "sent") for w in np.load(os.path.join(base, "work", f"clips_{kind}_val.npz"))["who"]]
        assert [who[i] for i in rng.permutation(len(who))] != esperadas
        st = ww.streams(False, splits=("val",))["val"]
        assert all(e[3] is None for e in st["events"])
        r = ww.score_stream(np.zeros(len(st["times"]), np.float32), st["times"], st["events"], st["hours"], 0.5)
        assert r["recall_by_voice"] is None and r["worst_voice"] is None
    finally:
        ww.ROOT, ww.speech_files = raiz, fala


def test_streams_cache_v2_mantem_a_voz_de_cada_evento(tmp_path=None):
    # O cache atual grava a voz: a retomada a mantém, sem passar pelo disco dos clipes.
    base = str(tmp_path) if tmp_path else tempfile.mkdtemp()
    raiz, fala = ww.ROOT, ww.speech_files
    ww.ROOT = base
    ww.speech_files = lambda role, small: ["a.wav", "b.wav", "c.wav"]
    try:
        items = _cache(base, com_voz=True, com_clipes=False)
        st = ww.streams(False, splits=("val",))["val"]
        assert [e[3] for e in st["events"]] == [w for _, w, _, _ in items]
        r = ww.score_stream(np.zeros(len(st["times"]), np.float32), st["times"], st["events"], st["hours"], 0.5)
        assert set(r["recall_by_voice"]) == {w for (kind, w, _, _) in items if kind == "pos"}
        assert r["recall_by_voice_unavailable"] is None
    finally:
        ww.ROOT, ww.speech_files = raiz, fala


DIAG = """
import json, runpy, sys, types
sys.path.insert(0, RAIZ)
import numpy as np
import ww
ww.ROOT = BASE
ww.speech_files = lambda role, small: FUNDO
torch = types.ModuleType("torch")  # diag importa; o head e a nota em lote são falsos
torch.load = lambda fn: {}
sys.modules["torch"] = torch
ww.build_head = lambda: types.SimpleNamespace(load_state_dict=lambda sd: None, eval=lambda: None)
ww.batch_scores = lambda net, emb, times: (np.load(BASE + "/sc.npy"), times[15:])
sys.argv = ["diag.py", "val"]
runpy.run_path(RAIZ + "/diag.py", run_name="__main__")
"""


def _diag_saida(base, com_voz, fundo=("a.wav", "b.wav", "c.wav"), itens=None):
    """Roda o `diag.py` pela entrada principal (o bloco `__main__`) e devolve a saída.

    `itens`, se dado, é a ordem já montada num `work/` existente: a chamada não o refaz.
    """
    import subprocess
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    items = itens if itens is not None else _cache(base, com_voz=com_voz, com_clipes=True)
    work = os.path.join(base, "work")
    os.makedirs(os.path.join(base, "out"), exist_ok=True)
    json.dump({"val": {"thr": 0.5, "patience": 1}}, open(os.path.join(base, "out", "val_pick.json"), "w"))
    # Um disparo no meio da primeira palavra e outro no meio da primeira parecida.
    tempos = np.load(os.path.join(work, "stream_val.npz"))["times"][15:]
    sc = np.zeros(len(tempos), np.float32)
    for kind in ("pos", "neg"):
        inicio = next(t for k, _, _, t in items if k == kind)
        sc[int(np.argmin(np.abs(tempos - (inicio + 0.5))))] = 1.0
    np.save(os.path.join(base, "sc.npy"), sc)
    drv = os.path.join(base, "drv.py")
    with open(drv, "w") as f:
        f.write("RAIZ = %r\nBASE = %r\nFUNDO = %r\n" % (raiz, base, list(fundo)) + DIAG)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, drv], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_diag_main_le_os_dois_formatos_de_evento(tmp_path=None):
    # A entrada principal do diag tem que rodar com eventos de 3 campos (cache v1) e de 4.
    # Com a voz gravada, ela aparece e a parecida que disparou vem pelo texto; num cache v1 a
    # ordem não é confirmável, então a voz fica indisponível e o placar sai igual.
    base = str(tmp_path) if tmp_path else tempfile.mkdtemp()
    raiz, fala = ww.ROOT, ww.speech_files
    ww.ROOT = base
    ww.speech_files = lambda role, small: ["a.wav", "b.wav", "c.wav"]
    try:
        itens = _cache(base, com_clipes=True)  # a ordem dos eventos, igual nos dois formatos
        j_neg = next(j for k, _, j, _ in itens if k == "neg")
        texto = f"neg{j_neg}"
        novo = _diag_saida(base, com_voz=True, fundo=("a.wav", "b.wav", "c.wav"))
        velho = _diag_saida(base, com_voz=False)
        placar = [l for l in novo.splitlines() if "limiar 0.5" in l]
        assert placar and placar == [l for l in velho.splitlines() if "limiar 0.5" in l]
        assert "recall 25.0%" in placar[0]
        assert "kokoro:af_nicole" in novo and "voz não confirmada" not in novo
        assert f"{texto} 1/1" in novo
        # Sem voz gravada não há contra o que conferir a ordem: nada de voz nem de texto.
        assert "voz não confirmada" in velho and "kokoro:" not in velho
        assert "parecidas que dispararam" not in velho and texto not in velho
    finally:
        ww.ROOT, ww.speech_files = raiz, fala


def test_diag_nao_troca_o_texto_de_dois_clipes_da_mesma_voz(tmp_path=None):
    # Duas parecidas da mesma voz: com outra lista de fundo a retomada antiga mantinha a
    # sequência de tipos e vozes e trocava os dois clipes de posição, então o texto de neg1
    # saía como neg0. O texto gravado junto do stream é o único que vale.
    base = str(tmp_path) if tmp_path else tempfile.mkdtemp()
    raiz, fala = ww.ROOT, ww.speech_files
    ww.ROOT = base
    ww.speech_files = lambda role, small: ["a.wav", "b.wav", "c.wav"]
    voz = "kokoro:af_nicole"
    quem = {"pos": [voz, voz], "neg": [voz, voz], "sent": ["kokoro:hf_beta"]}
    try:
        itens = _cache(base, com_voz=True, com_clipes=True, who_por_kind=quem)
        inicio = next(t for k, _, _, t in itens if k == "neg")
        j_neg = next(j for k, _, j, t in itens if k == "neg" and t == inicio)
        assert j_neg == 1  # a primeira parecida é o segundo clipe do arquivo
        outra = [f"x{i}.wav" for i in range(50)]  # mesma sequência de tipos/vozes, clipes trocados
        novo = _diag_saida(base, com_voz=True, fundo=outra, itens=itens)
        assert f"neg{j_neg} 1/1" in novo
        assert "neg0" not in novo
    finally:
        ww.ROOT, ww.speech_files = raiz, fala


def test_diag_sem_o_texto_gravado_mostra_a_voz_e_texto_indisponivel(tmp_path=None):
    # Um cache v2 anterior a este texto não tem o texto de cada fala: as vozes gravadas
    # aparecem, mas o texto de cada parecida fica indisponível em vez de ser chutado.
    base = str(tmp_path) if tmp_path else tempfile.mkdtemp()
    raiz, fala = ww.ROOT, ww.speech_files
    ww.ROOT = base
    ww.speech_files = lambda role, small: ["a.wav", "b.wav", "c.wav"]
    try:
        itens = _cache(base, com_voz=True, com_clipes=True, com_textos=False)
        j_neg = next(j for k, _, j, _ in itens if k == "neg")
        novo = _diag_saida(base, com_voz=True, itens=itens)
        assert "kokoro:af_nicole" in novo
        assert "textos das parecidas indisponíveis" in novo
        assert "parecidas que dispararam" not in novo and f"neg{j_neg}" not in novo
    finally:
        ww.ROOT, ww.speech_files = raiz, fala


def test_streams_grava_o_texto_de_cada_fala_junto_do_evento(tmp_path=None):
    # O texto de cada fala entra no npz do stream, paralelo aos eventos, na ordem em que o
    # build_stream os insere (o clipe é identificado pelo primeiro valor do áudio).
    base = str(tmp_path) if tmp_path else tempfile.mkdtemp()
    raiz, fala, ler, posicionar, emb = ww.ROOT, ww.speech_files, ww.read, ww.place, ww.stream_embeddings_shards
    ww.ROOT = base
    ww.speech_files = lambda role, small: [os.path.join(base, f"{i}.wav") for i in range(3)]
    ww.read = lambda f: np.zeros(4800, np.float32)
    colocados = []

    def posicionar_falso(clip, bg, rng, n=ww.CLIP, end_jitter=0.3):
        colocados.append(int(round(float(clip[0]) * 32767)))
        return np.zeros(n, np.float32)

    ww.place = posicionar_falso

    def embeddings_falsos(shards, **kw):
        n = sum(len(s["x"]) for s in shards) // ww.FRAME
        return np.zeros((n, 96), np.float32), (np.arange(n) + 1) * ww.FRAME / ww.SR

    ww.stream_embeddings_shards = embeddings_falsos
    base_kind = {"pos": 1000, "neg": 2000, "sent": 3000}
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    for kind, inicio in base_kind.items():
        n = 2
        np.savez(os.path.join(base, "work", f"clips_{kind}_val.npz"),
                 audio=np.concatenate([np.full(100, inicio + j, np.int16) for j in range(n)]),
                 offs=np.arange(n + 1) * 100, who=np.array([f"voz:{kind}{j}" for j in range(n)]),
                 text=np.array([f"{kind}{j}" for j in range(n)]))
    try:
        st = ww.streams(False, splits=("val",))["val"]
        shard0 = ww.stream_shard_files("val")[0]
        textos = json.loads(str(np.load(shard0)["texts"]))
        assert len(textos) == len(st["events"]) == len(colocados) == 6
        for (kind, _, _, voice), texto, valor in zip(st["events"], textos, colocados):
            j = valor - base_kind[kind]
            assert texto == f"{kind}{j}"
            assert voice == f"voz:{kind}{j}"
    finally:
        ww.ROOT, ww.speech_files, ww.read, ww.place = raiz, fala, ler, posicionar
        ww.stream_embeddings_shards = emb


def test_diag_usa_o_texto_gravado_e_ignora_os_clipes_do_disco(tmp_path=None):
    # O texto vem gravado no stream: trocar as vozes dos clipes no disco (outro `gen`) não
    # muda a voz gravada nem o texto que disparou.
    base = str(tmp_path) if tmp_path else tempfile.mkdtemp()
    raiz, fala = ww.ROOT, ww.speech_files
    ww.ROOT = base
    ww.speech_files = lambda role, small: ["a.wav", "b.wav", "c.wav"]
    try:
        itens = _cache(base, com_voz=True, com_clipes=True)
        inicio = next(t for k, _, _, t in itens if k == "neg")
        j_neg = next(j for k, _, j, t in itens if k == "neg" and t == inicio)
        texto = f"neg{j_neg}"
        # A voz de cada fala troca no arquivo: nada disso pode chegar ao diag.
        for kind in ("pos", "neg", "sent"):
            fn = os.path.join(base, "work", f"clips_{kind}_val.npz")
            d = dict(np.load(fn))
            d["who"] = np.array([f"outra:v{i}" for i in range(len(d["who"]))])
            np.savez(fn, **d)
        novo = _diag_saida(base, com_voz=True, itens=itens)
        assert "outra:v" not in novo
        assert "kokoro:af_nicole" in novo
        assert f"{texto} 1/1" in novo
    finally:
        ww.ROOT, ww.speech_files = raiz, fala


def test_diag_conta_pela_voz_gravada():
    argv = sys.argv
    sys.argv = ["diag.py", "test"]
    try:
        import diag
    finally:
        sys.argv = argv
    trig = np.array([1.5])
    atuais = [("pos", 1.0, 2.0, "voz_x"), ("pos", 3.0, 4.0, "voz_y"), ("neg", 5.0, 6.0, "voz_x")]
    hit, tot = diag.per_voice_hits(atuais, trig)
    assert tot[("pos", "voz_x")] == 1 and hit[("pos", "voz_x")] == 1
    assert tot[("pos", "voz_y")] == 1 and hit[("pos", "voz_y")] == 0


def test_fa_ci_recusa_exposicao_zero_ou_negativa():
    # Antes: 0 h devolvia infinito (com aviso) e horas negativas, limite negativo.
    for h in (0, 0.0, -1.0):
        try:
            ww.fa_ci(1, h)
        except ValueError:
            continue
        raise AssertionError(f"aceitou exposição {h}")


def test_wilson_sem_amostras_nao_quebra():
    # Antes: ZeroDivisionError. Sem positivos, o intervalo é o mesmo [0, 1] do placar.
    assert ww.wilson(0, 0) == (0.0, 1.0)


def test_score_stream_recusa_exposicao_nao_positiva():
    sc, t = blocos([0, 0, 0])
    try:
        ww.score_stream(sc, t, [("sent", 1.0, 100.0, "voz_a")], 0.0, 0.5)
    except ValueError:
        return
    raise AssertionError("aceitou exposição de escuta zero")


def test_parte_do_gen_sem_cota_nenhuma_e_pulada():
    # 2 falas para 5 vozes: as cotas são [1, 1, 0, 0, 0]. A parte 2/3 não recebe nada e tem
    # que ser pulada, em vez de tentar salvar um npz vazio (np.concatenate de lista vazia).
    assert ww.part_n(2, "test", (2, 3)) == 0
    assert ww.part_n(2, "test", (0, 3)) == 1
    assert ww.part_n(600, "test", (2, 3)) == 120


def _motores_falsos():
    """Módulos falsos de torch, piper e kokoro: síntese de 0,1 s, sem instalar nada."""
    class Voz:
        class config:
            sample_rate = ww.SR

        def synthesize(self, texto, syn_config=None):
            return [types.SimpleNamespace(audio_float_array=np.full(1600, 0.1, np.float32))]

    class Clipe:
        class audio:
            @staticmethod
            def cpu():
                return types.SimpleNamespace(numpy=lambda: np.full(2400, 0.1, np.float32))

    piper = types.ModuleType("piper")
    piper.SynthesisConfig = lambda **kw: kw
    piper.PiperVoice = types.SimpleNamespace(load=lambda fn: Voz())
    kokoro = types.ModuleType("kokoro")
    kokoro.KPipeline = lambda **kw: (lambda texto, voice=None, speed=1.0: [Clipe()])
    torch = types.ModuleType("torch")
    torch.set_num_threads = lambda n: None
    return {"torch": torch, "piper": piper, "kokoro": kokoro}


def test_cmd_gen_pula_a_parte_sem_cota_e_nao_grava_npz(tmp_path=None):
    # Com menos falas que vozes a parte pode não ter cota nenhuma: a antiga condição só olhava
    # se algum falante caía na parte, então synthe_all não devolvia fala e save_clips quebrava
    # em np.concatenate([]). A parte tem que ser pulada e nenhum npz dela pode aparecer.
    base = str(tmp_path) if tmp_path else tempfile.mkdtemp()
    raiz, cnt, parte = ww.ROOT, ww.COUNTS, ww.PART
    frases, dev = ww.sentences, ww.device
    ww.ROOT = base
    ww.COUNTS, ww.PART = {"test": (2, 2, 2)}, (0, 3)
    ww.sentences = lambda split: ["uma frase comum de teste", "outra frase comum aqui"]
    ww.device = lambda: "cpu"
    antes = {k: sys.modules.get(k) for k in ("torch", "piper", "kokoro")}
    sys.modules.update(_motores_falsos())
    try:
        ww.cmd_gen(False)  # a parte 0/3 tem cota: grava 1 fala de cada tipo
        work = os.path.join(base, "work")
        for kind in ("pos", "neg", "sent"):
            d = np.load(os.path.join(work, f"clips_{kind}_test.p0of3.npz"))
            assert len(d["who"]) == 1 and len(d["offs"]) == 2
        ww.PART = (2, 3)  # os falantes desta parte têm cota 0
        assert ww.part_n(2, "test", (2, 3)) == 0
        ww.cmd_gen(False)
        assert not [n for n in os.listdir(work) if ".p2of3." in n]
    finally:
        ww.ROOT, ww.COUNTS, ww.PART = raiz, cnt, parte
        ww.sentences, ww.device = frases, dev
        for k, v in antes.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


if __name__ == "__main__":
    for nome, fn in list(globals().items()):
        if nome.startswith("test_"):
            fn()
            print("ok", nome)
