"""Download dos arquivos de dados: retomada, progresso, tamanho conferido, marcador e LibriSpeech.

Nada de rede: o `urlopen` é um servidor falso, em memória, que respeita `Range`. Os dados são
sintéticos e pequenos.

Roda com `.venv/bin/python -m pytest -q tests/test_download.py`.
"""
import errno
import hashlib
import io
import os
import re
import sys
import tarfile
import urllib.error

import numpy as np
import pytest
import soundfile as sf

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import ww  # noqa: E402

URL_A = "espelho-a://host/musan.tar.gz"
URL_B = "espelho-b://host/musan.tar.gz"


def _tar_gz_bytes(membros):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for nome, texto in membros.items():
            dados = texto.encode("utf-8")
            info = tarfile.TarInfo(nome)
            info.size = len(dados)
            t.addfile(info, io.BytesIO(dados))
    return buf.getvalue()


def _arquivo(n=40):
    """Um .tar.gz cujo conteúdo não comprime (o corte cai dentro de um membro)."""
    rng = np.random.default_rng(7)
    return _tar_gz_bytes({f"musan/noise/n{i}.txt": "".join(f"{rng.random()}\n" for _ in range(300))
                          for i in range(n)})


class _Corpo(io.BytesIO):
    """O corpo de cada resposta: acaba depois de `limite` bytes (EOF mudo) ou levanta `erro`."""

    def __init__(self, dados, limite=None, erro=None):
        corte = dados if limite is None else dados[:limite]
        super().__init__(corte)
        self.erro = erro if limite is not None else None

    def read(self, *a):
        b = super().read(*a)
        if not b and self.erro:
            raise self.erro
        return b


class _Resposta(_Corpo):
    def __init__(self, dados, status, headers, **kw):
        super().__init__(dados, **kw)
        self.status, self.headers = status, headers


class _Servidor:
    """`urlopen` falso. `dados`: url → bytes. `cortes`: url → um corte por conexão (None = inteira).

    `ranges=False` faz o servidor ignorar `Range` e sempre responder 200. Cada pedido fica em
    `pedidos` como `(url, valor do Range)`. A conexão cortada levanta `erro` no fim dos bytes
    (ou acaba muda, quando `erro` é None).
    """

    def __init__(self, dados, cortes=None, ranges=True, erro=ConnectionResetError("cortou")):
        self.dados, self.cortes, self.ranges, self.erro = dados, dict(cortes or {}), ranges, erro
        self.pedidos = []

    def __call__(self, req, timeout=None):
        url = req.full_url
        rng = req.get_header("Range")
        self.pedidos.append((url, rng))
        if url not in self.dados:
            raise urllib.error.URLError("sem rota")
        todo = self.dados[url]
        ini = int(rng.split("=")[1].rstrip("-")) if rng and self.ranges else 0
        corpo = todo[ini:]
        fila = self.cortes.get(url) or []
        limite = fila.pop(0) if fila else None
        h = {"Content-Length": str(len(corpo))}
        if ini:
            h["Content-Range"] = f"bytes {ini}-{len(todo) - 1}/{len(todo)}"
        return _Resposta(corpo, 206 if ini else 200, h, limite=limite, erro=self.erro)


ESPERAS = []  # as pausas entre tentativas, sem dormir de verdade


def _raiz(tmp_path, monkeypatch):
    monkeypatch.setattr(ww, "ROOT", str(tmp_path))
    ESPERAS.clear()
    monkeypatch.setattr(ww.time, "sleep", ESPERAS.append)
    return tmp_path


raiz = pytest.fixture(_raiz)


def _lista(d):
    return sorted(os.path.relpath(os.path.join(b, n), d).replace(os.sep, "/")
                  for b, _, ns in os.walk(d) for n in ns)


# ---------------------------------------------------------------- F-02: download com retomada
def test_corte_unico_retoma_com_o_range_certo(raiz):
    dados = _arquivo()
    srv = _Servidor({URL_A: dados}, cortes={URL_A: [len(dados) // 3]})
    destino = str(raiz / "data" / "musan")
    linha = ww.untar_stream(URL_A, destino, name="musan.tar.gz", urlopen=srv)
    # a segunda conexão pede só o que falta, a partir do byte que o arquivo parcial já tem
    assert srv.pedidos == [(URL_A, None), (URL_A, f"bytes={len(dados) // 3}-")]
    assert len(_lista(destino)) == 40
    assert linha == f"{URL_A} {len(dados)} {hashlib.sha256(dados).hexdigest()}"
    assert not os.listdir(raiz / "data" / "_dl")  # o arquivo baixado foi apagado


def test_parcial_maior_que_o_total_gravado_recomeca_do_zero(raiz):
    # um Range além do fim dá 416 em toda tentativa e em todo espelho: tem que pedir o arquivo inteiro
    dados = _arquivo()
    dl = raiz / "data" / "_dl"
    dl.mkdir(parents=True)
    (dl / "m.tar.gz.part").write_bytes(b"x" * (len(dados) + 10))
    (dl / "m.tar.gz.part.len").write_text(str(len(dados)))
    srv = _Servidor({URL_A: dados})
    linha = ww.untar_stream(URL_A, str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert srv.pedidos == [(URL_A, None)]
    assert linha.endswith(hashlib.sha256(dados).hexdigest())


def test_total_do_content_range_diferente_do_gravado_recomeca_do_zero(raiz):
    # o servidor responde 206 de um arquivo que ficou maior ou menor: não se junta com o parcial
    dados = _arquivo()
    dl = raiz / "data" / "_dl"
    dl.mkdir(parents=True)
    (dl / "m.tar.gz.part").write_bytes(dados[:500])
    (dl / "m.tar.gz.part.len").write_text(str(len(dados) + 1000))
    srv = _Servidor({URL_A: dados})
    linha = ww.untar_stream(URL_A, str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert srv.pedidos == [(URL_A, "bytes=500-"), (URL_A, None)]
    assert linha.endswith(hashlib.sha256(dados).hexdigest())


def test_corte_mudo_do_servidor_tambem_retoma(raiz):
    # o servidor fecha a conexão sem erro: o tamanho final é que acusa o corte
    dados = _arquivo()
    srv = _Servidor({URL_A: dados}, cortes={URL_A: [1000]}, erro=None)
    ww.untar_stream(URL_A, str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert srv.pedidos[1] == (URL_A, "bytes=1000-")
    assert len(_lista(raiz / "data" / "musan")) == 40


def test_servidor_que_ignora_o_range_recomeca_do_zero(raiz):
    dados = _arquivo()
    srv = _Servidor({URL_A: dados}, cortes={URL_A: [2000]}, ranges=False)
    ww.untar_stream(URL_A, str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert [r for _, r in srv.pedidos] == [None, "bytes=2000-"]  # pediu retomar, veio o arquivo inteiro
    assert len(_lista(raiz / "data" / "musan")) == 40  # e o resultado não duplicou nem pulou nada


def test_tamanho_gravado_diferente_recomeca_do_zero(raiz):
    # o parcial foi de um arquivo de outro tamanho: não se junta com bytes de outro arquivo
    dados = _arquivo()
    dl = raiz / "data" / "_dl"
    dl.mkdir(parents=True)
    (dl / "m.tar.gz.part").write_bytes(b"x" * 500)
    (dl / "m.tar.gz.part.len").write_text("999")
    srv = _Servidor({URL_A: dados})
    ww.untar_stream(URL_A, str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert srv.pedidos == [(URL_A, "bytes=500-"), (URL_A, None)]
    assert len(_lista(raiz / "data" / "musan")) == 40


def test_parcial_ja_inteiro_nao_pede_nada_ao_servidor(raiz):
    # a execução parou entre o último byte e a troca de nome: nada a baixar, só conferir
    dados = _arquivo()
    dl = raiz / "data" / "_dl"
    dl.mkdir(parents=True)
    (dl / "m.tar.gz.part").write_bytes(dados)
    (dl / "m.tar.gz.part.len").write_text(str(len(dados)))
    srv = _Servidor({URL_A: dados})
    ww.untar_stream(URL_A, str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert srv.pedidos == []
    assert len(_lista(raiz / "data" / "musan")) == 40


def test_arquivo_curto_nao_e_extraido_e_o_proximo_espelho_e_tentado(raiz, monkeypatch):
    dados = _arquivo()
    srv = _Servidor({URL_A: dados, URL_B: dados}, cortes={URL_A: [3000] * 9}, erro=None)
    extraidos = []
    real = ww._extract
    monkeypatch.setattr(ww, "_extract", lambda arc, dest, keep: (extraidos.append(os.path.getsize(arc)),
                                                                  real(arc, dest, keep))[1])
    linha = ww.untar_stream([URL_A, URL_B], str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert extraidos == [len(dados)]  # só o arquivo inteiro foi aberto, nunca o curto
    assert linha.startswith(URL_B)
    urls = [u for u, _ in srv.pedidos]
    assert urls[0] == URL_A and urls[-1] == URL_B and URL_A in urls[:-1]
    assert len(_lista(raiz / "data" / "musan")) == 40


def test_pausa_entre_as_tentativas_do_mesmo_espelho(raiz):
    # queda curta de DNS não pode gastar as tentativas no mesmo segundo
    srv = _Servidor({})
    with pytest.raises(SystemExit):
        ww.untar_stream([URL_A, URL_B], str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert ESPERAS == [10, 20, 10, 20]  # nada depois da última tentativa de cada espelho


def test_disco_cheio_na_extracao_para_e_guarda_o_arquivo(raiz, monkeypatch):
    dados = _arquivo()
    srv = _Servidor({URL_A: dados, URL_B: dados})

    def cheio(arc, dest, keep):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(ww, "_extract", cheio)
    with pytest.raises(SystemExit) as e:
        ww.untar_stream([URL_A, URL_B], str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert "disco cheio" in str(e.value)
    assert [u for u, _ in srv.pedidos] == [URL_A]  # não baixa de novo do outro espelho
    assert (raiz / "data" / "_dl" / "m.tar.gz").stat().st_size == len(dados)  # e não joga fora as 11 GB


def test_disco_cheio_no_download_para_sem_tentar_de_novo(raiz, monkeypatch):
    chamadas = []

    def cheio(url, dest, urlopen=None):
        chamadas.append(url)
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(ww, "download", cheio)
    with pytest.raises(SystemExit) as e:
        ww.untar_stream([URL_A, URL_B], str(raiz / "data" / "musan"), name="m.tar.gz")
    assert "disco cheio" in str(e.value) and chamadas == [URL_A]


def test_todos_os_espelhos_falhando_termina_com_systemexit(raiz):
    srv = _Servidor({})
    with pytest.raises(SystemExit) as e:
        ww.untar_stream([URL_A, URL_B], str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert URL_A in str(e.value) and URL_B in str(e.value)


def test_fonte_opcional_sem_espelho_devolve_none(raiz):
    # o LibriSpeech tem regra própria (F-T25a): o download não mata a execução
    assert ww.untar_stream([URL_A], str(raiz / "data" / "libri"), name="l.tar.gz",
                           urlopen=_Servidor({}), required=False) is None


def test_arquivo_corrompido_apaga_o_baixado_e_tenta_o_proximo_espelho(raiz):
    bom = _arquivo()
    ruim = b"nao e um gzip" * 100
    srv = _Servidor({URL_A: ruim, URL_B: bom})
    linha = ww.untar_stream([URL_A, URL_B], str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert linha.startswith(URL_B)
    assert [u for u, _ in srv.pedidos] == [URL_A, URL_B]  # o corrompido não é baixado de novo
    assert len(_lista(raiz / "data" / "musan")) == 40


def test_linhas_de_progresso_e_de_sha256(raiz, capsys):
    dados = _arquivo()
    ww.download(URL_A, str(raiz / "x" / "musan.tar.gz"), urlopen=_Servidor({URL_A: dados}), every=0)
    saida = capsys.readouterr().out
    assert f"dl musan.tar.gz {len(dados) / 1e9:.2f}/{len(dados) / 1e9:.2f} GB" in saida
    assert "MB/s" in saida
    assert f"sha256 musan.tar.gz {hashlib.sha256(dados).hexdigest()} {len(dados)}" in saida


def test_arquivo_ja_em_disco_imprime_a_linha_do_sha256(raiz, capsys):
    # a extração morreu e o arquivo ficou inteiro: o data.log do novo run também tem o sha256 dele
    dados = _arquivo()
    dl = raiz / "data" / "_dl"
    dl.mkdir(parents=True)
    (dl / "m.tar.gz").write_bytes(dados)
    srv = _Servidor({URL_A: dados})
    ww.untar_stream(URL_A, str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=srv)
    assert srv.pedidos == []
    assert f"sha256 m.tar.gz {hashlib.sha256(dados).hexdigest()} {len(dados)}" in capsys.readouterr().out


def _relogio(monkeypatch, passo=61.0):
    """Relógio falso: o `time.monotonic` anda `passo` segundos a cada chamada, e toda checagem de tempo passa do limite."""
    t = [0.0]

    def agora():
        t[0] += passo
        return t[0]
    monkeypatch.setattr(ww.time, "monotonic", agora)


def test_extracao_imprime_o_progresso_com_o_relogio_padrao(raiz, monkeypatch, capsys):
    # sem `every`: vale o padrão do `untar_stream`, que é o que o data.log do Colab vê
    _relogio(monkeypatch)
    dados = _arquivo()
    ww.untar_stream(URL_A, str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=_Servidor({URL_A: dados}))
    linhas = capsys.readouterr().out.splitlines()
    assert any(" dl m.tar.gz " in l for l in linhas)
    assert any(" x m.tar.gz start" in l for l in linhas)
    assert any(re.search(r" x m\.tar\.gz \d+ files \d+\.\d\d GB$", l) for l in linhas)


def test_extracao_imprime_mesmo_quando_o_filtro_pula_tudo(raiz, monkeypatch, capsys):
    # o MUSAN passa horas lendo a fala sem extrair nada: a linha tem que sair por membro lido, não por membro guardado
    _relogio(monkeypatch)
    dados = _tar_gz_bytes({f"musan/speech/s{i}.wav": "x" for i in range(5)})
    ww.untar_stream(URL_A, str(raiz / "data" / "musan"), lambda n: False, name="m.tar.gz",
                    urlopen=_Servidor({URL_A: dados}))
    assert len(re.findall(r" x m\.tar\.gz 0 files ", capsys.readouterr().out)) >= 5


def test_linhas_de_progresso_saem_com_flush(raiz, monkeypatch):
    # sob `nohup ... > data.log` linha sem flush fica horas no buffer e aciona a regra de travado
    _relogio(monkeypatch)
    chamadas = []
    monkeypatch.setattr(ww, "print", lambda *a, **k: chamadas.append((a, k)), raising=False)
    ww.untar_stream(URL_A, str(raiz / "data" / "musan"), name="m.tar.gz", urlopen=_Servidor({URL_A: _arquivo()}))
    linhas = [(" ".join(map(str, a)), k) for a, k in chamadas]
    progresso = [(l, k) for l, k in linhas if re.search(r"(^|\s)(dl|x) m\.tar\.gz ", l)]
    assert any(re.search(r"(^|\s)dl ", l) for l, _ in progresso) and any(re.search(r"(^|\s)x ", l) for l, _ in progresso)
    assert all(k.get("flush") is True for _, k in progresso)


def test_filtro_do_musan_vale_na_extracao_do_arquivo_em_disco(raiz):
    membros = {"musan/music/fma/music-0001.wav": "x", "musan/noise/n-0001.wav": "x",
               "musan/speech/s-0001.wav": "x"}
    dados = _tar_gz_bytes(membros)
    ww.untar_stream(URL_A, str(raiz / "data" / "musan"), ww.musan_member, name="m.tar.gz",
                    urlopen=_Servidor({URL_A: dados}))
    assert _lista(raiz / "data" / "musan") == ["musan/music/fma/music-0001.wav", "musan/noise/n-0001.wav"]


# ---------------------------------------------------------------- F-03: marcador por fonte
def _cobaia(monkeypatch, chamadas, falha_em=None):
    """Troca o download real: cada chamada cria um arquivo e devolve a linha do marcador."""
    def falso(urls, dest, keep=None, name=None, urlopen=None, required=True):
        chamadas.append(name)
        if name == falha_em:
            raise SystemExit("falhou")
        os.makedirs(dest, exist_ok=True)
        open(os.path.join(dest, name + ".dado"), "w").close()
        return f"u/{name} 10 {'0' * 64}"
    monkeypatch.setattr(ww, "untar_stream", falso)
    monkeypatch.setattr(ww, "fetch", lambda url, dest: None)
    monkeypatch.setattr(ww, "ensure_mls_transcripts", lambda urlopen=None: [])


def test_marcador_so_depois_de_toda_a_extracao_do_fleurs(raiz, monkeypatch):
    chamadas = []
    _cobaia(monkeypatch, chamadas, falha_em="fleurs-train.tar.gz")
    with pytest.raises(SystemExit):
        ww.download_sources(True)
    assert chamadas == ["fleurs-dev.tar.gz", "fleurs-test.tar.gz", "fleurs-train.tar.gz"]
    assert not os.path.exists(raiz / "data" / "fleurs" / ".complete")  # dois de três não contam


def test_marcador_do_fleurs_tem_a_linha_de_cada_arquivo_e_vai_pro_log(raiz, monkeypatch, capsys):
    _cobaia(monkeypatch, [])
    ww.download_sources(True)
    linhas = (raiz / "data" / "fleurs" / ".complete").read_text().splitlines()
    assert len(linhas) == 3
    assert [l.split()[0] for l in linhas] == [f"u/fleurs-{s}.tar.gz" for s in ("dev", "test", "train")]
    saida = capsys.readouterr().out
    assert all(f"complete fleurs {l}" in saida for l in linhas)


def test_arvore_do_musan_com_noise_e_sem_marcador_baixa_de_novo(raiz, monkeypatch):
    (raiz / "data" / "musan" / "musan" / "noise").mkdir(parents=True)  # a árvore parcial de um run morto
    chamadas = []
    _cobaia(monkeypatch, chamadas)
    ww.download_sources(True)
    assert "musan.tar.gz" in chamadas
    assert (raiz / "data" / "musan" / ".complete").exists()


def test_marcador_do_musan_so_depois_da_extracao_e_do_libri_idem(raiz, monkeypatch):
    for falha, fonte in (("musan.tar.gz", "musan"), ("libri.tar.gz", "libri")):
        _cobaia(monkeypatch, [], falha_em=falha)
        with pytest.raises(SystemExit):
            ww.download_sources(False)
        assert not os.path.exists(raiz / "data" / fonte / ".complete")


def test_fonte_com_marcador_nao_e_baixada(raiz, monkeypatch):
    for s in ("fleurs", "mls", "musan", "libri"):
        (raiz / "data" / s).mkdir(parents=True)
        (raiz / "data" / s / ".complete").write_text("u 1 " + "0" * 64 + "\n")
    chamadas = []
    _cobaia(monkeypatch, chamadas)
    ww.download_sources(False)
    assert chamadas == []


def test_dados_restaurados_imprimem_os_quatro_marcadores(raiz, monkeypatch, capsys):
    # o S2 restaura os tars com os marcadores e não baixa nada: o data.log tem que mostrá-los mesmo assim
    for s in ("fleurs", "mls", "musan", "libri"):
        (raiz / "data" / s).mkdir(parents=True)
        (raiz / "data" / s / ".complete").write_text(f"u/{s} 1 " + "0" * 64 + "\n")
    chamadas = []
    _cobaia(monkeypatch, chamadas)
    ww.download_sources(True)  # small sobre o data/ completo: o libri restaurado também aparece
    out = capsys.readouterr().out
    assert chamadas == [] and all(f"complete {s} u/{s}" in out for s in ("fleurs", "mls", "musan", "libri"))


def test_libri_fica_fora_do_small_e_a_falha_dele_nao_mata_o_download(raiz, monkeypatch):
    chamadas = []
    _cobaia(monkeypatch, chamadas)
    ww.download_sources(True)
    assert "libri.tar.gz" not in chamadas
    chamadas.clear()
    antigo = ww.untar_stream
    monkeypatch.setattr(ww, "untar_stream",
                        lambda urls, dest, keep=None, name=None, urlopen=None, required=True:
                        None if name == "libri.tar.gz" else antigo(urls, dest, keep, name, urlopen, required))
    ww.download_sources(False)  # sem marcador do libri e sem espelho: segue, sem marcador
    assert not os.path.exists(raiz / "data" / "libri" / ".complete")


def test_espelhos_do_musan_e_do_libri_sao_os_que_responderam():
    # o `us.openslr.org` não respondeu ao HEAD e saiu das duas listas
    for fonte in ("musan", "libri"):
        assert len(ww.URLS[fonte]) == 3
        assert not any("us.openslr.org" in u for u in ww.URLS[fonte])


# ---------------------------------------------------------------- F-T25a: LibriSpeech no modo completo
def _marca_libri(base):
    os.makedirs(os.path.join(base, "data", "libri"), exist_ok=True)
    with open(os.path.join(base, "data", "libri", ".complete"), "w") as f:
        f.write("u/libri 1 " + "0" * 64 + "\n")


def _flac(base, n):
    for i in range(n):
        fn = os.path.join(base, "data", "libri", "LibriSpeech", "dev-clean", "84", "1", f"84-1-{i:04d}.flac")
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        sf.write(fn, np.zeros(160, np.int16), ww.SR, subtype="PCM_16", format="FLAC")


def test_modo_completo_sem_libri_para_antes_do_split(raiz, monkeypatch):
    chamadas = []
    monkeypatch.setattr(ww, "download_data", lambda small: None)
    monkeypatch.setattr(ww, "build_split", lambda small: chamadas.append(small))
    with pytest.raises(SystemExit) as e:
        ww.cmd_data(False)
    assert "BLOQUEIO" in str(e.value) and "LibriSpeech" in str(e.value)
    assert chamadas == []


def test_modo_small_passa_sem_libri(raiz, monkeypatch, capsys):
    chamadas = []
    monkeypatch.setattr(ww, "download_data", lambda small: None)
    monkeypatch.setattr(ww, "build_split", lambda small: chamadas.append(small))
    ww.cmd_data(True)
    assert chamadas == [True]
    assert "libri_files: 0" in capsys.readouterr().out


def test_modo_completo_com_arvore_parcial_do_libri_sem_marcador_para_antes_do_split(raiz, monkeypatch, capsys):
    # a extração morreu e os espelhos ficaram fora do ar: os .flac que ficaram não são a fonte inteira
    _flac(str(raiz), 3)
    chamadas = []
    monkeypatch.setattr(ww, "download_data", lambda small: None)
    monkeypatch.setattr(ww, "build_split", lambda small: chamadas.append(small))
    with pytest.raises(SystemExit) as e:
        ww.cmd_data(False)
    assert "BLOQUEIO" in str(e.value) and "LibriSpeech" in str(e.value)
    assert chamadas == []
    assert "libri_files: 3" in capsys.readouterr().out  # a contagem continua no log


def test_modo_completo_com_libri_loga_a_contagem_e_segue(raiz, monkeypatch, capsys):
    _flac(str(raiz), 3)
    _marca_libri(str(raiz))
    chamadas = []
    monkeypatch.setattr(ww, "download_data", lambda small: None)
    monkeypatch.setattr(ww, "build_split", lambda small: chamadas.append(small))
    ww.cmd_data(False)
    assert chamadas == [False]
    assert "libri_files: 3" in capsys.readouterr().out


def test_contagem_do_libri_vai_para_o_split_json(raiz, monkeypatch):
    sys.path.insert(0, os.path.join(RAIZ, "tests"))
    import test_negatives as tn
    tn._tree(str(raiz))
    _flac(str(raiz), 3)
    monkeypatch.setattr(ww, "file_seconds", tn._fake_seconds)
    ww.build_split(False)
    assert tn._split(str(raiz))["libri_files"] == 3
