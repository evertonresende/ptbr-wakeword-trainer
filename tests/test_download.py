"""Download dos arquivos de dados: retomada, progresso, tamanho conferido, marcador e LibriSpeech.

Nada de rede: o `urlopen` é um servidor falso, em memória, que respeita `Range`. Os dados são
sintéticos e pequenos.

Roda com `.venv/bin/python -m pytest -q tests/test_download.py`.
"""
import hashlib
import io
import os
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


def _raiz(tmp_path, monkeypatch):
    monkeypatch.setattr(ww, "ROOT", str(tmp_path))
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


def test_filtro_do_musan_vale_na_extracao_do_arquivo_em_disco(raiz):
    membros = {"musan/music/fma/music-0001.wav": "x", "musan/noise/n-0001.wav": "x",
               "musan/speech/s-0001.wav": "x"}
    dados = _tar_gz_bytes(membros)
    ww.untar_stream(URL_A, str(raiz / "data" / "musan"), ww.musan_member, name="m.tar.gz",
                    urlopen=_Servidor({URL_A: dados}))
    assert _lista(raiz / "data" / "musan") == ["musan/music/fma/music-0001.wav", "musan/noise/n-0001.wav"]
