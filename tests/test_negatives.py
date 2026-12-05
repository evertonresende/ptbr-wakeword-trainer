"""Os negativos de dev e test da v2: split, pisos, filtro da palavra, shards e placar por fonte.

Tudo aqui é sintético e pequeno: nenhum download, nenhum MLS, MUSAN ou FLEURS de verdade.
As durações que os pisos usam são falsas (`ww.file_seconds` é trocado), então a árvore de
arquivos pode ser minúscula. Os streams usados nos testes de shard têm o áudio sintético
necessário (mais de 1.800 s onde o teste de igualdade pede).

Roda com `.venv/bin/python -m pytest -q tests/test_negatives.py`; os testes pedem as fixtures
do pytest (`tmp_path`, `monkeypatch`).
"""
import builtins
import errno
import io
import json
import os
import shutil
import sys
import tarfile
import unicodedata

import numpy as np
import pytest
import soundfile as sf

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import export_tflite as ex  # noqa: E402
import ww  # noqa: E402


# ---------------------------------------------------------------- árvore sintética
def _wav(fn, n=160):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    sf.write(fn, np.zeros(n, np.int16), ww.SR, subtype="PCM_16")


def _tsv(fn, rows):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn, "w", encoding="utf-8") as f:
        for r in rows:
            f.write("\t".join(r) + "\n")


def _tar_gz(members):
    """Um .tar.gz em memória, com um membro de texto por caminho (o MLS, sem áudio)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, text in members.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


def _tree(base, readers=30, files_per_reader=5, dev_files=2, test_files=2,
          musan_noise=30, music_license=True, word_in=(), mls_transcripts=True):
    """Uma árvore com FLEURS, MLS, MUSAN e notas de licença; os áudios são minúsculos.

    `word_in` é um conjunto de nomes de arquivo (sem extensão) cujo transcrito leva a palavra.
    `mls_transcripts=False` deixa o áudio do MLS no disco sem nenhum `transcripts.txt`, que é
    como o layout extraído pela v1 ficou (ela guardava só os `.opus`).
    As durações de verdade são falsas nos testes que chamam `build_split`; aqui só importa o
    desenho dos caminhos e dos transcritos.
    """
    word = ww.SPOKEN

    # FLEURS: train/dev/test com transcritos no tsv.
    for sub, n in (("train", 2), ("dev", 2), ("test", 2)):
        rows, names = [], []
        for i in range(n):
            stem = f"{sub}_{i}"
            _wav(os.path.join(base, "data", "fleurs", sub, stem + ".wav"))
            text = (word + " na frase") if stem in word_in else f"frase comum {stem}"
            rows.append((str(i), stem + ".wav", text))
            names.append(stem)
        _tsv(os.path.join(base, "data", "fleurs", f"{sub}.tsv"), rows)

    # MLS: train com vários leitores, dev/test com dois cada.
    mls = os.path.join(base, "data", "mls", "mls")
    for sub, n_files in (("dev", dev_files), ("test", test_files)):
        rows = []
        for i in range(n_files):
            stem = f"{sub}_{i}"
            fn = os.path.join(mls, sub, "audio", "900", "livro", stem + ".wav")
            _wav(fn)
            text = (word + " no livro") if stem in word_in else f"texto {stem}"
            rows.append((stem, text))
        os.makedirs(os.path.join(mls, sub), exist_ok=True)
        if mls_transcripts:
            with open(os.path.join(mls, sub, "transcripts.txt"), "w", encoding="utf-8") as f:
                for r in rows:
                    f.write("\t".join(r) + "\n")
    for r in range(1, readers + 1):
        for i in range(files_per_reader):
            stem = f"r{r}_f{i}"
            fn = os.path.join(mls, "train", "audio", str(r), "livro", stem + ".wav")
            _wav(fn)
    train_rows = [(f"r{r}_f{i}", f"texto r{r} f{i}") for r in range(1, readers + 1)
                  for i in range(files_per_reader)]
    for stem in word_in:
        for j, (s, _) in enumerate(train_rows):
            if s == stem:
                train_rows[j] = (s, word + " no texto")
    os.makedirs(os.path.join(mls, "train"), exist_ok=True)
    if mls_transcripts:
        with open(os.path.join(mls, "train", "transcripts.txt"), "w", encoding="utf-8") as f:
            for r in train_rows:
                f.write("\t".join(r) + "\n")

    # MUSAN: ruído e música; a licença de cada música vem de uma nota do arquivo.
    musan = os.path.join(base, "data", "musan", "musan")
    for i in range(musan_noise):
        _wav(os.path.join(musan, "noise", f"n{i}.wav"))
    notes = []
    if music_license:
        for i in range(4):
            rel = f"music/m{i}.wav"
            _wav(os.path.join(musan, rel))
            notes.append(f"{rel}\tCC BY 4.0")
    else:
        for i in range(4):
            _wav(os.path.join(musan, "music", f"m{i}.wav"))
    with open(os.path.join(musan, "LICENSE.txt"), "w", encoding="utf-8") as f:
        f.write("MUSAN licence notes\n")
        for line in notes:
            f.write(line + "\n")


def _fake_seconds(fn):
    """Durações falsas: 1 h por arquivo de leitor, 0,5 h no resto, 1/6 h no MUSAN."""
    fn = os.path.normpath(fn).replace("\\", "/")
    if "/train/audio/" in fn:
        return 3600.0
    if "/dev/audio/" in fn or "/test/audio/" in fn:
        return 1800.0
    if "/fleurs/" in fn:
        return 1800.0
    if "/musan/" in fn:
        return 600.0
    return 60.0


class _Root:
    """Troca `ww.ROOT` (e as durações) com um `MonkeyPatch` e desfaz tudo ao fim."""

    def __init__(self, base, seconds=None):
        self.base, self.seconds = base, seconds

    def __enter__(self):
        self.mp = pytest.MonkeyPatch()
        self.mp.setattr(ww, "ROOT", self.base)
        if self.seconds is not None:
            self.mp.setattr(ww, "file_seconds", self.seconds)
        return self

    def __exit__(self, *a):
        self.mp.undo()


def _split(base):
    with open(os.path.join(base, "work", "split.json"), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- split e pisos
def _musan_tree(base, licencas, ruido=4, musica=4, subpastas_extra=()):
    """Uma árvore do MUSAN só com o que a licença e o seletor usam.

    `licencas` é {nome do arquivo: texto da licença}; nome fora do dicionário fica sem nota.
    `subpastas_extra` cria áudio em pastas que a extração não deve trazer (ex.: `speech`).
    """
    musan = os.path.join(base, "data", "musan", "musan")
    for i in range(ruido):
        _wav(os.path.join(musan, "noise", f"n{i}.wav"))
    for i in range(musica):
        _wav(os.path.join(musan, "music", f"m{i}.wav"))
    for nome in subpastas_extra:
        for i in range(2):
            _wav(os.path.join(musan, nome, f"{nome}{i}.wav"))
    with open(os.path.join(musan, "LICENSE.txt"), "w", encoding="utf-8") as f:
        f.write("MUSAN licence notes\n")
        for nome, lic in licencas.items():
            f.write(f"{nome}\t{lic}\n")
    return musan


def _licenca(texto):
    return ww._musan_license_ok(texto)


def test_licenca_cc_by_nc_e_rejeitada_em_qualquer_forma():
    # `CC BY NC` com espaço passava antes: a busca só conhecia o hífen.
    for ruim in ("CC BY-NC 4.0", "CC BY NC 4.0", "cc-by-nc", "CC-BY-NC-SA", "Creative Commons BY NC",
                 "CC BY-NC-ND", "cc  by  nc", "Creative Commons NonCommercial", "non-commercial",
                 "CC BY ND 3.0"):
        assert not _licenca(ruim), ruim
    for bom in ("CC BY 4.0", "cc by 4.0", "CC-BY 3.0", "CC BY-SA 4.0", "CC0 1.0", "cc-0",
                "Public Domain", "public   domain", "CC-BY-SA"):
        assert _licenca(bom), bom
    assert not _licenca("") and not _licenca("todas as licenças")  # sem licença legível


def test_licenca_proibida_sai_sozinha_e_nao_derruba_as_permitidas(tmp_path):
    # Licença legível e proibida (NC) exclui só aquela faixa: as permitidas ficam, e o ruído
    # não depende de licença. Antes, uma NC derrubava a música inteira.
    base = str(tmp_path)
    _musan_tree(base, {"music/m0.wav": "CC BY 4.0", "music/m1.wav": "CC BY-NC 4.0",
                       "music/m2.wav": "CC BY 4.0", "music/m3.wav": "CC BY-SA 4.0"})
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    assert kept is True and len(music) == 3
    assert not [f for f in music if os.path.basename(f) == "m1.wav"]
    assert len(noise) == 4


def test_licenca_proibida_por_nd_tambem_sai_sozinha(tmp_path):
    base = str(tmp_path)
    _musan_tree(base, {"music/m0.wav": "CC BY 4.0", "music/m1.wav": "CC BY-ND 4.0",
                       "music/m2.wav": "CC BY 4.0", "music/m3.wav": "CC BY 4.0"})
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    assert kept is True and len(music) == 3
    assert not [f for f in music if os.path.basename(f) == "m1.wav"]


def test_musica_sem_licenca_legivel_derruba_a_musica_toda(tmp_path):
    # Uma faixa sem nota legível não pode ser classificada: a música inteira cai.
    base = str(tmp_path)
    _musan_tree(base, {"music/m0.wav": "CC BY 4.0", "music/m1.wav": "CC BY 4.0",
                       "music/m2.wav": "CC BY 4.0"})  # m3 sem nota
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    assert music == [] and kept is False and len(noise) == 4


def test_todas_as_licencas_permitidas_mantem_a_musica(tmp_path):
    base = str(tmp_path)
    _musan_tree(base, {"music/m0.wav": "CC BY 4.0", "music/m1.wav": "cc by-sa 4.0",
                       "music/m2.wav": "CC0 1.0", "music/m3.wav": "Public Domain"})
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    assert kept is True and len(music) == 4 and len(noise) == 4


def test_extracao_do_musan_nao_traz_a_pasta_speech():
    # O filtro do `untar_stream` é o da extração: só música, ruído e as notas de licença.
    keep = ww.musan_member
    for bom in ("musan/music/m0001.wav", "musan/noise/n0001.wav", "musan/LICENSE.txt",
                "musan/music/ANNOTATIONS.txt"):
        assert keep(bom), bom
    for ruim in ("musan/speech/speech-librivox/x.wav", "musan/speech/x.flac",
                 "musan/music/cover.jpg", "musan/music/a.mp4", "musan/noise/a.opus.bak"):
        assert not keep(ruim), ruim


def test_licenca_ilegivel_mas_presente_derruba_a_musica_toda(tmp_path):
    # Um identificador que não é uma licença conhecida não é uma licença verificável: a faixa
    # não pode ser classificada, e a música inteira cai (só NC e ND, legíveis, tiram uma faixa).
    base = str(tmp_path)
    _musan_tree(base, {"music/m0.wav": "CC BY 4.0", "music/m1.wav": "licença especial da casa",
                       "music/m2.wav": "CC BY 4.0", "music/m3.wav": "CC BY-SA 4.0"})
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    assert music == [] and kept is False and len(noise) == 4


def _musica_com_notas(tmp_path, nome, notas):
    """As quatro faixas de música de `_musan_tree`, cada uma com a linha de nota dada (`notas[i]`)."""
    base = str(tmp_path / nome)
    _musan_tree(base, {f"music/m{i}.wav": nota for i, nota in enumerate(notas)})
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    return sorted(os.path.basename(f) for f in music), kept


def test_licenca_do_registro_so_vale_no_campo_inequivoco(tmp_path):
    # O registro traz título, autor e outros campos. A licença não é "o primeiro campo que parece
    # uma": um título `CC BY` com a licença `CC BY-NC` mantinha a faixa NC. Vale o campo rotulado
    # (`license: …` ou `license=…`) ou o único campo depois do nome.
    musicas, kept = _musica_com_notas(tmp_path, "rotulado", [
        "CC BY\tlicense: CC BY-NC 4.0",  # o título parece licença; a licença é NC: só esta faixa sai
        "Autora Qualquer\tlicense: CC0 1.0\tFaixa 1",
        "license=CC BY 4.0\tTítulo CC BY-NC",
        "Título\tLicence: Public Domain"])
    assert kept is True and musicas == ["m1.wav", "m2.wav", "m3.wav"]


def test_titulo_que_parece_licenca_com_licenca_desconhecida_derruba_a_musica(tmp_path):
    # Título `CC BY` e licença própria desconhecida: a faixa não é classificável, e a música cai.
    musicas, kept = _musica_com_notas(tmp_path, "desconhecida", [
        "CC BY\tlicense: licença da casa", "CC BY 4.0", "CC BY 4.0", "CC0"])
    assert musicas == [] and kept is False


def test_registro_com_campos_a_mais_sem_rotulo_nao_e_verificavel(tmp_path):
    # Três campos ou mais, sem rótulo: nenhuma coluna é conhecida como a da licença. Ler a
    # primeira, a última ou a que parece licença seria chute; a música inteira cai (protocolo).
    ok = ["CC BY 4.0"] * 3
    for i, ruim in enumerate(("CC BY 4.0\tTítulo\tAutora", "Título\tCC BY 4.0\tAutora",
                              "Título\tAutora\tCC BY 4.0", "license: CC BY 4.0\tlicense: CC BY 4.0",
                              "Título  CC BY 4.0  Autora")):
        musicas, kept = _musica_com_notas(tmp_path, f"campos{i}", ok + [ruim])
        assert musicas == [] and kept is False, ruim


def test_registro_de_dois_campos_vale_com_tab_ou_espacos(tmp_path):
    # O formato simples, nome e licença: separados por tab, por dois espaços ou por um espaço (o
    # resto da linha é a licença). Uma NC nesse formato tira só a faixa dela.
    base = str(tmp_path / "formas")
    musan = _musan_tree(base, {})
    with open(os.path.join(musan, "LICENSE.txt"), "w", encoding="utf-8") as f:
        f.write("music/m0.wav CC BY 4.0\nmusic/m1.wav  CC BY-SA 4.0\nmusic/m2.wav\tCC0 1.0\n"
                "music/m3.wav CC BY-NC 4.0\n")
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    assert kept is True and sorted(os.path.basename(f) for f in music) == ["m0.wav", "m1.wav", "m2.wav"]


def test_coluna_vazia_conta_na_forma_do_registro(tmp_path):
    # Rodada 3: o leitor tirava as colunas vazias antes de contar, e `nome<TAB>CC BY 4.0<TAB>`
    # (três colunas, a última vazia) virava nome e licença: um título valia como licença. A
    # coluna vazia conta no fim, no meio ou só com espaços, com tab ou com dois espaços; nenhuma
    # dessas linhas tem licença verificável, e a música inteira cai, com os ruídos mantidos.
    ruins = ["music/m3.wav\tCC BY 4.0\t", "music/m3.wav\t\tCC BY 4.0", "music/m3.wav\tCC BY 4.0\t \t",
             "music/m3.wav\t \tCC BY 4.0", "music/m3.wav  CC BY 4.0  "]
    for i, ruim in enumerate(ruins):
        base = str(tmp_path / f"vazia{i}")
        musan = _musan_tree(base, {})
        with open(os.path.join(musan, "LICENSE.txt"), "w", encoding="utf-8") as f:
            f.write("".join(f"music/m{j}.wav\tCC BY 4.0\n" for j in range(3)) + ruim + "\n")
        with _Root(base, _fake_seconds):
            music, noise, kept = ww._musan_files()
        assert music == [] and kept is False and len(noise) == 4, repr(ruim)
    # O contraponto: nome e licença, separados por um espaço, por dois ou por um tab, valem.
    base = str(tmp_path / "valida")
    musan = _musan_tree(base, {})
    with open(os.path.join(musan, "LICENSE.txt"), "w", encoding="utf-8") as f:
        f.write("music/m0.wav CC BY 4.0\nmusic/m1.wav  CC BY 4.0\nmusic/m2.wav\tCC BY 4.0\n"
                "music/m3.wav CC BY 4.0 \n")
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    assert kept is True and len(music) == 4 and len(noise) == 4


def test_registros_da_mesma_faixa_com_licencas_diferentes_nao_sao_verificaveis(tmp_path):
    # Duas notas podem ter registro da mesma faixa. Com licenças diferentes, nenhuma vale mais que
    # a outra (antes valia a primeira lida, pela ordem dos nomes das notas): a faixa fica sem
    # licença verificável e a música inteira cai. A mesma licença escrita de outro jeito não é
    # conflito, e o nome com pasta, sem pasta ou sem extensão é a mesma faixa.
    casos = {"diferentes": ("m1.wav\tCC BY-NC 4.0\n", False), "iguais": ("m1\tcc-by 4.0\n", True)}
    for nome, (linha, fica) in casos.items():
        base = str(tmp_path / nome)
        musan = _musan_tree(base, {f"music/m{i}.wav": "CC BY 4.0" for i in range(4)})
        with open(os.path.join(musan, "music", "LICENSE"), "w", encoding="utf-8") as f:
            f.write(linha)
        with _Root(base, _fake_seconds):
            music, noise, kept = ww._musan_files()
        assert kept is fica and len(music) == (4 if fica else 0) and len(noise) == 4, nome


def test_registro_pela_chave_sem_extensao(tmp_path):
    # A chave do registro pode ser o nome sem extensão.
    base = str(tmp_path)
    _musan_tree(base, {f"m{i}": "CC BY 4.0" for i in range(4)})
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    assert kept is True and len(music) == 4


def _musica_com_faixas(tmp_path, nome, faixas, linhas):
    """Música com `m0.wav`–`m2.wav` (CC BY 4.0 cada) e mais `faixas`, e as `linhas` de nota a mais.

    Devolve (nomes das músicas mantidas, música mantida?, quantos ruídos).
    """
    base = str(tmp_path / nome)
    musan = _musan_tree(base, {}, musica=3)
    for faixa in faixas:
        if faixa.startswith("."):
            # O `soundfile` não acha o formato de `....wav` nem de `.wav` pelo nome: uma cópia de
            # `m0.wav`, porque só o nome conta.
            shutil.copy(os.path.join(musan, "music", "m0.wav"), os.path.join(musan, "music", faixa))
            continue
        _wav(os.path.join(musan, "music", faixa))
    with open(os.path.join(musan, "LICENSE.txt"), "w", encoding="utf-8") as f:
        f.write("".join(f"m{i}.wav\tCC BY 4.0\n" for i in range(3)) + "".join(f"{x}\n" for x in linhas))
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    return sorted(os.path.basename(f) for f in music), kept, len(noise)


def test_ponto_de_dentro_do_nome_e_parte_do_nome_da_faixa(tmp_path):
    # Rodada 4: a chave do registro perdia a "extensão" com `splitext`, e `m3.alt` virava `m3`.
    # A nota válida `m3.alt` deixava `m3.alt.wav` sem registro (a música toda caía), o conflito
    # entre `m3.alt.wav` e `m3.alt` não era visto, e `m3.alt` ou `m3.mp3` licenciavam `m3.wav`.
    # O registro nomeia a faixa pelo nome dela, com ou sem a extensão de áudio, e só assim.
    # Rodada 5: o nome sem extensão vinha de `splitext`, que não vê extensão depois de pontos do
    # começo (`....wav` ficava inteiro). A nota `...` não nomeava `....wav`: a válida deixava a
    # faixa sem registro, e a de licença diferente não era vista.
    casos = {
        "valida": (["m3.alt.wav"], ["m3.alt\tCC BY 4.0"], True),
        "conflito": (["m3.alt.wav"], ["m3.alt.wav\tCC BY 4.0", "m3.alt\tCC BY-NC 4.0"], False),
        "outra_faixa": (["m3.wav"], ["m3.alt\tCC BY 4.0"], False),
        "outra_faixa_existe": (["m3.wav", "m3.alt.wav"],
                               ["m3.alt.wav\tCC BY 4.0", "m3.alt\tCC BY 4.0"], False),
        "outra_extensao": (["m3.wav"], ["m3.mp3\tCC BY 4.0"], False),
        "so_pontos_valida": (["....wav"], ["...\tCC BY 4.0"], True),
        "so_pontos_conflito": (["....wav"], ["....wav\tCC BY 4.0", "...\tCC BY-NC 4.0"], False),
    }
    for nome, (faixas, linhas, fica) in casos.items():
        musicas, kept, ruidos = _musica_com_faixas(tmp_path, nome, faixas, linhas)
        esperado = sorted(["m0.wav", "m1.wav", "m2.wav"] + faixas) if fica else []
        assert kept is fica and musicas == esperado and ruidos == 4, nome


def test_nome_sem_extensao_tira_a_extensao_que_a_descoberta_reconhece(tmp_path):
    # O nome sem extensão tira a extensão de áudio que a descoberta reconhece (sem caixa) e guarda
    # a caixa do nome: `M3.WAV` vira `M3`. `.wav` fica sem nome sem extensão e só é nomeado pelo
    # nome inteiro; um registro de nome vazio (`music/`) não nomeia faixa. As quatro ficam.
    casos = {
        "extensao_em_maiusculas": (["M3.WAV"], ["M3\tCC BY 4.0"]),
        "so_extensao": ([".wav"], [".wav\tCC BY 4.0"]),
        "so_extensao_e_nome_vazio": ([".wav"], [".wav\tCC BY 4.0", "music/\tCC BY-NC 4.0"]),
    }
    for nome, (faixas, linhas) in casos.items():
        musicas, kept, ruidos = _musica_com_faixas(tmp_path, nome, faixas, linhas)
        esperado = sorted(["m0.wav", "m1.wav", "m2.wav"] + faixas)
        assert kept is True and musicas == esperado and ruidos == 4, nome


def test_registro_que_nomeia_mais_de_uma_faixa_nao_licencia_nenhuma(tmp_path):
    # `m3` nomeia `m3.wav` e `m3.flac`; `m3.wav` nomeia `m3.wav` e, sem extensão, `m3.wav.flac`.
    # Um registro assim não diz de que faixa é: as faixas que ele nomeia ficam sem licença
    # verificável, mesmo com outro registro de cada uma, e a música toda cai. Os ruídos ficam.
    casos = {
        "mesmo_nome_sem_extensao": (["m3.wav", "m3.flac"], ["m3\tCC BY 4.0"], False),
        "ambiguo_e_diferente": (["m3.wav", "m3.flac"],
                                ["m3.wav\tCC BY 4.0", "m3.flac\tCC BY 4.0", "m3\tCC BY-NC 4.0"], False),
        # O registro ambíguo lido antes dos outros: a ordem das notas não decide.
        "ambiguo_antes": (["m3.wav", "m3.flac"],
                          ["m3\tCC BY 4.0", "m3.wav\tCC BY 4.0", "m3.flac\tCC BY 4.0"], False),
        "nome_inteiro_e_sem_extensao": (["m3.wav", "m3.wav.flac"],
                                        ["m3.wav\tCC BY 4.0", "m3.wav.flac\tCC BY 4.0"], False),
        # `...` nomeia `....wav` e `....flac`: os pontos do começo são do nome.
        "so_pontos": (["....wav", "....flac"],
                      ["...\tCC BY 4.0", "....wav\tCC BY 4.0", "....flac\tCC BY 4.0"], False),
        # O contraponto: cada registro nomeia uma faixa só, e as cinco ficam.
        "um_por_faixa": (["m3.wav", "m3.flac"], ["m3.wav\tCC BY 4.0", "m3.flac\tCC BY 4.0"], True),
        "um_por_faixa_sem_extensao": (["m3.wav", "m3.wav.flac"],
                                      ["m3\tCC BY 4.0", "m3.wav.flac\tCC BY 4.0"], True),
    }
    for nome, (faixas, linhas, fica) in casos.items():
        musicas, kept, ruidos = _musica_com_faixas(tmp_path, nome, faixas, linhas)
        esperado = sorted(["m0.wav", "m1.wav", "m2.wav"] + faixas) if fica else []
        assert kept is fica and musicas == esperado and ruidos == 4, nome


def test_extracao_do_musan_guarda_o_license_sem_extensao_da_musica(monkeypatch, tmp_path):
    # O corpus tem um arquivo `LICENSE` (sem extensão) por subdiretório de música e ruído. A
    # extração descartava esses e aceitava um `speech/.../LICENSE.txt`, que não é da música.
    membros = {
        "musan/LICENSE": "raiz", "musan/README": "leia-me",
        "musan/music/fma/LICENSE": "a", "musan/music/fma/ANNOTATIONS": "b",
        "musan/music/fma/music-fma-0001.wav": "x", "musan/noise/free-sound/LICENSE": "c",
        "musan/noise/free-sound/noise-0001.wav": "x",
        "musan/speech/librivox/LICENSE": "d", "musan/speech/librivox/LICENSE.txt": "e",
        "musan/speech/librivox/speech-0001.wav": "x", "musan/speech/LICENSE.txt": "f",
    }

    def servidor(req, timeout=None):
        corpo = _tar_gz(membros)
        corpo.status, corpo.headers = 200, {"Content-Length": str(len(corpo.getvalue()))}
        return corpo
    destino = str(tmp_path / "musan")
    ww.untar_stream("espelho://sem-rede/musan.tar.gz", destino, ww.musan_member, urlopen=servidor)
    no_disco = {os.path.relpath(os.path.join(b, n), destino).replace(os.sep, "/")
                for b, _, ns in os.walk(destino) for n in ns}
    assert no_disco == {
        "musan/LICENSE", "musan/README", "musan/music/fma/LICENSE",
        "musan/music/fma/music-fma-0001.wav", "musan/noise/free-sound/LICENSE",
        "musan/noise/free-sound/noise-0001.wav"}  # ANNOTATIONS não é nota, e nada de speech/


def test_nota_de_licenca_de_speech_nao_licencia_musica(tmp_path):
    # `_musan_notes` lê o `LICENSE` sem extensão da música e ignora o que veio de `speech/`:
    # uma nota de fala que cita uma faixa não pode dar licença a uma música sem nota própria.
    base = str(tmp_path)
    musan = _musan_tree(base, {}, musica=3)
    os.remove(os.path.join(musan, "LICENSE.txt"))
    with open(os.path.join(musan, "music", "LICENSE"), "w", encoding="utf-8") as f:
        f.write("m0.wav\tCC BY 4.0\nm1.wav\tCC BY 4.0\n")  # sem extensão, na pasta da música
    os.makedirs(os.path.join(musan, "speech"))
    with open(os.path.join(musan, "speech", "LICENSE.txt"), "w", encoding="utf-8") as f:
        f.write("m2.wav\tCC BY 4.0\n")
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    assert music == [] and kept is False  # m2 ficou sem nota legível: a música toda cai
    with open(os.path.join(musan, "music", "LICENSE"), "a", encoding="utf-8") as f:
        f.write("m2.wav\tCC BY 4.0\n")
    with _Root(base, _fake_seconds):
        music, noise, kept = ww._musan_files()
    assert kept is True and len(music) == 3  # o LICENSE sem extensão da música é lido


def test_musica_do_musan_vem_so_de_music_e_noise(tmp_path):
    # Mesmo que uma árvore tenha `speech/`, o seletor e a extração não olham para lá: a fala
    # do MUSAN mudaria o que os pisos medem.
    base = str(tmp_path)
    _musan_tree(base, {f"music/m{i}.wav": "CC BY 4.0" for i in range(4)}, subpastas_extra=("speech",))
    with _Root(base, _fake_seconds):
        music, noise, _ = ww._musan_files()
    tudo = music + noise
    assert not [f for f in tudo if "/speech/" in f]
    assert not ww.musan_member("musan/speech/speech-librivox/84/121123/84-121123-0001.wav")
    assert not ww.musan_member("musan/speech/x.flac")


def test_modo_completo_sem_as_fatias_minimas_bloqueia(tmp_path):
    # O modo completo exige a fatia do MUSAN em dev e em test. Sem o MUSAN, o MLS fecharia os
    # pisos gerais e o split passaria calado; agora `data` para antes do `gen`.
    base = str(tmp_path)
    _tree(base, readers=30)  # o MUSAN da árvore padrão, com música legível
    shutil.rmtree(os.path.join(base, "data", "musan"))
    with _Root(base, _fake_seconds):
        try:
            ww.build_split(False)
        except SystemExit as e:
            assert "BLOQUEIO" in str(e) and "MUSAN" in str(e)
        else:
            raise AssertionError("fechou o split completo sem as fatias mínimas do MUSAN")


def test_modo_completo_com_fatia_do_musan_abaixo_do_minimo_bloqueia(tmp_path):
    # 15 ruídos de 10 min = 2,5 h: dev fecha as 2,0 h e sobram 0,5 h para test, uma fatia não vazia
    # mas abaixo do mínimo de 2,0 h. Só olhar se a fatia tem algum arquivo deixava passar.
    base = str(tmp_path)
    _tree(base, readers=30, music_license=False, musan_noise=15)
    with _Root(base, _fake_seconds):
        with pytest.raises(SystemExit) as e:
            ww.build_split(False)
    msg = str(e.value)
    assert "BLOQUEIO" in msg and "MUSAN" in msg and "test" in msg and "0.50 h" in msg, msg


def test_modo_completo_aceita_as_duas_fatias_do_musan_no_minimo(tmp_path):
    # 24 ruídos de 10 min = 4,0 h: exatamente 2,0 h em cada fatia.
    base = str(tmp_path)
    _tree(base, readers=30, music_license=False, musan_noise=24)
    with _Root(base, _fake_seconds):
        sp = ww.build_split(False)
    assert sp["val"]["musan"] and sp["test"]["musan"]
    assert np.isclose(sp["val"]["sources"]["musan"]["hours"], 2.0)
    assert np.isclose(sp["test"]["sources"]["musan"]["hours"], 2.0)


def test_modo_completo_aceita_a_fatia_do_musan_com_a_musica_removida(tmp_path):
    # A música pode cair (licença), e o ruído fecha a fatia: o protocolo permite.
    base = str(tmp_path)
    _tree(base, readers=30, music_license=False)
    with _Root(base, _fake_seconds):
        sp = ww.build_split(False)
    assert sp["musan"]["music_kept"] is False
    assert sp["val"]["hours"] >= 12.0 and sp["test"]["hours"] >= 24.0


def test_ordem_sorteada_do_musan_e_consumida_em_sequencia(tmp_path):
    # Cada faixa sorteada é usada uma vez: dev consome a ordem, depois test consome o que
    # sobrou. Sem voltar para dev depois de começar test, e sem repetir faixa.
    base = str(tmp_path)
    _musan_tree(base, {f"music/m{i}.wav": "CC BY 4.0" for i in range(4)}, ruido=6, musica=4)
    with _Root(base, lambda fn: 1800.0):  # cada faixa = 0,5 h: as fatias de 2 h nunca fecham
        music, noise, _ = ww._musan_files()
        dev, test, resto = ww._split_musan(music + noise, False)
    assert not set(dev) & set(test)
    assert not (set(dev) | set(test)) & set(resto)
    assert len(dev) + len(test) + len(resto) == 10  # toda faixa em exatamente um lugar
    # A ordem obtida é a da seed 1202 e o consumo é em sequência: as primeiras vão para dev.
    order = sorted(music + noise)
    order = [order[i] for i in np.random.default_rng(1202).permutation(len(order))]
    assert dev == order[:len(dev)]


def test_teste_nao_volta_para_dev_depois_de_comecar(tmp_path):
    # No small a fatia é 0,1 h (6 min). Uma faixa de 4 min cabe em dev; a seguinte, também de
    # 4 min, não cabe mais em dev e abre test. Se a ordem fosse consumida por prioridade, a
    # faixa de 1 min seguinte voltaria para dev; a ordem sorteada é consumida em sequência.
    base = str(tmp_path)
    musan = _musan_tree(base, {f"music/m{i}.wav": "CC BY 4.0" for i in range(4)}, ruido=6, musica=4)
    ordem = sorted([os.path.join(musan, "music", f"m{i}.wav") for i in range(4)]
                   + [os.path.join(musan, "noise", f"n{i}.wav") for i in range(6)])
    ordem = [ordem[i] for i in np.random.default_rng(1202).permutation(len(ordem))]
    dur = {f: 240.0 for f in ordem}  # 4 min por faixa: duas já não cabem nos 6 min
    dur[ordem[2]] = 60.0  # a terceira é curta e ainda caberia em dev
    with _Root(base, lambda fn: dur[os.path.normpath(fn)]):
        music, noise, _ = ww._musan_files()
        dev, test, resto = ww._split_musan(music + noise, True)
    assert dev == [ordem[0]], [os.path.basename(f) for f in dev]
    assert test == [ordem[1], ordem[2]]  # a curta não volta para dev
    assert dev + test + resto == ordem


def test_no_small_a_ordem_do_musan_tambem_e_sequencial(tmp_path):
    base = str(tmp_path)
    _musan_tree(base, {f"music/m{i}.wav": "CC BY 4.0" for i in range(4)}, ruido=6, musica=4)
    with _Root(base, lambda fn: 120.0):  # 2 min por faixa; a fatia do small é 0,1 h
        music, noise, _ = ww._musan_files()
        dev, test, resto = ww._split_musan(music + noise, True)
    assert not set(dev) & set(test)
    order = sorted(music + noise)
    order = [order[i] for i in np.random.default_rng(1202).permutation(len(order))]
    assert dev == order[:len(dev)] and test == order[len(dev):len(dev) + len(test)]


def test_split_sem_leitor_repetido_e_estavel(tmp_path):
    base = str(tmp_path)
    _tree(base, readers=30)
    with _Root(base, _fake_seconds):
        a = ww.build_split(False)
        b = ww.build_split(False)
        treino = set(a["train_readers"])
        esperado = len([f for f in ww._mls_files("train") if ww._reader_of(f) in treino])
        assert a == b  # a mesma semente, o mesmo split em toda chamada
        assert set(a["train_readers"]).isdisjoint(a["val"]["readers"])
        assert set(a["train_readers"]).isdisjoint(a["test"]["readers"])
        assert set(a["val"]["readers"]).isdisjoint(a["test"]["readers"])
        # horas mínimas, contadas depois dos filtros
        assert a["val"]["hours"] >= 12.0 and a["test"]["hours"] >= 24.0
        # o split.json diz quantos arquivos de MLS os leitores de treino têm
        assert a["train_mls_files"] == esperado
        assert _split(base)["train_mls_files"] == esperado


def test_pisos_com_musica_removida(tmp_path):
    # Sem a nota de licença por arquivo, a música cai; os leitores completam os pisos.
    base = str(tmp_path)
    _tree(base, readers=30, music_license=False)
    with _Root(base, _fake_seconds):
        sp = ww.build_split(False)
    assert sp["musan"]["music_kept"] is False
    assert sp["val"]["hours"] >= 12.0 and sp["test"]["hours"] >= 24.0


def test_teto_de_4h_no_caminho_de_producao(tmp_path):
    # Remover o teto no `build_split`/`speech_files` não pode passar: um leitor que entrega
    # 6 h de áudio entra com no máximo 4 h, no split.json e no que `speech_files("val")` lê.
    base = str(tmp_path)
    _tree(base, readers=30, files_per_reader=6, dev_files=2, test_files=2)

    def seg(fn):
        fn = os.path.normpath(fn).replace("\\", "/")
        if "/train/audio/" in fn:
            return 3600.0  # cada arquivo de leitor = 1 h: 6 arquivos por leitor
        return _fake_seconds(fn)

    with _Root(base, seg):
        sp = ww.build_split(False)
        lidos = ww.speech_files("val", False)
    readers = sp["val"]["readers"] + sp["test"]["readers"]
    assert readers  # algum leitor entrou; o teto vale para cada um
    por_leitor = {}
    for f in lidos:
        rid = ww._reader_of(f)
        if rid is not None:
            por_leitor.setdefault(rid, 0.0)
            por_leitor[rid] += seg(f)
    assert por_leitor, "nenhum arquivo de leitor em speech_files"
    assert max(por_leitor.values()) <= 4 * 3600.0 + 1e-6, por_leitor


def test_leitor_acima_do_teto_de_4h_e_cortado_em_arquivos_inteiros(monkeypatch, tmp_path):
    # O último arquivo que passaria do teto não entra: o leitor dá no máximo 4,0 h e o
    # restante dos arquivos dele não é usado em lugar nenhum. 2 h + 2 h entram; a 3ª fica fora.
    files = ["a", "b", "c"]
    segs = {"a": 7200.0, "b": 7200.0, "c": 7200.0}
    monkeypatch.setattr(ww, "file_seconds", lambda fn: segs[os.path.basename(fn)])
    sel, h = ww.take_whole(files, 4.0)
    assert sel == ["a", "b"] and h == 4.0
    # Um arquivo que fecha exatamente o teto entra.
    segs.update({"a": 3600.0, "b": 10800.0, "c": 60.0})
    sel, h = ww.take_whole(files, 4.0)
    assert sel == ["a", "b"] and h == 4.0


def test_leitura_que_nao_fecha_os_pisos_para_com_bloqueio(tmp_path):
    base = str(tmp_path)
    _tree(base, readers=2)  # não há leitores para completar 12 h e 24 h
    with _Root(base, _fake_seconds):
        try:
            ww.build_split(False)
        except SystemExit as e:
            assert "BLOQUEIO" in str(e)
        else:
            raise AssertionError("fechou o split sem os pisos")


def test_cmd_data_checa_o_split_antes_de_gerar(monkeypatch, tmp_path):
    # `cmd_data` tem que parar no BLOQUEIO do split: nada de gen depois de um split curto.
    base = str(tmp_path)
    _tree(base, readers=2)
    chamadas = []

    def fake_build(small):
        chamadas.append(small)
        raise SystemExit("BLOQUEIO: poucos leitores")
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "file_seconds", _fake_seconds)
    monkeypatch.setattr(ww, "download_data", lambda small: None)
    monkeypatch.setattr(ww, "_libri_files", lambda: ["a.flac"])  # o modo completo exige o LibriSpeech
    monkeypatch.setattr(ww, "_marked", lambda src: True)  # inteiro, com o marcador
    monkeypatch.setattr(ww, "build_split", fake_build)
    with pytest.raises(SystemExit) as e:
        ww.cmd_data(False)
    assert "BLOQUEIO" in str(e.value)
    assert chamadas == [False]


# ---------------------------------------------------------------- shards e manifesto
def _emb_ok(shards, **kw):
    n = sum(int(s["n"]) for s in shards) // ww.FRAME
    return np.zeros((n, 96), np.float32), (np.arange(n) + 1) * ww.FRAME / ww.SR


def _emb_por_shard(shards, **kw):
    """Um quadro por 16.000 amostras de cada shard, contando pelo tamanho de cada um."""
    out, times = [], []
    for s in shards:
        n = max(1, int(s["n"]) // ww.FRAME)
        out.append(np.zeros((n, 96), np.float32))
        times.append((int(s["offset"]) + np.arange(n) * ww.FRAME) / ww.SR)
    return np.concatenate(out), np.concatenate(times)


def _stream_x():
    return np.zeros(int(0.35 * 3600 * ww.SR), np.int16)  # 4 shards de 0,1 h no small


def test_conjunto_parcial_de_shard_nunca_e_lido_como_cache(tmp_path):
    # Uma falha no meio deixa alguns `stream_<split>_<i>.npz` no disco. Sem o manifesto que
    # publica o conjunto, eles não são cache: o leitor não os aceita.
    base = str(tmp_path)
    work = os.path.join(base, "work")
    os.makedirs(work, exist_ok=True)
    for i in range(2):
        np.savez(os.path.join(work, f"stream_val_{i}.npz"), x=np.zeros(10, np.int16), offset=10 * i)
    with _Root(base):
        assert ww.stream_shard_files("val") == []
        try:
            ww.load_stream("val")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("leu um conjunto parcial como cache")


def test_falha_antes_da_publicacao_e_nova_execucao(monkeypatch, tmp_path):
    base = str(tmp_path)
    x = _stream_x()

    def emb_falha(shards, **kw):
        raise RuntimeError("falha de propósito no embedding")
    with pytest.raises(RuntimeError):
        _publica(monkeypatch, base, "val", x, emb=emb_falha)
    # O que a tentativa gravou não tem manifesto: nenhum leitor o toma por cache.
    assert ww.stream_shard_files("val") == []
    with pytest.raises(FileNotFoundError):
        ww.load_stream("val")
    with pytest.raises(FileNotFoundError):
        ww.stream_shard_path("val", 0)
    # Nova execução: o conjunto fecha e é lido, e a sobra da tentativa sai.
    paths = _publica(monkeypatch, base, "val", x)
    assert len(paths) >= 3 and ww.stream_shard_files("val") == paths
    assert len(ww.load_stream("val")["times"]) > 0
    resto = set(os.listdir(os.path.join(base, "work")))
    assert resto == {os.path.basename(p) for p in paths} | {"stream_val.json"}, resto


def test_falha_durante_a_publicacao_e_nova_execucao(monkeypatch, tmp_path):
    # O manifesto é trocado por último. Uma falha antes dele deixa o conjunto incompleto:
    # sem manifesto, ele não é cache, mesmo com os shards já gravados.
    base = str(tmp_path)
    x = _stream_x()
    real = os.replace

    def replace_falha(src, dst):
        if str(dst).endswith(".json"):
            raise OSError("falha de propósito ao publicar o manifesto")
        return real(src, dst)
    with monkeypatch.context() as m:
        m.setattr(ww.os, "replace", replace_falha)
        with pytest.raises(OSError):
            _publica(m, base, "val", x)
        assert ww.stream_shard_files("val") == []
        with pytest.raises(FileNotFoundError):
            ww.load_stream("val")
    paths = _publica(monkeypatch, base, "val", x)
    assert ww.stream_shard_files("val") == paths
    assert len(ww.load_stream("val")["times"]) > 0


def _sha_de(paths):
    return {p: ww.sha256_file(p) for p in paths}


def _ganchos(monkeypatch, split, fotografia):
    """Tira `fotografia()` dentro da passada de embedding e logo antes de o manifesto ser trocado."""
    real = os.replace

    def emb(shards, **kw):
        fotografia("embedding")
        return _emb_ok(shards)

    def replace(src, dst):
        if str(dst).endswith(".json"):
            fotografia("manifesto")
        return real(src, dst)
    monkeypatch.setattr(ww.os, "replace", replace)
    return emb


def test_primeira_publicacao_nao_expoe_nada_antes_do_manifesto(monkeypatch, tmp_path):
    base = str(tmp_path)
    vistos = []

    def foto(onde):
        try:
            ww.load_stream("val")
            lido = True
        except FileNotFoundError:
            lido = False
        try:
            ww.stream_shard_path("val", 0)
            caminho = True
        except FileNotFoundError:
            caminho = False
        vistos.append((onde, ww.stream_shard_files("val"), lido, caminho))
    emb = _ganchos(monkeypatch, "val", foto)
    paths = _publica(monkeypatch, base, "val", np.zeros(50 * ww.SR, np.int16), emb=emb)
    assert [v[0] for v in vistos] == ["embedding", "manifesto"]
    assert all(v[1:] == ([], False, False) for v in vistos), vistos
    assert ww.stream_shard_files("val") == paths and len(paths) == 3


def test_republicacao_nao_expoe_shard_novo_pelo_manifesto_antigo(monkeypatch, tmp_path):
    base = str(tmp_path)
    a = _publica(monkeypatch, base, "val", np.full(50 * ww.SR, 1, np.int16))
    hashes, horas = _sha_de(a), ww.load_stream("val")["hours"]
    vistos = []

    def foto(onde):
        vistos.append((ww.stream_shard_files("val") == a, _sha_de(a) == hashes,
                       ww.load_stream("val")["hours"] == horas))
    emb = _ganchos(monkeypatch, "val", foto)
    b = _publica(monkeypatch, base, "val", np.full(70 * ww.SR, 2, np.int16), emb=emb)
    assert len(vistos) == 2 and all(all(v) for v in vistos), vistos  # o antigo, intacto, até a troca
    assert not set(a) & set(b)  # nomes exclusivos de cada geração
    assert ww.stream_shard_files("val") == b
    assert not [p for p in a if os.path.exists(p)]  # a geração velha sai depois da troca


def test_falha_na_troca_do_manifesto_deixa_o_cache_antigo_intacto(monkeypatch, tmp_path):
    base = str(tmp_path)
    a = _publica(monkeypatch, base, "val", np.full(50 * ww.SR, 1, np.int16))
    hashes = _sha_de(a)
    real = os.replace

    def replace(src, dst):
        if str(dst).endswith(".json"):
            raise OSError("falha de propósito na troca do manifesto")
        return real(src, dst)
    monkeypatch.setattr(ww.os, "replace", replace)
    with pytest.raises(OSError):
        _publica(monkeypatch, base, "val", np.full(70 * ww.SR, 2, np.int16))
    assert ww.stream_shard_files("val") == a and _sha_de(a) == hashes
    assert ww.load_stream("val")["hours"] == 50 / 3600
    # O que a tentativa gravou não é citado e sai na próxima publicação que termina bem.
    monkeypatch.setattr(ww.os, "replace", real)
    b = _publica(monkeypatch, base, "val", np.full(70 * ww.SR, 2, np.int16))
    assert sorted(os.listdir(os.path.join(base, "work"))) == sorted(
        [os.path.basename(p) for p in b] + ["stream_val.json"])


def _interrompe_logo_depois_do_manifesto(monkeypatch):
    """O `os.replace` do manifesto roda de verdade e um Ctrl-C chega antes de ele voltar ao chamador."""
    real = os.replace

    def replace(src, dst):
        real(src, dst)
        if str(dst).endswith(".json"):
            raise KeyboardInterrupt("interrupção logo depois da troca do manifesto")
    monkeypatch.setattr(ww.os, "replace", replace)


def test_interrupcao_depois_da_troca_do_manifesto_nao_apaga_a_geracao_publicada(monkeypatch, tmp_path):
    # Quando a troca conclui e o Ctrl-C chega antes de o `os.replace` voltar, o manifesto em disco
    # já nomeia a geração nova. Nenhum caminho de falha apaga arquivo, então os shards que ele
    # cita ficam; apagá-los deixaria um manifesto sem nenhum shard acessível.
    x = _sample_audio()
    eventos = _sample_eventos("voz")
    for caso in ("primeira", "republicacao"):
        base = str(tmp_path / caso)
        if caso == "republicacao":
            antigos = _publica(monkeypatch, base, "test", np.zeros(50 * ww.SR, np.int16), shard_s=200)
        with monkeypatch.context() as m:
            _interrompe_logo_depois_do_manifesto(m)
            with pytest.raises(KeyboardInterrupt):
                _publica(m, base, "test", x, events=eventos, texts=["t"] * 10, shard_s=200)
        monkeypatch.setattr(ww, "ROOT", base)
        paths = ww.stream_shard_files("test")
        assert len(paths) == 1 and os.path.exists(paths[0]), caso  # os arquivos do manifesto existem
        assert len(ww.load_stream("test", with_x=True)["x"]) == len(x), caso
        dst = os.path.join(base, "check.wav")
        assert len(ex.sample(dst)) >= 10, caso
        # A geração antiga, se havia, fica até a próxima publicação varrer: não é lida, mas não some.
        nomes = {n for n in os.listdir(os.path.join(base, "work")) if n.startswith("stream_test")}
        antiga = {os.path.basename(p) for p in antigos} if caso == "republicacao" else set()
        assert nomes == {os.path.basename(paths[0]), "stream_test.json"} | antiga, (caso, nomes)
        _publica(monkeypatch, base, "test", x, events=eventos, texts=["t"] * 10, shard_s=200)
        resto = {n for n in os.listdir(os.path.join(base, "work")) if n.startswith("stream_test")}
        assert len(resto) == 2 and not (resto & antiga), (caso, resto)  # a seguinte limpa a antiga


def test_interrupcao_antes_da_troca_do_manifesto_deixa_a_geracao_antiga_publicada(monkeypatch, tmp_path):
    # O contraponto: o manifesto em disco ainda nomeia a geração antiga, que fica intacta e lida.
    # A nova não é citada por manifesto nenhum e sai na próxima publicação que termina bem.
    base = str(tmp_path)
    antigos = _publica(monkeypatch, base, "val", np.full(50 * ww.SR, 1, np.int16))
    hashes = _sha_de(antigos)
    real = os.replace

    def replace(src, dst):
        if str(dst).endswith(".json"):
            raise KeyboardInterrupt("interrupção antes da troca do manifesto")
        return real(src, dst)
    monkeypatch.setattr(ww.os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        _publica(monkeypatch, base, "val", np.full(70 * ww.SR, 2, np.int16))
    assert ww.stream_shard_files("val") == antigos and _sha_de(antigos) == hashes
    assert ww.load_stream("val")["hours"] == 50 / 3600
    monkeypatch.setattr(ww.os, "replace", real)
    novos = _publica(monkeypatch, base, "val", np.full(70 * ww.SR, 2, np.int16))
    assert sorted(os.listdir(os.path.join(base, "work"))) == sorted(
        [os.path.basename(p) for p in novos] + ["stream_val.json"])


def _manifesto_ilegivel(monkeypatch, split, tipo):
    """Com `estado["ligado"]`, ler `work/stream_<split>.json` falha; o arquivo em disco não muda.

    `tipo` "eio": a abertura levanta `OSError(EIO)`; "json": o texto lido vem cortado e o
    `json.load` levanta `JSONDecodeError`. Vale para quem abrir o manifesto por `open`.
    """
    estado = {"ligado": False}
    real = builtins.open

    def abre(file, mode="r", *a, **k):
        alvo = isinstance(file, str) and os.path.basename(file) == f"stream_{split}.json"
        if estado["ligado"] and alvo and "r" in mode:
            if tipo == "eio":
                raise OSError(errno.EIO, "falha de leitura de propósito", file)
            return io.StringIO('["stream_')
        return real(file, mode, *a, **k)
    monkeypatch.setattr(builtins, "open", abre)
    return estado


def _confere_publicado(base, split, n):
    """Todo nome do manifesto existe, e `load_stream` e `sample` abrem a geração publicada."""
    with open(os.path.join(base, "work", f"stream_{split}.json"), encoding="utf-8") as f:
        nomes = json.load(f)
    faltam = [n_ for n_ in nomes if not os.path.exists(os.path.join(base, "work", n_))]
    assert nomes and not faltam, faltam
    assert len(ww.load_stream(split, with_x=True)["x"]) == n
    assert len(ex.sample(os.path.join(base, "check.wav"))) >= 10


def test_manifesto_ilegivel_depois_da_troca_nao_apaga_o_que_ele_cita(monkeypatch, tmp_path):
    # Rodada 3: a troca concluiu, o Ctrl-C chegou antes de o `os.replace` voltar, e a releitura
    # do manifesto falhou (EIO ou JSON cortado). A limpeza da exceção tomava a falha por "nada
    # publicado" e apagava os shards que o manifesto em disco cita. Com a leitura de volta, todo
    # nome citado existe e os dois leitores abrem a geração, na primeira publicação e na seguinte.
    x = _sample_audio()
    eventos = _sample_eventos("voz")
    for tipo in ("eio", "json"):
        for caso in ("primeira", "republicacao"):
            base = str(tmp_path / f"{tipo}-{caso}")
            if caso == "republicacao":
                _publica(monkeypatch, base, "test", np.zeros(50 * ww.SR, np.int16), shard_s=200)
            with monkeypatch.context() as m:
                ilegivel = _manifesto_ilegivel(m, "test", tipo)
                real = os.replace

                def replace(src, dst, real=real, ilegivel=ilegivel):
                    real(src, dst)
                    if str(dst).endswith(".json"):
                        ilegivel["ligado"] = True
                        raise KeyboardInterrupt("interrupção logo depois da troca do manifesto")
                m.setattr(ww.os, "replace", replace)
                with pytest.raises(KeyboardInterrupt):
                    _publica(m, base, "test", x, events=eventos, texts=["t"] * 10, shard_s=200)
            monkeypatch.setattr(ww, "ROOT", base)
            _confere_publicado(base, "test", len(x))


def test_manifesto_ilegivel_numa_republicacao_nao_apaga_a_geracao_publicada(monkeypatch, tmp_path):
    # Rodada 3: a varredura do começo tomava um manifesto ilegível por "nada publicado" e apagava
    # a geração que ele cita; com a troca nova interrompida, o manifesto ficava sem shard. Aqui a
    # leitura falha do começo ao fim de duas publicações: uma interrompida antes da troca, que
    # deixa a geração antiga intacta, e outra que termina bem, publica a nova e varre o resto.
    x = _sample_audio()
    eventos = _sample_eventos("voz")
    for tipo in ("eio", "json"):
        base = str(tmp_path / tipo)
        antigos = _publica(monkeypatch, base, "test", x, events=eventos, texts=["t"] * 10, shard_s=200)
        hashes = _sha_de(antigos)
        with monkeypatch.context() as m:
            _manifesto_ilegivel(m, "test", tipo)["ligado"] = True
            real = os.replace

            def replace(src, dst, real=real):
                if str(dst).endswith(".json"):
                    raise KeyboardInterrupt("interrupção antes da troca do manifesto")
                return real(src, dst)
            m.setattr(ww.os, "replace", replace)
            with pytest.raises(KeyboardInterrupt):
                _publica(m, base, "test", x[::-1].copy(), events=eventos, texts=["t"] * 10, shard_s=200)
        monkeypatch.setattr(ww, "ROOT", base)
        assert ww.stream_shard_files("test") == antigos and _sha_de(antigos) == hashes, tipo
        _confere_publicado(base, "test", len(x))
        with monkeypatch.context() as m:
            _manifesto_ilegivel(m, "test", tipo)["ligado"] = True
            novos = _publica(m, base, "test", x, events=eventos, texts=["t"] * 10, shard_s=200)
        monkeypatch.setattr(ww, "ROOT", base)
        assert ww.stream_shard_files("test") == novos, tipo
        _confere_publicado(base, "test", len(x))
        resto = {n for n in os.listdir(os.path.join(base, "work")) if n.startswith("stream_test")}
        assert resto == {os.path.basename(p) for p in novos} | {"stream_test.json"}, (tipo, resto)


def test_cache_de_nomes_numerados_segue_legivel_e_sobrevive_a_falha(monkeypatch, tmp_path):
    # O cache da rodada anterior usa `stream_<split>_<i>.npz` e um manifesto que os nomeia.
    base = str(tmp_path)
    novo = _publica(monkeypatch, base, "val", np.full(50 * ww.SR, 1, np.int16))
    work = os.path.join(base, "work")
    antigos = []
    for i, p in enumerate(novo):
        dst = os.path.join(work, f"stream_val_{i}.npz")
        os.replace(p, dst)
        antigos.append(dst)
    with open(os.path.join(work, "stream_val.json"), "w", encoding="utf-8") as f:
        json.dump([os.path.basename(p) for p in antigos], f)
    assert ww.stream_shard_files("val") == antigos
    assert len(ww.load_stream("val")["times"]) > 0
    hashes = _sha_de(antigos)

    def falha(shards, **kw):
        raise RuntimeError("falha de propósito")
    with pytest.raises(RuntimeError):
        _publica(monkeypatch, base, "val", np.zeros(70 * ww.SR, np.int16), emb=falha)
    assert ww.stream_shard_files("val") == antigos and _sha_de(antigos) == hashes


def test_sobras_ficam_inertes_ate_a_proxima_publicacao_que_termina_bem(monkeypatch, tmp_path):
    # Sobras de uma execução morta, ao lado de um cache publicado, e uma publicação nova que falha:
    # o cache publicado segue intacto e lido, e nenhuma sobra é lida. Só a publicação que termina
    # bem as varre, porque só ela sabe, sem reler o manifesto, o que ele cita.
    base = str(tmp_path)
    a = _publica(monkeypatch, base, "val", np.full(50 * ww.SR, 1, np.int16))
    hashes = _sha_de(a)
    work = os.path.join(base, "work")
    sobras = ["stream_val_0.tmp99999.npz", "stream_val_deadbeef_0.npz", "stream_val_deadbeef_0.npz.emb.npz",
              "stream_val.json.tmp99999"]
    for nome in sobras:
        open(os.path.join(work, nome), "wb").write(b"x")

    def falha(shards, **kw):
        raise RuntimeError("falha de propósito")
    with pytest.raises(RuntimeError):
        _publica(monkeypatch, base, "val", np.zeros(70 * ww.SR, np.int16), emb=falha)
    assert ww.stream_shard_files("val") == a and _sha_de(a) == hashes
    assert ww.load_stream("val")["hours"] == 50 / 3600
    b = _publica(monkeypatch, base, "val", np.zeros(70 * ww.SR, np.int16))
    assert sorted(os.listdir(work)) == sorted([os.path.basename(p) for p in b] + ["stream_val.json"])


def test_sobras_de_outra_execucao_saem_na_proxima_publicacao(monkeypatch, tmp_path):
    # Um temporário com o PID de uma execução morta nunca é reutilizado: o nome dele não bate
    # com o da execução seguinte. A publicação limpa as sobras do split, e só dele.
    base = str(tmp_path)
    work = os.path.join(base, "work")
    os.makedirs(work)
    sobras = ["stream_val_0.tmp99999.npz", "stream_val_0.tmp99999.npz.emb.npz", "stream_val_0.npz",
              "stream_val_deadbeef_0.npz", "stream_val.json.tmp99999"]
    alheios = ["stream_test_0.npz", "stream_test_deadbeef_0.npz", "stream_test.npz", "clips_pos_val.npz"]
    for nome in sobras + alheios:
        open(os.path.join(work, nome), "wb").write(b"x")
    paths = _publica(monkeypatch, base, "val", np.zeros(50 * ww.SR, np.int16))
    resto = set(os.listdir(work))
    assert resto == {os.path.basename(p) for p in paths} | {"stream_val.json"} | set(alheios)


def test_cache_v1_sem_manifesto_continua_legivel(tmp_path):
    # O cache v1 é um arquivo só, `stream_<split>.npz`, sem manifesto: segue valendo.
    base = str(tmp_path)
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    n = int(0.05 * 3600 * ww.SR)
    np.savez(os.path.join(base, "work", "stream_val.npz"), x=np.zeros(n, np.int16),
             offset=0, events=json.dumps([]), texts=json.dumps([]), hours=n / ww.SR / 3600,
             emb=np.zeros((max(1, n // ww.FRAME), 96), np.float32),
             times=(np.arange(max(1, n // ww.FRAME)) + 1) * ww.FRAME / ww.SR)
    with _Root(base):
        assert ww.stream_shard_files("val") == []
        st = ww.load_stream("val")
    assert len(st["times"]) > 0 and st["shards"] == []


# ---------------------------------------------------------------- leitura sob demanda
def _npz_shards(base, x, max_n):
    """Shards `.npz` de verdade, como os que o `write_stream_shards` grava."""
    paths, off = [], 0
    for i, part in enumerate(ww.audio_shards(x, max_n)):
        fn = os.path.join(base, f"s{i}.npz")
        np.savez(fn, x=part, offset=off)
        paths.append(fn)
        off += len(part)
    return paths


def test_leitor_de_shard_le_so_o_intervalo_pedido(tmp_path):
    # O `np.load(mm, mmap_mode="r")` de um `.npz` devolve `ndarray`: o membro inteiro vem para
    # a memória. O leitor tem que abrir o zip e ler só o intervalo pedido de cada shard.
    base = str(tmp_path)
    x = np.arange(300000, dtype=np.int16)
    paths = _npz_shards(base, x, 100000)
    shards = ww.load_audio_shards(paths)
    assert sum(int(s["n"]) for s in shards) == len(x)
    # O leitor não pode guardar o áudio: só o tamanho e de onde ler.
    assert not any(isinstance(s.get("x"), np.ndarray) and s["x"].size > 1 for s in shards)
    assert np.array_equal(ww.read_span(shards, 150000, 160000), x[150000:160000])
    assert np.array_equal(ww.read_span(shards, 0, len(x)), x)


def test_leitor_nao_materializa_os_shards_todos(monkeypatch, tmp_path):
    # Um fake que conta quantas amostras o leitor puxa de cada arquivo: pedir 1.000 amostras
    # de dois shards de 100.000 não pode trazer os shards inteiros.
    base = str(tmp_path)
    n = 200000
    x = np.zeros(n, np.int16)
    paths = _npz_shards(base, x, 100000)
    shards = ww.load_audio_shards(paths)
    lidos = []
    real = ww._shard_read

    def conta(path_, key, a, b):
        lidos.append((os.path.basename(path_), b - a))
        return real(path_, key, a, b)
    monkeypatch.setattr(ww, "_shard_read", conta)
    got = ww.read_span(shards, 5000, 6000)
    assert np.array_equal(got, x[5000:6000])
    assert sum(d for _, d in lidos) == 1000  # só o intervalo, não os 200.000


def test_leitor_de_shard_nao_le_o_membro_inteiro_do_arquivo(monkeypatch, tmp_path):
    # Contar o `b - a` pedido a `_shard_read` não vê um leitor que lê o membro inteiro e corta
    # depois. Aqui conta o que sai do arquivo, num shard sem compressão como o de produção.
    import io
    import zipfile
    base = str(tmp_path)
    x = np.arange(500000, dtype=np.int16)  # 1 MB de áudio
    shards = ww.load_audio_shards(_npz_shards(base, x, len(x)))
    lidos = []

    class Conta:
        def __init__(self, f):
            self.f = f

        def read(self, *a):
            b = self.f.read(*a)
            lidos.append(len(b))
            return b

        def __getattr__(self, nome):
            return getattr(self.f, nome)

        def __enter__(self):
            self.f.__enter__()
            return self

        def __exit__(self, *a):
            return self.f.__exit__(*a)

    abrir = io.open
    with monkeypatch.context() as m:
        m.setattr(zipfile.io, "open", lambda *a, **k: Conta(abrir(*a, **k)))
        got = ww.read_span(shards, 5000, 5200)
    assert np.array_equal(got, x[5000:5200])
    assert sum(lidos) < len(x) * 2 // 20, sum(lidos)  # menos de 5% do membro de 1 MB


def test_load_stream_nao_le_o_audio_para_contar_as_amostras(monkeypatch, tmp_path):
    # `d["x"].shape[0]` descomprime o áudio de cada shard só para saber o tamanho; o tamanho
    # vem do cabeçalho do `.npy`. O áudio só é lido por intervalo, quando alguém o pede.
    base = str(tmp_path)
    _publica(monkeypatch, base, "val", np.zeros(50 * ww.SR, np.int16))
    pedidos = []
    real = np.load

    class Espia:
        def __init__(self, d):
            self.d = d

        def __getitem__(self, key):
            pedidos.append(key)
            return self.d[key]

        def __getattr__(self, nome):
            return getattr(self.d, nome)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.d.close()

    monkeypatch.setattr(ww.np, "load", lambda *a, **k: Espia(real(*a, **k)))
    for with_x in (False, True):
        st = ww.load_stream("val", with_x=with_x)
        assert np.isclose(st["hours"], 50 / 3600)
    assert pedidos and "x" not in pedidos, set(pedidos)


def test_leitura_de_um_lote_nao_abre_os_outros_shards(monkeypatch, tmp_path):
    # O leitor guarda só caminho e tamanho: ler o primeiro lote não abre o áudio dos outros.
    base = str(tmp_path)
    paths = _npz_shards(base, np.zeros(300000, np.int16), 100000)
    shards = ww.load_audio_shards(paths)
    abertos = []
    real = ww._shard_read

    def conta(path_, key, a, b):
        abertos.append(os.path.basename(path_))
        return real(path_, key, a, b)
    monkeypatch.setattr(ww, "_shard_read", conta)
    ww.read_span(shards, 0, 1000)
    assert abertos == ["s0.npz"]


class _FuturoFalso:
    def __init__(self, ex, valor):
        self.ex, self.valor = ex, valor

    def result(self):
        self.ex.consumidos += 1
        return self.valor


class _ExecutorFalso:
    """Conta quantos jobs estão submetidos e ainda não consumidos, no pico.

    O `map` é ansioso como o de verdade: submete todos os jobs antes de devolver o primeiro
    resultado. Os jobs não rodam; cada um devolve um resultado mínimo do tipo certo.
    """
    ultimo = None

    def __init__(self, *a, **kw):
        self.enviados = self.consumidos = self.pico = 0

    def __enter__(self):
        _ExecutorFalso.ultimo = self
        return self

    def __exit__(self, *a):
        return False

    def submit(self, fn, *args):
        self.enviados += 1
        self.pico = max(self.pico, self.enviados - self.consumidos)
        if fn is ww._stream_chunk:
            return _FuturoFalso(self, (np.zeros((1, 96), np.float32), np.zeros(1)))
        return _FuturoFalso(self, np.zeros(1, np.float32))

    def map(self, fn, *its):
        fs = [self.submit(fn, *a) for a in zip(*its)]
        return (f.result() for f in fs)


class _AudioFalso:
    """Um áudio de `n` amostras que não ocupa memória: qualquer fatia vira 1 amostra."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, key):
        return np.zeros(1, np.int16)


def _shards_falsos(n):
    return [{"path": "x", "n": n // 2, "offset": 0}, {"path": "x", "n": n - n // 2, "offset": n // 2}]


def _le_nada(path_, key, a, b):
    return np.zeros(1, np.int16)


def test_executor_recebe_uma_janela_de_lotes_e_nao_todos(monkeypatch):
    # Os quatro caminhos paralelos têm 8 lotes. Um executor que recebe todos de uma vez (o `map`
    # submete a lista inteira antes do primeiro resultado) enche a memória de lotes de áudio:
    # os lotes têm que entrar aos poucos, um novo a cada resultado consumido.
    import concurrent.futures
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _ExecutorFalso)
    workers = 3
    n_modelo, n_emb = 8 * 1800 * ww.SR, 8 * 120 * ww.SR + 160
    caminhos = {
        "model_shards": lambda: ww.model_scores_shards(_shards_falsos(n_modelo), "x", workers=workers,
                                                       read=_le_nada)[0],
        "model_par": lambda: ww.model_scores_par(_AudioFalso(n_modelo), "x", workers=workers)[0],
        "emb_shards": lambda: ww.stream_embeddings_shards(_shards_falsos(n_emb), workers=workers,
                                                          read=_le_nada)[0],
        "emb_array": lambda: ww.stream_embeddings(None, _AudioFalso(n_emb), workers=workers)[0],
    }
    for nome, roda in caminhos.items():
        assert len(roda()) == 8, nome
        ex = _ExecutorFalso.ultimo
        assert ex.enviados == 8 and ex.consumidos == 8, nome  # nenhum lote foi perdido
        assert ex.pico <= 2 * workers, (nome, ex.pico)  # e nunca mais que uma janela em trânsito


def test_janela_devolve_os_resultados_na_ordem_com_o_executor_de_verdade():
    # O mesmo contrato do `ex.map`: ordem dos jobs, qualquer que seja a ordem de chegada.
    import operator
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2, mp_context=ww.mp.get_context("spawn")) as ex:
        assert list(ww._map_window(ex, operator.neg, iter(range(7)), 3)) == [-i for i in range(7)]
        assert list(ww._map_window(ex, operator.neg, iter([]), 3)) == []


def test_leitor_preguicoso_le_intervalos_e_recusa_passo(tmp_path):
    # `load_stream(with_x=True)` expõe o áudio como leitor de intervalos: ele lê o pedaço e
    # falha num passo diferente de 1, em vez de devolver uma série fora de ordem.
    base = str(tmp_path)
    x = np.arange(50000, dtype=np.int16)
    paths = _npz_shards(base, x, 20000)
    lazy = ww._LazyShards(ww.load_audio_shards(paths))
    assert len(lazy) == len(x)
    assert np.array_equal(lazy[100:200], x[100:200])
    assert np.array_equal(lazy[0:1000], x[0:1000])
    assert lazy[-1] == x[-1]  # índice negativo conta a partir do fim
    try:
        lazy[::2]
    except IndexError:
        pass
    else:
        raise AssertionError("leu uma fatia de passo 2")


def test_passada_do_model_nao_le_o_audio_todo_antes(monkeypatch, tmp_path):
    # O `Model` pede um lote por vez: nenhum pedido pode chegar perto do stream inteiro. Um
    # leitor que materializa tudo não faz pedido nenhum pela leitura por intervalo, e o teste
    # pega isso pela contagem de shards abertos de uma vez.
    base = str(tmp_path)
    n = int(4000 * ww.SR)
    paths = _npz_shards(base, np.zeros(n, np.int16), int(1000 * ww.SR))
    shards = ww.load_audio_shards(paths)
    pedidos = []
    real = ww._shard_read

    def conta(path_, key, a, b):
        pedidos.append(b - a)
        return real(path_, key, a, b)
    monkeypatch.setattr(ww, "_shard_read", conta)
    ww.model_scores_shards(shards, "x", workers=1,
                           scorer=lambda x: np.zeros(len(x) // ww.FRAME, np.float32))
    # O maior pedido é um lote (1.800 s) mais o aquecimento, não o stream de 4.000 s.
    assert pedidos, "o Model não leu por intervalo: materializou os shards"
    assert max(pedidos) <= int(1800 * ww.SR) + int(12 * ww.SR)


# ---------------------------------------------------------------- filtro da palavra
def test_palavra_no_transcrito_fica_fora_e_fleurs_dev_nunca_entra(tmp_path):
    base = str(tmp_path)
    _tree(base, readers=8, word_in={"dev_0", "test_0", "r1_f0"})
    with _Root(base, _fake_seconds):
        val = ww.speech_files("val", False)
        test = ww.speech_files("test", False)
        train = ww.speech_files("train", False)
    tudo = val + test + train
    assert not [f for f in tudo if "/fleurs/dev/" in f]  # áudio de dev do FLEURS não entra
    assert not [f for f in tudo if os.path.basename(f) in ("dev_0.wav", "test_0.wav", "r1_f0.wav")]
    assert [f for f in test if "/fleurs/test/" in f]  # o teste do FLEURS entra (menos o filtrado)
    assert [f for f in train if "/mls/" in f and "/train/" in f]


def test_palavra_em_nfc_e_nfd_sao_filtradas_nas_quatro_combinacoes(monkeypatch, tmp_path):
    # O mesmo acento vem composto (NFC, "ã" = U+00E3) ou decomposto (NFD, "a" + U+0303), no JSON
    # da palavra e no transcrito. As quatro combinações têm que filtrar o áudio, no MLS e no
    # FLEURS: normalizar só um dos lados deixava passar a palavra em NFD.
    formas = {"nfc": unicodedata.normalize("NFC", "pão"), "nfd": unicodedata.normalize("NFD", "pão")}
    assert formas["nfc"] != formas["nfd"]  # a palavra tem acento; sem isso o teste não prova nada
    for i, (da_palavra, do_texto) in enumerate((a, b) for a in formas for b in formas):
        base = str(tmp_path / f"c{i}")
        monkeypatch.setattr(ww, "SPOKEN", formas[da_palavra])
        _tree(base, readers=8)
        mls = os.path.join(base, "data", "mls", "mls")
        with open(os.path.join(mls, "dev", "transcripts.txt"), "w", encoding="utf-8") as f:
            f.write("dev_0\tuma frase com " + formas[do_texto] + " no meio\n")
            f.write("dev_1\ttexto comum\n")
        with open(os.path.join(mls, "test", "transcripts.txt"), "w", encoding="utf-8") as f:
            f.write("test_0\toutra frase com " + formas[do_texto].upper() + " no meio\n")  # caixa alta
            f.write("test_1\ttexto comum\n")
        _tsv(os.path.join(base, "data", "fleurs", "test.tsv"),
             [("0", "test_0.wav", "e ainda " + formas[do_texto]), ("1", "test_1.wav", "frase comum")])
        with _Root(base, _fake_seconds):
            val = ww.speech_files("val", False)
            test = ww.speech_files("test", False)
        usados = {os.path.basename(f) for f in val + test}
        caso = (da_palavra, do_texto)
        assert "dev_0.wav" not in usados and "test_0.wav" not in usados, caso  # MLS e FLEURS fora
        assert {"dev_1.wav", "test_1.wav"} <= usados, caso  # o controle: sem a palavra, entra


def test_frase_tts_com_a_palavra_em_nfc_e_nfd_fica_fora_nos_tres_papeis(monkeypatch, tmp_path):
    # As frases comuns do TTS também são negativos sujeitos ao filtro da palavra (protocolo). A
    # palavra e a frase em formas Unicode opostas têm que sair em train, val e test; uma frase
    # sem a palavra continua elegível. Comparar o texto cru deixava passar o par NFC/NFD.
    formas = {"nfc": unicodedata.normalize("NFC", "pão"), "nfd": unicodedata.normalize("NFD", "pão")}
    assert formas["nfc"] != formas["nfd"]
    for i, (da_palavra, da_frase) in enumerate((a, b) for a in formas for b in formas):
        base = str(tmp_path / f"c{i}")
        monkeypatch.setattr(ww, "SPOKEN", formas[da_palavra])
        for papel, sub in (("train", "train"), ("val", "dev"), ("test", "test")):
            _tsv(os.path.join(base, "data", "fleurs", f"{sub}.tsv"),
                 [("0", f"{sub}_0.wav", f"uma frase longa com {formas[da_frase]} no meio"),
                  ("1", f"{sub}_1.wav", f"uma frase longa sem a palavra em {sub}")])
        with _Root(base):
            for papel in ("train", "val", "test"):
                sub = {"train": "train", "val": "dev", "test": "test"}[papel]
                frases = [f.strip() for f in ww.sentences(papel)]  # a última coluna traz o fim de linha
                caso = (papel, da_palavra, da_frase)
                assert frases == [f"uma frase longa sem a palavra em {sub}"], caso


def test_layout_v1_do_mls_recupera_os_transcritos_do_arquivo(tmp_path):
    # A v1 extraía só o áudio do MLS, então a árvore pode ter `audio/` e nenhum
    # `transcripts.txt`. `data` recupera os transcritos do próprio .tar.gz antes de montar o
    # split; sem isso o áudio do MLS ficava elegível e sem transcrito.
    base = str(tmp_path)
    _tree(base, readers=8, mls_transcripts=False)
    baixados = []

    def urlopen_falso(url, timeout=None):
        baixados.append(url)
        return _tar_gz({
            "mls/dev/transcripts.txt": "dev_0\ttexto comum do dev\n",
            "mls/test/transcripts.txt": "test_0\ttexto comum do teste\n",
            "mls/train/transcripts.txt": "r1_f0\ttexto comum do treino\n",
        })
    with _Root(base, _fake_seconds):
        ww.ensure_mls_transcripts(urlopen=urlopen_falso)
    assert baixados == [ww.URLS["mls"]]
    for sub in ("dev", "test", "train"):
        fn = os.path.join(base, "data", "mls", "mls", sub, "transcripts.txt")
        assert os.path.exists(fn), sub
    # O split passa a ver o áudio: com transcrito, o arquivo entra.
    with _Root(base, _fake_seconds):
        assert ww._mls_files("dev") and ww._mls_files("test") and ww._mls_files("train")


def test_layout_v1_do_mls_sem_transcrito_recuperavel_bloqueia(tmp_path):
    # Se os transcritos não puderem ser recuperados, o áudio fica sem transcrito: `data`
    # para com BLOQUEIO antes de qualquer `gen`, em vez de montar um split às cegas.
    base = str(tmp_path)
    _tree(base, readers=8, mls_transcripts=False)

    def urlopen_falso(url, timeout=None):
        raise OSError("sem rede")
    with _Root(base, _fake_seconds):
        try:
            ww.ensure_mls_transcripts(urlopen=urlopen_falso)
        except SystemExit as e:
            assert "BLOQUEIO" in str(e)
        else:
            raise AssertionError("seguiu sem os transcritos do MLS")


def _tar_gz_de_bytes(membros):
    """Como `_tar_gz`, mas devolve os bytes (para cortar o arquivo no meio)."""
    return _tar_gz(membros).getvalue()


def _transcritos_grandes():
    # Texto que não comprime: o corte do arquivo cai dentro de um membro.
    rng = np.random.default_rng(3)
    return {f"mls/{sub}/transcripts.txt": "".join(f"{sub}_{i}\t{rng.random()}\n" for i in range(4000))
            for sub in ("dev", "test", "train")}


def _mls_urlopen(dados, erro=None):
    def falso(url, timeout=None):
        return _Resposta(dados, erro)
    return falso


class _Resposta(io.BytesIO):
    """O corpo de um download: acaba no meio (EOF do gzip) ou levanta `erro` ao ler."""

    def __init__(self, dados, erro=None):
        super().__init__(dados)
        self.erro = erro

    def read(self, *a):
        b = super().read(*a)
        if not b and self.erro:
            raise self.erro
        return b


def test_download_cortado_nao_instala_transcrito_vazio_nem_o_conta(tmp_path):
    # O arquivo acaba dentro do membro do split `test`. O arquivo de destino era aberto antes
    # da leitura: sobrava um `transcripts.txt` vazio, que a conferência seguinte aceitava.
    base = str(tmp_path)
    _tree(base, readers=8, mls_transcripts=False)
    dados = _tar_gz_de_bytes(_transcritos_grandes())
    corte = dados[: len(dados) * 55 // 100]
    mls = os.path.join(base, "data", "mls", "mls")
    with _Root(base, _fake_seconds):
        with pytest.raises(SystemExit) as e:
            ww.ensure_mls_transcripts(urlopen=_mls_urlopen(corte))
        assert "BLOQUEIO" in str(e.value)
        for sub in ("dev", "test", "train"):  # o que não chegou inteiro não fica no disco
            fn = os.path.join(mls, sub, "transcripts.txt")
            assert not os.path.exists(fn) or os.path.getsize(fn) > 0, sub
        assert not [n for _, _, ns in os.walk(mls) for n in ns if ".tmp" in n]  # nem temporário
        # A conferência seguinte, sem rede, continua dizendo que falta transcrito.
        with pytest.raises(SystemExit):
            ww.ensure_mls_transcripts(urlopen=_mls_urlopen(b"", OSError("sem rede")))


def test_download_que_falha_na_leitura_para_com_bloqueio(tmp_path):
    base = str(tmp_path)
    _tree(base, readers=8, mls_transcripts=False)
    dados = _tar_gz_de_bytes(_transcritos_grandes())
    with _Root(base, _fake_seconds):
        for erro in (EOFError("fim do gzip"), OSError("conexão caiu")):
            with pytest.raises(SystemExit) as e:
                ww.ensure_mls_transcripts(urlopen=_mls_urlopen(dados[:2000], erro))
            assert "BLOQUEIO" in str(e.value)
    assert not glob_transcritos(base)


def test_transcrito_vazio_no_arquivo_nao_serve_e_nao_conta(tmp_path):
    # Um `transcripts.txt` vazio (resto de um download cortado) não é transcrito: o split
    # continua sem ele, o áudio fica fora e a recuperação tenta de novo.
    base = str(tmp_path)
    _tree(base, readers=8)
    for sub in ("dev", "test", "train"):
        open(os.path.join(base, "data", "mls", "mls", sub, "transcripts.txt"), "w").close()
    novos = _transcritos_grandes()
    with _Root(base, _fake_seconds):
        assert ww._mls_files("dev") == []
        assert sorted(ww._mls_texts_missing()) == ["dev", "test", "train"]
        achados = ww.ensure_mls_transcripts(urlopen=_mls_urlopen(_tar_gz_de_bytes(novos)))
        assert sorted(achados) == ["dev", "test", "train"]
        assert ww._mls_texts_missing() == []


def test_membro_sem_conteudo_no_arquivo_nao_e_recuperado(tmp_path):
    base = str(tmp_path)
    _tree(base, readers=8, mls_transcripts=False)
    vazio = {f"mls/{sub}/transcripts.txt": "" for sub in ("dev", "test", "train")}
    with _Root(base, _fake_seconds):
        with pytest.raises(SystemExit) as e:
            ww.ensure_mls_transcripts(urlopen=_mls_urlopen(_tar_gz_de_bytes(vazio)))
    assert "BLOQUEIO" in str(e.value)
    assert not glob_transcritos(base)


def glob_transcritos(base):
    return [os.path.join(b, n) for b, _, ns in os.walk(os.path.join(base, "data", "mls"))
            for n in ns if n.startswith("transcripts")]


def test_audio_de_mls_sem_transcrito_nao_entra(tmp_path):
    # Sem transcrito não há como saber se o áudio tem a palavra: fica fora de todo split,
    # mesmo que alguém apague os transcritos depois da extração.
    base = str(tmp_path)
    _tree(base, readers=8)
    for sub in ("dev", "test", "train"):
        os.remove(os.path.join(base, "data", "mls", "mls", sub, "transcripts.txt"))
    with _Root(base, _fake_seconds):
        assert ww._mls_files("dev") == []
        assert ww._mls_files("test") == []
        assert ww._mls_files("train") == []


def test_piso_nao_conta_a_duracao_de_arquivo_filtrado(tmp_path):
    # O piso vale para o áudio que entra. Os 24 arquivos de MLS dev somam 12 h e todos têm a
    # palavra, então saem no filtro; com o MUSAN dev (2 h), faltam 10 h, que vêm de 5 leitores
    # de 2 h. Contando os arquivos filtrados, o dev já nasceria com 14 h e nenhum leitor seria
    # chamado; o que de fato entra em `speech_files("val")` ficaria 10 h abaixo do piso.
    base = str(tmp_path)
    _tree(base, readers=30, files_per_reader=2, dev_files=24, test_files=2,
          word_in={f"dev_{i}" for i in range(24)})
    with _Root(base, _fake_seconds):
        sp = ww.build_split(False)
        reais = ww.files_hours(ww.speech_files("val", False))
    assert sp["val"]["hours"] >= 12.0 and reais >= 12.0
    assert len(sp["val"]["readers"]) == 5


# ---------------------------------------------------------------- stream
def test_clipe_longo_para_a_construcao_com_o_nome(monkeypatch, tmp_path):
    base = str(tmp_path)
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    longo = np.zeros(8 * ww.SR, np.int16)
    np.savez(os.path.join(base, "work", "clips_pos_val.npz"),
             audio=longo, offs=np.array([0, len(longo)]), who=np.array(["voz:longa"]),
             text=np.array(["jabuti comprido"]))
    for kind in ("neg", "sent"):
        np.savez(os.path.join(base, "work", f"clips_{kind}_val.npz"),
                 audio=np.zeros(100, np.int16), offs=np.array([0, 100]),
                 who=np.array(["voz:x"]), text=np.array([f"{kind} curto"]))
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "speech_files", lambda role, small: ["a.wav", "b.wav", "c.wav"])
    monkeypatch.setattr(ww, "read", lambda f: np.zeros(4800, np.float32))
    with pytest.raises(SystemExit) as e:
        ww.build_stream_ex("val", False, np.random.default_rng(1))
    assert "jabuti comprido" in str(e.value)


def test_shards_nao_passam_do_tamanho(tmp_path):
    # Os tetos de verdade, sem alocar 8,5 h de áudio: só o corte é exercitado com um teto pequeno.
    assert ww.stream_shard_seconds(False) == int(8.5 * 3600 * ww.SR)
    assert ww.stream_shard_seconds(True) == int(0.1 * 3600 * ww.SR)
    x = np.arange(3330, dtype=np.int16)
    partes = ww.audio_shards(x, 1000)
    assert len(partes) >= 3
    assert all(len(p) <= 1000 for p in partes)
    assert np.array_equal(np.concatenate(partes), x)


# ---------------------------------------------------------------- fronteiras
DT = ww.FRAME / ww.SR


def _blocos(notas):
    sc = np.array(notas, np.float32)
    return sc, (np.arange(len(sc)) + 1) * DT


def _junta(partes):
    """Junta séries locais de shard numa única série em tempo do stream inteiro."""
    sc = np.concatenate([p[0] for p in partes])
    t, off = [], 0.0
    for s, tt in partes:
        t.append(tt + off)
        off += len(s) * DT
    t = np.concatenate(t)
    assert np.all(np.diff(t) > 0)
    return sc, t


def test_paciencia_atravessa_a_fronteira_do_shard():
    # Dois blocos seguidos acima do limiar, um no fim de um shard e outro no começo do
    # seguinte: a série inteira fecha paciência 2. Cada shard medido sem o outro, não.
    a = _blocos([0, 0, 1])
    b = _blocos([1, 0, 0])
    inteiro = _junta([a, b])
    assert len(ww.triggers(*inteiro, 0.5, patience=2)) == 1
    assert len(ww.triggers(*a, 0.5, patience=2)) == 0
    assert len(ww.triggers(*b, 0.5, patience=2)) == 0
    horas = len(inteiro[0]) * DT / 3600
    r = ww.score_stream(*inteiro, [], horas, 0.5, patience=2)
    assert r["fa_real_speech"] == 1 and np.isclose(r["listen_h"], horas)


def test_refratario_atravessa_a_fronteira_do_shard():
    # Disparo no último segundo de um shard e bloco acima no primeiro bloco do seguinte:
    # no stream juntado o segundo é engolido pelo 1 s surdo; separados, os dois disparam.
    a = _blocos([1] + [0] * 11)  # t = 0,08 s
    b = _blocos([1] + [0] * 11)  # t = 0,08 s no stream todo, 0,96 s depois
    inteiro = _junta([a, b])
    assert len(ww.triggers(*inteiro, 0.5)) == 1
    assert len(ww.triggers(*a, 0.5)) == 1
    assert len(ww.triggers(*b, 0.5)) == 1
    horas = len(inteiro[0]) * DT / 3600
    assert ww.score_stream(*inteiro, [], horas, 0.5)["fa_real_speech"] == 1


def test_paciencia_4_fecha_no_bloco_seguinte_ao_shard():
    # Quatro blocos seguidos acima do limiar, o último no começo do shard seguinte: só a
    # série inteira fecha paciência 4. Cada shard medido sem o outro fica abaixo de 4.
    a = _blocos([0, 1, 1, 1])
    b = _blocos([1, 0, 0, 0])
    inteiro = _junta([a, b])
    disparos = ww.triggers(*inteiro, 0.5, patience=4)
    assert len(disparos) == 1 and np.isclose(disparos[0], 5 * DT)  # o 4º bloco seguido
    assert len(ww.triggers(*a, 0.5, patience=4)) == 0
    assert len(ww.triggers(*b, 0.5, patience=4)) == 0
    horas = len(inteiro[0]) * DT / 3600
    assert ww.score_stream(*inteiro, [], horas, 0.5, patience=4)["fa_real_speech"] == 1


# ---------------------------------------------------------------- igualdade das passadas
def _fake_embed(seg):
    """Depende do conteúdo (e, portanto, de onde o lote começa): 1 quadro por 16.000 amostras."""
    n = max(1, len(seg) // 16000)
    base = float(int(seg[0]) % 1000)
    return np.stack([np.full(96, base + j, np.float32) for j in range(n)])


def _fake_scorer(x):
    """Nota por bloco de 80 ms, deslocada pelo primeiro valor do lote."""
    n = len(x) // ww.FRAME
    return (np.arange(n, dtype=np.float32) + float(int(x[0]) % 1000)) / 1000.0


def _shards_de(x, max_n, base):
    """Grava os shards de áudio e devolve a lista que as passadas leem."""
    shards, off = [], 0
    for i, p in enumerate(ww.audio_shards(x, max_n)):
        fn = os.path.join(base, f"s{i}.npz")
        np.savez(fn, x=p, offset=off)
        shards.append({"path": fn, "n": len(p), "offset": off})
        off += len(p)
    return shards


def test_passadas_por_shard_iguais_as_do_audio_juntado(tmp_path):
    base = str(tmp_path)
    n = int(1852 * ww.SR)  # > 1.800 s, para o lote do Model virar na metade
    x = ((np.arange(n, dtype=np.int64) % 30000) - 15000).astype(np.int16)
    shards = _shards_de(x, int(360 * ww.SR), base)  # shards de 360 s (small)
    assert len(shards) >= 6

    emb_ref, t_ref = ww.stream_embeddings(None, x, workers=1, embed=_fake_embed)
    emb_sh, t_sh = ww.stream_embeddings_shards(shards, workers=1, embed=_fake_embed)
    assert np.array_equal(emb_ref, emb_sh)
    assert np.array_equal(t_ref, t_sh)

    sc_ref, mt_ref = ww.model_scores_par(x, "x", workers=1, scorer=_fake_scorer)
    sc_sh, mt_sh = ww.model_scores_shards(shards, "x", workers=1, scorer=_fake_scorer)
    assert np.array_equal(sc_ref, sc_sh)
    assert np.array_equal(mt_ref, mt_sh)


def test_leituras_de_um_lote_cruzam_o_shard_sem_prefixo(tmp_path):
    # O lote que começa antes de uma fronteira lê o fim de um shard e o começo do outro,
    # exatamente como leria o áudio inteiro; nenhum shard guarda prefixo.
    base = str(tmp_path)
    x = np.arange(10000, dtype=np.int16)
    shards = _shards_de(x, 4000, base)
    assert np.array_equal(ww.read_span(shards, 3500, 4500), x[3500:4500])
    assert np.array_equal(ww.read_span(shards, 0, 10000), x)


# Notas na fronteira entre o shard 0 e o 1 (os shards têm 20 s, o bloco que acaba em 20,00 s é o
# último do shard 0). Um par de blocos altos seguidos cruza a fronteira; os picos isolados só
# existem para a paciência 1 não ser o melhor ponto da validação.
PAR = (20.0, 20.08)
ISOLADOS = (5.04, 10.0, 30.0, 40.0)


def _batch_com(altos, valor=0.9):
    """`batch_scores` falso: nota `valor` nos blocos cujo tempo está em `altos`, zero no resto."""
    def batch(net, emb, times):
        tt = times[15:]
        sc = np.zeros(len(tt), np.float32)
        for t in altos:
            sc[np.isclose(tt, t)] = valor
        return sc, tt
    return batch


def _publica_validacao_com_a_palavra(monkeypatch, base):
    # Uma fala da palavra em volta da fronteira; o resto é fala real sem evento.
    _publica(monkeypatch, base, "val", np.zeros(50 * ww.SR, np.int16),
             events=[("pos", 19.0, 21.0, "voz")], texts=["jabuti"])


def test_paciencia_chega_as_curvas_com_o_cache_publicado(monkeypatch, tmp_path):
    # `curves` repassa cada paciência ao placar. O par de blocos altos cruza a fronteira de
    # shard do cache de verdade: só a paciência 2 o fecha, e só ela acerta a palavra. Zerar a
    # paciência no caminho das curvas faria a 3 e a 4 acertarem também.
    base = str(tmp_path)
    _publica_validacao_com_a_palavra(monkeypatch, base)
    monkeypatch.setattr(ww, "batch_scores", _batch_com(PAR + ISOLADOS))
    cv = ww.curves(None, ww.load_stream("val"))
    por = {(r["patience"], r["thr"]): r for r in cv}
    assert por[(2, 0.5)]["recall"] == 1.0 and por[(2, 0.5)]["fa_per_h"] == 0.0
    assert por[(3, 0.5)]["recall"] == 0.0 and por[(4, 0.5)]["recall"] == 0.0
    assert por[(1, 0.5)]["fa_per_h"] > 0  # os picos isolados disparam com a paciência 1
    assert {r["patience"] for r in cv} == set(ww.PATIENCES)


def _torch_falso():
    """Um `torch` de mentira: o `cmd_eval` só usa `torch.load` e o `no_grad` do `batch_scores`."""
    import types
    t = types.ModuleType("torch")
    t.load = lambda fn: {}
    t.no_grad = lambda: __import__("contextlib").nullcontext()
    return t


class _NetFalsa:
    def load_state_dict(self, sd):
        pass

    def eval(self):
        pass


SHARD_S = 20  # shards de 20 s nos testes de avaliação: o stream de 50 s fica em 3 shards


def _publica(monkeypatch, base, split, x, events=(), texts=(), sources=(), shard_s=SHARD_S, emb=None):
    """Publica um stream pelo `write_stream_shards` de verdade; só o embedding é falso."""
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "stream_shard_seconds", lambda small: shard_s * ww.SR)
    monkeypatch.setattr(ww, "stream_embeddings_shards", emb or _emb_ok)
    return ww.write_stream_shards(split, x, list(events), list(texts), list(sources), True)


def _publica_v1(base, split, x, events=()):
    """O cache v1: um arquivo só, `stream_<split>.npz`, sem manifesto."""
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    n = max(1, len(x) // ww.FRAME)
    np.savez(os.path.join(base, "work", f"stream_{split}.npz"), x=x, offset=0,
             events=json.dumps(list(events)), texts=json.dumps([]), hours=len(x) / ww.SR / 3600,
             emb=np.zeros((n, 96), np.float32), times=(np.arange(n) + 1) * ww.FRAME / ww.SR)


def _modelos_falsos(monkeypatch, base, scorer, batch=None):
    """Só os modelos são falsos: o torch, a cabeça, a nota em lote e o `openwakeword.Model`.

    O resto de `cmd_eval` é o de verdade (`streams`, `curves`, `pick`, as passadas por shard,
    `score_stream` e o relatório). O `scorer` entra no lugar do `Model` e força o caminho
    sequencial: um processo `spawn` não enxerga nenhum patch.
    """
    os.makedirs(os.path.join(base, "out"), exist_ok=True)
    for nome in ("head.pt", f"{ww.NAME}.onnx"):  # o relatório guarda o sha256 dos dois
        with open(os.path.join(base, "out", nome), "wb") as f:
            f.write(nome.encode())
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setitem(sys.modules, "torch", _torch_falso())
    monkeypatch.setattr(ww, "build_head", lambda: _NetFalsa())
    monkeypatch.setattr(ww, "batch_scores", batch or (
        lambda net, emb, times: (np.zeros(len(times) - 15, np.float32), times[15:])))
    real_shards, real_par = ww.model_scores_shards, ww.model_scores_par
    monkeypatch.setattr(ww, "model_scores_shards",
                        lambda shards, onnx, **kw: real_shards(shards, onnx, workers=1, scorer=scorer))
    monkeypatch.setattr(ww, "model_scores_par",
                        lambda x, onnx, **kw: real_par(x, onnx, workers=1, scorer=scorer))


def _relatorio(base):
    with open(os.path.join(base, "out", "report.json"), encoding="utf-8") as f:
        return json.load(f)


def _zeros_scorer(x):
    return np.zeros(len(x) // ww.FRAME, np.float32)


def test_cmd_eval_le_o_cache_v2_publicado(monkeypatch, tmp_path):
    # `cmd_eval` entrega à passada do Model os registros dos shards (caminho, tamanho,
    # deslocamento), não a lista de caminhos que `load_stream` devolve.
    base = str(tmp_path)
    x = np.zeros(50 * ww.SR, np.int16)
    for split in ("val", "test"):
        _publica(monkeypatch, base, split, x)
    _modelos_falsos(monkeypatch, base, _zeros_scorer)
    ww.cmd_eval(False)
    rel = _relatorio(base)
    assert len(rel["shards_sha256"]["test"]) == 3  # 50 s em shards de 20 s
    assert np.isclose(rel["test_streaming_official"]["hours"], 50 / 3600)
    assert rel["test_streaming_official"]["fa_real_speech"] == 0


def test_cmd_eval_le_o_cache_v1_de_um_arquivo(monkeypatch, tmp_path):
    base = str(tmp_path)
    x = np.zeros(50 * ww.SR, np.int16)
    for split in ("val", "test"):
        _publica_v1(base, split, x)
    _modelos_falsos(monkeypatch, base, _zeros_scorer)
    ww.cmd_eval(False)
    rel = _relatorio(base)
    assert rel["shards_sha256"] == {"val": {}, "test": {}}  # v1 não tem shards numerados
    assert np.isclose(rel["test_streaming_official"]["hours"], 50 / 3600)


def test_avaliacao_usa_a_paciencia_escolhida_na_validacao(monkeypatch, tmp_path):
    # `cmd_eval` guarda a paciência da validação e a repassa ao placar do streaming oficial.
    base = str(tmp_path)
    x = np.zeros(50 * ww.SR, np.int16)
    for split in ("val", "test"):
        _publica(monkeypatch, base, split, x)
    _modelos_falsos(monkeypatch, base, _zeros_scorer)
    real = ww.score_stream
    ponto = real(np.zeros(5, np.float32), np.arange(5) * DT, [], 1.0, 0.8, patience=3)
    usadas = []

    def espiao(sc, times, events, dur_h, thr, tol=1.0, patience=1, sources=None):
        usadas.append((thr, patience))
        return real(sc, times, events, dur_h, thr, tol=tol, patience=patience, sources=sources)
    monkeypatch.setattr(ww, "curves", lambda net, st: [ponto])  # só o placar oficial passa pelo espião
    monkeypatch.setattr(ww, "score_stream", espiao)
    ww.cmd_eval(False)
    assert _relatorio(base)["patience_from_val"] == 3
    assert usadas == [(0.8, 3)], usadas  # o streaming oficial recebeu a paciência da validação


def _scorer_marcador(x):
    """Nota 1 nos blocos de 80 ms cujo primeiro valor é 7 (o marcador que o teste planta)."""
    n = len(x) // ww.FRAME
    return (x[: n * ww.FRAME].reshape(n, ww.FRAME)[:, 0] == 7).astype(np.float32)


def _teste_com_marcadores(*blocos):
    x = np.zeros(50 * ww.SR, np.int16)
    for b in blocos:
        x[b * ww.FRAME] = 7
    return x


def test_cmd_eval_cruza_a_fronteira_do_shard_com_a_paciencia_da_validacao(monkeypatch, tmp_path):
    # Dois blocos altos seguidos, um em cada lado da fronteira dos shards do cache de teste. A
    # validação (cache de verdade, mesmo cruzamento) escolhe a paciência 2, e o `cmd_eval` real
    # mede o teste como um stream só: um disparo. Medir cada shard sem o outro daria zero.
    base = str(tmp_path)
    _publica_validacao_com_a_palavra(monkeypatch, base)
    _publica(monkeypatch, base, "test", _teste_com_marcadores(249, 250))
    _modelos_falsos(monkeypatch, base, _scorer_marcador, batch=_batch_com(PAR + ISOLADOS))
    ww.cmd_eval(False)
    rel = _relatorio(base)
    assert rel["patience_from_val"] == 2 and rel["val_at_pick"]["recall"] == 1.0
    oficial = rel["test_streaming_official"]
    assert oficial["patience"] == 2 and oficial["fa_real_speech"] == 1, oficial


def test_cmd_eval_o_refratario_cruza_a_fronteira_do_shard(monkeypatch, tmp_path):
    # Um disparo no último segundo do shard 0 (19,28 s) e um bloco alto no primeiro segundo do 1
    # (20,08 s, 0,8 s depois): no stream inteiro o segundo cai no 1 s surdo, e só um conta.
    base = str(tmp_path)
    _publica(monkeypatch, base, "val", np.zeros(50 * ww.SR, np.int16))
    _publica(monkeypatch, base, "test", _teste_com_marcadores(240, 250))
    _modelos_falsos(monkeypatch, base, _scorer_marcador)
    monkeypatch.setattr(ww, "pick", lambda cv: next(r for r in cv if r["patience"] == 1 and r["thr"] == 0.5))
    ww.cmd_eval(False)
    assert _relatorio(base)["test_streaming_official"]["fa_real_speech"] == 1


# ---------------------------------------------------------------- placar por fonte
def test_fa_por_fonte_soma_alarmes_e_horas_de_escuta():
    n = int(3600 / (ww.FRAME / ww.SR))
    t = (np.arange(n) + 1) * ww.FRAME / ww.SR
    sc = np.zeros(n, np.float32)
    eventos = [("pos", 100.0, 101.0, "voz_a"), ("neg", 200.0, 201.0, "voz_a"),
               ("sent", 3000.0, 3003.0, "voz_a")]
    for seg in (100.5, 500.0, 2500.0, 3001.0):
        sc[int(seg / (ww.FRAME / ww.SR))] = 1.0
    # As fontes cobrem o stream inteiro, sem sobreposição: o trecho da frase comum é "tts".
    fontes = [(0.0, 1800.0, "mls"), (1800.0, 3000.0, "musan"), (3000.0, 3003.0, "tts"),
              (3003.0, 3600.0, "musan")]
    r = ww.score_stream(sc, t, eventos, 1.0, 0.5, sources=fontes)
    assert set(r["fa_by_source"]) == {"mls", "musan", "tts"}
    soma = sum(v["alarms"] for v in r["fa_by_source"].values())
    assert soma == r["fa_real_speech"] + r["fa_tts_sentences"]
    assert np.isclose(sum(v["listen_h"] for v in r["fa_by_source"].values()), r["listen_h"])
    assert r["fa_by_source"]["mls"]["alarms"] == 1
    assert r["fa_by_source"]["musan"]["alarms"] == 1
    assert r["fa_by_source"]["tts"]["alarms"] == 1
    for v in r["fa_by_source"].values():
        assert set(v) == {"alarms", "listen_h", "fa_per_h", "lo", "hi"}


# ---------------------------------------------------------------- feats por fonte
def test_divisao_do_tempo_da_fala_por_fonte():
    # Os totais já vêm somados por fonte: a contagem de arquivos é a deles, e as partes
    # fecham o tempo de parede.
    totais = {"fleurs": {"files": 3, "seconds": 10.0}, "mls": {"files": 2, "seconds": 30.0},
              "libri": {"files": 7, "seconds": 60.0}}
    out = ww.source_time_split(totais, 100.0)
    assert {k: v["files"] for k, v in out.items()} == {"fleurs": 3, "mls": 2, "libri": 7}
    assert {k: v["seconds"] for k, v in out.items()} == {"fleurs": 10.0, "mls": 30.0, "libri": 60.0}
    assert np.isclose(sum(v["part_s"] for v in out.values()), 100.0)
    assert np.isclose(out["fleurs"]["part_s"], 10.0) and np.isclose(out["libri"]["part_s"], 60.0)


def test_windows_job_devolve_o_tempo_de_cada_fonte(monkeypatch, tmp_path):
    # O tempo de processamento é medido dentro do job, por fonte, e volta junto com as features.
    fake = _FakeFeatures()
    itens = [("fonte_a", np.ones(2 * ww.SR, np.int16) * 1),
             ("fonte_a", np.ones(1 * ww.SR, np.int16) * 1),
             ("fonte_b", np.ones(3 * ww.SR, np.int16) * 1)]
    monkeypatch.setattr(ww, "_features_for_job", lambda: fake)
    feats, secs = ww._windows_job_com_tempos((itens, 0, 4, 0))
    assert len(feats) > 0
    assert secs["fonte_a"]["files"] == 2 and secs["fonte_b"]["files"] == 1
    assert secs["fonte_a"]["seconds"] > 0 and secs["fonte_b"]["seconds"] > 0


def test_tempo_da_fonte_segue_o_processamento_e_nao_a_duracao(monkeypatch, tmp_path):
    # A fonte A tem mais áudio (6 s, um arquivo) que B (4 s, dois arquivos de 2 s), então pela
    # duração A ficaria com a maior parte do tempo. O job fake gasta um valor fixo por chamada
    # ao ONNX, e B faz duas chamadas: a parte do tempo de parede acompanha o processamento.
    itens = [("fonte_a", np.ones(6 * ww.SR, np.int16)),
             ("fonte_b", np.ones(2 * ww.SR, np.int16)),
             ("fonte_b", np.ones(2 * ww.SR, np.int16))]
    monkeypatch.setattr(ww, "_features_for_job", lambda: _FakeFeatures())
    _, secs = ww._windows_job_com_tempos((itens, 0, 4, 0))
    assert secs["fonte_a"]["files"] == 1 and secs["fonte_b"]["files"] == 2
    assert secs["fonte_b"]["seconds"] > secs["fonte_a"]["seconds"]  # medido, não a duração
    split = ww.source_time_split(secs, 9.0)
    assert split["fonte_b"]["part_s"] > split["fonte_a"]["part_s"]
    assert split["fonte_b"]["files"] == 2


class _FakeFeatures:
    """Um `features()` falso: cobra um custo fixo de relógio por chamada."""

    CUSTO = 0.02  # segundos de relógio por chamada

    def _get_embeddings(self, seg):
        import time as _t
        n = max(1, len(seg) // ww.FRAME)
        _t.sleep(self.CUSTO)
        return np.zeros((n, 96), np.float32)


def test_cmd_feats_divide_o_tempo_pelo_processamento_medido(monkeypatch, tmp_path):
    # `cmd_feats` recebe os totais medidos dos jobs e reparte o tempo de parede por eles. A
    # fonte "mls" tem metade do áudio de "fleurs" (1 arquivo contra 2), mas custa 3x mais: a
    # repartição segue o custo, não a duração, e o log traz o total de arquivos de cada fonte.
    import types
    base = str(tmp_path)
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    falas = ["data/fleurs/train/a.wav", "data/fleurs/train/b.wav", "data/mls/train/c.wav"]
    saida = []
    relogio = iter(range(0, 1000, 8))  # cada leitura do relógio avança 8 s: a passada dura 8 s
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "speech_files", lambda role, small: list(falas))
    monkeypatch.setattr(ww, "source_of_path", lambda f: "fleurs" if "/fleurs/" in f else "mls")
    monkeypatch.setattr(ww, "file_seconds", lambda f: 7200.0 if "/fleurs/" in f else 3600.0)
    monkeypatch.setattr(ww, "time", types.SimpleNamespace(time=lambda: float(next(relogio)),
                                                          strftime=lambda *a: "00:00:00"))

    def fake_parallel(items, **kw):
        # 2 s por arquivo de fleurs (2 arquivos = 4 s); 12 s pelo de mls.
        secs = {"fleurs": {"files": 0, "seconds": 0.0}, "mls": {"files": 0, "seconds": 0.0}}
        for src, _ in items:
            secs[src]["files"] += 1
            secs[src]["seconds"] += 2.0 if src == "fleurs" else 12.0
        return np.zeros((4, 16, 96), np.float16), secs

    monkeypatch.setattr(ww, "parallel_windows", fake_parallel)
    monkeypatch.setattr(ww, "p", lambda *a: saida.append(" ".join(str(x) for x in a)))
    ww.cmd_feats(False, only=("speech",))
    assert "  fala fleurs: 2 arquivos, 4s de processamento, 2s da passada em 8s" in saida, saida
    assert "  fala mls: 1 arquivos, 12s de processamento, 6s da passada em 8s" in saida, saida


# ---------------------------------------------------------------- small
def test_small_completa_os_pisos_com_mais_leitores(tmp_path):
    base = str(tmp_path)
    _tree(base, readers=12, files_per_reader=6, musan_noise=20, music_license=False)
    with _Root(base, lambda fn: 60.0):  # todo arquivo "dura" 1 minuto
        sp = ww.build_split(True)
    assert sp["val"]["hours"] >= 0.4 and sp["test"]["hours"] >= 0.8
    assert len(sp["val"]["readers"]) > 2
    assert len(sp["test"]["readers"]) > 5


def test_shard_do_small_tem_0_1h_e_o_stream_de_dev_dois_shards(monkeypatch, tmp_path):
    cap = int(0.1 * 3600 * ww.SR)
    assert ww.stream_shard_seconds(True) == cap
    x = np.zeros(int(0.25 * 3600 * ww.SR), np.int16)
    assert len(ww.audio_shards(x, cap)) >= 2
    # O caminho real de gravação (small) também corta em >= 2 shards de 0,1 h.
    monkeypatch.setattr(ww, "ROOT", str(tmp_path))
    os.makedirs(os.path.join(str(tmp_path), "work"), exist_ok=True)
    monkeypatch.setattr(ww, "stream_embeddings_shards", _emb_ok)
    paths = ww.write_stream_shards("val", x, [], [], [], True)
    assert len(paths) >= 3
    assert all(len(np.load(p)["x"]) <= cap for p in paths)
    assert [int(np.load(p)["offset"]) for p in paths] == [0, cap, 2 * cap]


def test_fleurs_speakers_so_conta_quando_o_tsv_traz_a_coluna(tmp_path):
    base = str(tmp_path)
    _tree(base, readers=2)
    f = os.path.join(base, "data", "fleurs", "test.tsv")
    linhas = [["1", "a.wav", "texto", "x", "y", "1000", "f", "7"],
              ["2", "b.wav", "texto", "x", "y", "1000", "m", "7"],
              ["3", "c.wav", "texto", "x", "y", "1000", "f", "9"]]
    _tsv(f, linhas)
    with _Root(base, _fake_seconds):
        assert ww.fleurs_speakers("test") == 2
        assert ww.fleurs_speakers("dev") is None  # o tsv de 3 colunas não traz falante


# ---------------------------------------------------------------- export
def _sample_audio():
    rng = np.random.default_rng(0)
    return (rng.standard_normal(120 * ww.SR) * 1000).astype(np.int16)


def _sample_eventos(voz):
    ev = [("pos", float(t), float(t) + 1.0) for t in (5, 15, 25, 35, 45)]
    ev += [("neg", float(t), float(t) + 1.0) for t in (60, 70, 80, 90, 100)]
    return [e + (voz,) for e in ev] if voz else ev


def test_sample_le_o_shard_0_do_stream(monkeypatch, tmp_path):
    # Os dois formatos de cache: o v2 publicado por manifesto e o v1, de um arquivo só.
    x = _sample_audio()
    for formato in ("v1", "v2"):
        base = str(tmp_path / formato)
        if formato == "v2":
            _publica(monkeypatch, base, "test", x, events=_sample_eventos("voz"), texts=["t"] * 10,
                     shard_s=200)  # um shard só: o shard 0 é o stream
        else:
            _publica_v1(base, "test", x, events=_sample_eventos(None))
        monkeypatch.setattr(ww, "ROOT", base)
        dst = os.path.join(base, "check.wav")
        usadas = ex.sample(dst)
        assert len(usadas) >= 10, formato
        assert sf.info(dst).samplerate == 16000


def test_sample_nao_le_um_shard_sem_manifesto(monkeypatch, tmp_path):
    # Uma publicação interrompida deixa shards soltos. Sem o manifesto eles não são o stream, e
    # o `sample` não pode tomar o primeiro deles por shard 0; só o cache v1 (um arquivo) vale.
    base = str(tmp_path)
    work = os.path.join(base, "work")
    os.makedirs(work)
    for nome in ("stream_test_0.npz", "stream_test_0_abc_0.npz"):
        np.savez(os.path.join(work, nome), x=_sample_audio(), offset=0,
                 events=json.dumps(_sample_eventos("voz")), hours=1.0)
    monkeypatch.setattr(ww, "ROOT", base)
    with pytest.raises(FileNotFoundError):
        ww.stream_shard_path("test", 0)
    with pytest.raises(FileNotFoundError):
        ex.sample(os.path.join(base, "check.wav"))


def test_sample_do_smoke_le_o_fixture_inteiro(monkeypatch, tmp_path):
    # F-04: no smoke o shard tem 0,1 h, e o shard 0 do fixture pode ficar sem 5 parecidas com
    # a margem inteira. Aqui as 5 positivas caem no shard 0 e as 5 parecidas no shard 1.
    x = _sample_audio()
    for split in ("fixture", "test"):
        _publica(monkeypatch, str(tmp_path), split, x, events=_sample_eventos("voz"), texts=["t"] * 10,
                 shard_s=60)
    assert len(ww.stream_shard_files("fixture")) == 2
    dst = os.path.join(str(tmp_path), "check.wav")
    lidos, carrega = [], ww.load_stream
    monkeypatch.setattr(ww, "load_stream", lambda split, **kw: lidos.append(split) or carrega(split, **kw))
    usadas = ex.sample(dst, small=True)
    assert lidos == ["fixture"]  # o smoke nunca lê o teste
    assert sorted(u["kind"] for u in usadas) == ["neg"] * 5 + ["pos"] * 5
    # A execução completa segue com o shard 0 do teste e nada mais: ali faltam as parecidas.
    with pytest.raises(SystemExit, match="5 falas 'neg'"):
        ex.sample(dst)


# ---------------------------------------------------------------- docs
def test_third_party_tem_a_linha_do_musan():
    texto = open(os.path.join(RAIZ, "THIRD_PARTY.md"), encoding="utf-8").read()
    linha = [l for l in texto.splitlines() if "MUSAN" in l.upper()]
    assert linha, "sem a linha do MUSAN"
    l = linha[0].lower()
    assert "cc0" in l and "cc by" in l and "music" in l
    assert "noise" in l or "ruído" in l
    assert "not run" in l or "drop" in l or "count" in l


# ---------------------------------------------------------------- R1: a fatia de treino do MUSAN (T25)
def test_fatia_de_treino_do_musan_e_o_resto_do_sorteio_sem_arquivo_de_dev_nem_de_test(tmp_path):
    for musica in (False, True):  # sem música mantida o sorteio é só do ruído; com ela, da música e do ruído
        base = str(tmp_path / f"musica_{musica}")
        _tree(base, readers=30, music_license=musica, musan_noise=40)
        with _Root(base, _fake_seconds):
            sp = ww.build_split(False)
            treino = ww.musan_train_files(False)
            music, noise, _ = ww._musan_files()
            resto = ww._split_musan(music + noise, False)[2]
        fatias = {os.path.join(base, rel) for s in ("val", "test") for rel in sp[s]["musan"]}
        assert treino and fatias and not set(treino) & fatias
        assert treino == sorted(resto)  # o protocolo: o resto da ordem sorteada é a fatia de treino
        assert len(treino) + len(fatias) == 40 + 4 * musica
        assert bool(set(music) & set(treino)) == musica  # com música mantida, o treino tem música


def test_fatia_de_treino_do_musan_pede_o_split_e_no_small_fica_em_40(tmp_path):
    base = str(tmp_path)
    musan = _musan_tree(base, {}, ruido=50, musica=0)
    with _Root(base):
        with pytest.raises(SystemExit) as e:
            ww.musan_train_files(False)  # sem split.json, o MUSAN inteiro nunca vira treino
        assert "BLOQUEIO" in str(e.value)
        os.makedirs(os.path.join(base, "work"))
        rel = [os.path.relpath(os.path.join(musan, "noise", f"n{i}.wav"), base) for i in range(2)]
        with open(os.path.join(base, "work", "split.json"), "w", encoding="utf-8") as f:
            json.dump({"val": {"musan": rel[:1]}, "test": {"musan": rel[1:]}}, f)
        assert len(ww.musan_train_files(False)) == 48
        assert len(ww.musan_train_files(True)) == 40


def _feats_de_mentira(monkeypatch, base, fundos):
    """O `cmd_feats` de verdade com as extrações falsas; `fundos` anota a lista de fala do `Backgrounds`."""
    import types
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    monkeypatch.setattr(ww, "ROOT", base)
    monkeypatch.setattr(ww, "speech_files", lambda role, small: ["data/fleurs/train/a.wav"])
    monkeypatch.setattr(ww, "musan_train_files", lambda small: ["data/musan/musan/noise/n9.wav"])
    monkeypatch.setattr(ww, "parallel_windows",
                        lambda items, **kw: (np.zeros((len(items), 16, 96), np.float32), {}))
    monkeypatch.setattr(ww, "features", lambda ncpu=None: types.SimpleNamespace(
        embed_clips=lambda x, **kw: np.zeros((len(x), 16, 96), np.float32)))
    monkeypatch.setattr(ww, "Backgrounds", lambda files, rng, max_files=300: fundos.append(list(files)))
    monkeypatch.setattr(ww, "place", lambda *a, **k: np.zeros(ww.CLIP, np.float32))
    monkeypatch.setattr(ww, "colored_noise", lambda n, rng, alpha: np.zeros(n))
    monkeypatch.setattr(ww, "load_clips", lambda fn: ([np.zeros(10, np.float32)], None))


def test_feats_sem_ww_musan_train_e_o_da_r0_e_com_ela_o_fundo_nao_muda(monkeypatch, tmp_path):
    feitos, fundos = {}, {}
    for valor in ("", "1"):
        base = str(tmp_path / f"run{valor}")
        fundos[valor] = []
        _feats_de_mentira(monkeypatch, base, fundos[valor])
        monkeypatch.setenv("WW_MUSAN_TRAIN", valor)
        ww.cmd_feats(False)
        feitos[valor] = sorted(n for n in os.listdir(os.path.join(base, "work")) if n.startswith("feat_"))
    r0 = ["feat_neg.npy", "feat_noise.npy", "feat_pos.npy", "feat_sent.npy", "feat_speech.npy"]
    assert feitos[""] == r0 and feitos["1"] == sorted(r0 + ["feat_musan.npy"])
    assert np.load(os.path.join(str(tmp_path / "run1"), "work", "feat_musan.npy")).shape == (1, 16, 96)
    # o placed() tira o fundo da lista de fala da R0, com ou sem a fatia do MUSAN
    assert fundos[""] == fundos["1"] == [["data/fleurs/train/a.wav"]] * 2


R0_LOTE = {"neg": 256, "sent": 128, "speech": 576, "noise": 64}


def _lote(monkeypatch, base, linhas, **env):
    """As linhas por parte nas negativas de um lote, de arrays falsos em work/, como o `cmd_train` lê."""
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    monkeypatch.setattr(ww, "ROOT", base)
    for k, n in linhas.items():
        np.save(os.path.join(base, "work", f"feat_{k}.npy"), np.zeros((n, 16, 96), np.float16))
    for k in ("WW_MUSAN_TRAIN", "WW_MINE"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return ww.train_mix({k: len(np.load(ww.path("work", f"feat_{k}.npy"))) for k in ww.train_parts()})


def test_lote_da_r0_e_da_r1_tem_1024_negativas(monkeypatch, tmp_path):
    base = str(tmp_path)
    partes = {k: 5 for k in ("pos", "neg", "sent", "speech", "noise", "musan")}
    lote = _lote(monkeypatch, base, partes)  # o feat_musan existe, mas sem a variável fica fora
    assert lote == R0_LOTE and list(lote) == list(R0_LOTE)  # a ordem também: é a dos sorteios da R0
    lote = _lote(monkeypatch, base, partes, WW_MUSAN_TRAIN="1")
    assert lote == dict(R0_LOTE, speech=512, musan=64) and sum(lote.values()) == 1024
    assert _lote(monkeypatch, base, dict(partes, musan=0), WW_MUSAN_TRAIN="1") == R0_LOTE




# ---------------------------------------------------------------- o lote inicial do cmd_train (T25)
_PARTES_DO_LOTE = ("pos", "neg", "sent", "speech", "noise", "musan", "mined")


class _Fim(Exception):
    pass


def _lote_inicial(monkeypatch, base, **env):
    """O `cmd_train` de verdade, com um torch falso, até o lote inicial: [(parte, linhas sorteadas)].

    Cada feat_<parte>.npy tem como valor o índice da parte em _PARTES_DO_LOTE, e assim o lote diz de onde veio.
    """
    import types
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    monkeypatch.setattr(ww, "ROOT", base)
    for i, k in enumerate(_PARTES_DO_LOTE):
        np.save(os.path.join(base, "work", f"feat_{k}.npy"), np.full((3, 16, 96), i, np.float16))
    for k in ("WW_MUSAN_TRAIN", "WW_MINE"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    class F:
        def __init__(self, a):
            self.a = a

        def __len__(self):
            return len(self.a)

        def __getitem__(self, i):
            return F(self.a[i])

        def to(self, *a, **k):
            return self

        float = to
        __add__ = __mul__ = __rmul__ = lambda self, o: self

    pos = []

    def cat(xs):
        raise _Fim([(_PARTES_DO_LOTE[int(x.a[0, 0, 0])], len(x)) for x in xs])

    fake = types.SimpleNamespace(
        manual_seed=lambda s: None, from_numpy=F, randint=lambda alto, forma, device=None: np.zeros(forma[0], int),
        randn_like=lambda x: pos.append(len(x)) or x, cat=cat,
        optim=types.SimpleNamespace(AdamW=lambda *a, **k: None),
        nn=types.SimpleNamespace(BCEWithLogitsLoss=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(ww, "device", lambda: "cpu")
    monkeypatch.setattr(ww, "streams", lambda small, splits: {"val": None})
    monkeypatch.setattr(ww, "build_head", lambda: types.SimpleNamespace(
        to=lambda d: types.SimpleNamespace(parameters=lambda: [], train=lambda: None)))
    with pytest.raises(_Fim) as e:
        ww.cmd_train(False)
    return pos, e.value.args[0]


def test_o_lote_inicial_do_cmd_train_tem_256_positivas_e_as_1024_negativas_da_receita(monkeypatch, tmp_path):
    base = [("neg", 256), ("sent", 128)]
    casos = [({}, base + [("speech", 576), ("noise", 64)]),
             ({"WW_MUSAN_TRAIN": "1"}, base + [("speech", 512), ("noise", 64), ("musan", 64)]),
             ({"WW_MINE": "1"}, base + [("speech", 448), ("noise", 64), ("mined", 128)]),
             ({"WW_MUSAN_TRAIN": "1", "WW_MINE": "1"}, base + [("speech", 384), ("noise", 64), ("musan", 64), ("mined", 128)])]
    for i, (env, esperado) in enumerate(casos):
        pos, neg = _lote_inicial(monkeypatch, str(tmp_path / str(i)), **env)
        assert pos == [256] and neg == esperado and sum(n for _, n in neg) == 1024, env
