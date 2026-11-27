"""O stamp de work/: os `gen --part` leem ao mesmo tempo e nunca pegam o arquivo pela metade.

Roda com `.venv/bin/python -m pytest tests/test_stamp.py` ou `python tests/test_stamp.py`.
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ww  # noqa: E402

WORD = {"name": "teste", "positives": ["teste"], "hard_negatives": ["testo"]}
VELHO = 1_000_000_000  # mtime antigo: se o arquivo for reescrito, ele muda


def ler(caminho):
    with open(caminho, "rb") as f:
        return f.read()


def ler_json(caminho):
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def test_stamp_novo_e_gravado_de_uma_vez():
    with tempfile.TemporaryDirectory() as d:
        stamp = os.path.join(d, "stamp.json")
        trocas = []
        replace_real = os.replace

        def replace_espiao(src, dst, *a, **kw):
            # o JSON já está em src no instante da troca, e src nunca é o destino
            trocas.append((src, dst, ler_json(src)))
            return replace_real(src, dst, *a, **kw)

        os.replace = replace_espiao
        try:
            ww.check_stamp(WORD, False, stamp)
        finally:
            os.replace = replace_real

        assert ler_json(stamp) == {"word": WORD, "small": False}
        assert len(trocas) == 1
        src, dst, conteudo = trocas[0]
        assert dst == stamp and src != stamp
        assert os.path.dirname(src) == d  # o temp fica na mesma pasta do stamp
        assert conteudo == {"word": WORD, "small": False}
        # o temp é substituído no lugar: nada dele fica para trás
        assert not [n for n in os.listdir(d) if ".tmp" in n]


def test_mesma_palavra_e_small_nao_reescreve():
    with tempfile.TemporaryDirectory() as d:
        stamp = os.path.join(d, "stamp.json")
        ww.check_stamp(WORD, True, stamp)
        antes = ler(stamp)
        os.utime(stamp, (VELHO, VELHO))
        ww.check_stamp(WORD, True, stamp)
        assert ler(stamp) == antes
        assert int(os.stat(stamp).st_mtime) == VELHO


def test_outra_palavra_ou_outro_small_para_sem_mudar_o_arquivo():
    for word, small in ((dict(WORD, name="outra"), True), (WORD, False)):
        with tempfile.TemporaryDirectory() as d:
            stamp = os.path.join(d, "stamp.json")
            ww.check_stamp(WORD, True, stamp)
            antes = ler(stamp)
            os.utime(stamp, (VELHO, VELHO))
            try:
                ww.check_stamp(word, small, stamp)
            except SystemExit as e:
                assert "outra palavra" in str(e)
            else:
                raise AssertionError(f"aceitou outra palavra/--small: {word['name']} {small}")
            assert ler(stamp) == antes
            assert int(os.stat(stamp).st_mtime) == VELHO


def test_stamp_sem_diretorio_no_caminho():
    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.chdir(d)
        try:
            ww.check_stamp(WORD, False, "stamp.json")
            assert ler_json("stamp.json") == {"word": WORD, "small": False}
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    for nome, fn in list(globals().items()):
        if nome.startswith("test_"):
            fn()
            print("ok", nome)
