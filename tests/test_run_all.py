"""O encadeamento de colab/run_all.sh, com stubs no lugar do setup e do python.

Copia o run_all.sh para uma pasta temporária e põe um `colab/setup.sh` falso e um `python`
falso (que anota os argumentos e falha sob pedido) na frente do PATH. Nenhum tempo é
medido: os asserts só olham o stage.txt e as chamadas gravadas.

Roda com `.venv/bin/python -m pytest -q tests/test_run_all.py` ou `python tests/test_run_all.py`.
"""
import os
import shutil
import subprocess

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_ALL = os.path.join(RAIZ, "colab", "run_all.sh")

PY_STUB = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$STUB_RECORD"
if [ -n "${WW_FAIL:-}" ] && [ "$*" = "$WW_FAIL" ]; then
  echo "stub falhou de propósito: $*" >&2
  exit 1
fi
exit 0
"""

SETUP_STUB = """#!/usr/bin/env bash
echo "setup falso"
"""


def escrever(caminho, texto):
    with open(caminho, "w", encoding="utf-8") as f:
        f.write(texto)
    os.chmod(caminho, 0o755)


def montar(base):
    os.makedirs(os.path.join(base, "colab"))
    os.makedirs(os.path.join(base, "bin"))
    shutil.copy(RUN_ALL, os.path.join(base, "colab", "run_all.sh"))
    escrever(os.path.join(base, "colab", "setup.sh"), SETUP_STUB)
    escrever(os.path.join(base, "bin", "python"), PY_STUB)


def rodar(base, small=False, fail=None):
    env = dict(os.environ)
    env["PATH"] = os.path.join(base, "bin") + os.pathsep + env["PATH"]
    env["STUB_RECORD"] = os.path.join(base, "chamadas.txt")
    for chave in ("WW_SMALL", "WW_FAIL", "GEN_PARTS"):
        env.pop(chave, None)
    if small:
        env["WW_SMALL"] = "1"
    if fail:
        env["WW_FAIL"] = fail
    return subprocess.run(
        ["bash", os.path.join(base, "colab", "run_all.sh")],
        cwd=base, env=env, capture_output=True, text=True,
    )


def stages(base):
    with open(os.path.join(base, "stage.txt"), encoding="utf-8") as f:
        return [linha.rstrip("\n") for linha in f if linha.strip()]


def chamadas(base):
    caminho = os.path.join(base, "chamadas.txt")
    if not os.path.exists(caminho):
        return []
    with open(caminho, encoding="utf-8") as f:
        return [linha.split() for linha in f if linha.strip()]


def test_script_tem_sintaxe_valida():
    r = subprocess.run(["bash", "-n", RUN_ALL], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_tudo_passa_termina_em_alldone(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base)
    assert r.returncode == 0, r.stderr
    assert stages(base)[-1].endswith("ALLDONE")
    assert [c[1] for c in chamadas(base)] == ["data", "gen", "gen", "gen", "feats", "train", "eval"]


def test_um_gen_falha_para_a_cadeia(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base, fail="ww.py gen --part 1/3")
    assert r.returncode != 0
    assert any("FAILED" in linha for linha in stages(base))
    cmds = [c[1] for c in chamadas(base)]
    assert "gen" in cmds
    assert "feats" not in cmds and "train" not in cmds and "eval" not in cmds


def test_train_falha_e_eval_nao_roda(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base, fail="ww.py train")
    assert r.returncode != 0
    assert any("FAILED" in linha for linha in stages(base))
    cmds = [c[1] for c in chamadas(base)]
    assert "train" in cmds and "eval" not in cmds


def test_ww_small_marca_todas_as_chamadas(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base, small=True)
    assert r.returncode == 0, r.stderr
    assert chamadas(base)
    assert all("--small" in c for c in chamadas(base))


def test_sem_ww_small_nenhuma_chamada_tem_small(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base)
    assert r.returncode == 0, r.stderr
    assert chamadas(base)
    assert not [c for c in chamadas(base) if "--small" in c]


if __name__ == "__main__":
    import tempfile

    for nome, fn in list(globals().items()):
        if nome.startswith("test_"):
            if nome == "test_script_tem_sintaxe_valida":
                fn()
            else:
                with tempfile.TemporaryDirectory() as d:
                    fn(d)
            print("ok", nome)
