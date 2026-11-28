"""O encadeamento de colab/run_all.sh, com stubs no lugar do setup, do python e do git.

Copia o run_all.sh para uma pasta temporária e põe um `colab/setup.sh` falso e um `python`
falso (que anota os argumentos e falha sob pedido) na frente do PATH. O `git` também é
falso, para o commit do run_info.txt não depender de um repositório real. Nenhum tempo é
medido: os asserts só olham o stage.txt, o run_info.txt, a pasta do WW_SAVE e as chamadas
gravadas.

Roda com `.venv/bin/python -m pytest -q tests/test_run_all.py` ou `python tests/test_run_all.py`.
"""
import os
import shutil
import socket
import subprocess

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_ALL = os.path.join(RAIZ, "colab", "run_all.sh")

SHA_STUB = "0123456789abcdef0123456789abcdef01234567"

PY_STUB = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$STUB_RECORD"
if [ -n "${WW_FAIL:-}" ] && [ "$*" = "$WW_FAIL" ]; then
  echo "stub falhou de propósito: $*" >&2
  exit 1
fi
exit 0
"""

GIT_STUB = """#!/usr/bin/env bash
if [ "$1" = "rev-parse" ]; then
  echo "%s"
fi
exit 0
""" % SHA_STUB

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
    escrever(os.path.join(base, "bin", "git"), GIT_STUB)
    # Sem GPU por padrão: o `gpu: none` deixa de depender do nvidia-smi do host.
    # Quem testa uma GPU chama montar_nvidia_smi() depois.
    montar_nvidia_smi(base, "NVIDIA-SMI has failed", 9)


def montar_nvidia_smi(base, saida, codigo):
    escrever(
        os.path.join(base, "bin", "nvidia-smi"),
        "#!/usr/bin/env bash\necho \"%s\"\nexit %d\n" % (saida, codigo),
    )


def montar_nproc(base, saida, codigo):
    escrever(
        os.path.join(base, "bin", "nproc"),
        "#!/usr/bin/env bash\necho \"%s\"\nexit %d\n" % (saida, codigo),
    )


def montar_setup_falha(base):
    escrever(
        os.path.join(base, "colab", "setup.sh"),
        "#!/usr/bin/env bash\necho \"setup falhou de propósito\" >&2\nexit 1\n",
    )


def montar_artefatos(base):
    # Os arquivos pequenos que o save() e o du devem enxergar. Só o nome importa aqui.
    for d in ("data", "out", "models"):
        os.makedirs(os.path.join(base, d))
    for nome in ("report.json", "val_pick.json", "head.pt", "myword.onnx", "check.wav"):
        escrever(os.path.join(base, "out", nome), "x")
    for nome in ("melspectrogram.onnx", "embedding_model.onnx"):
        escrever(os.path.join(base, "models", nome), "x")


def rodar(base, small=False, fail=None, save=None):
    env = dict(os.environ)
    env["PATH"] = os.path.join(base, "bin") + os.pathsep + env["PATH"]
    env["STUB_RECORD"] = os.path.join(base, "chamadas.txt")
    for chave in ("WW_SMALL", "WW_FAIL", "GEN_PARTS", "WW_SAVE"):
        env.pop(chave, None)
    if small:
        env["WW_SMALL"] = "1"
    if fail:
        env["WW_FAIL"] = fail
    if save:
        env["WW_SAVE"] = save
    return subprocess.run(
        ["bash", os.path.join(base, "colab", "run_all.sh")],
        cwd=base, env=env, capture_output=True, text=True,
    )


def stages(base):
    with open(os.path.join(base, "stage.txt"), encoding="utf-8") as f:
        return [linha.rstrip("\n") for linha in f if linha.strip()]


def chamadas(base):
    # Só as chamadas do ww.py: a coleta de versões do run_info.txt também usa o python.
    return [p for p in todas_chamadas(base) if p[0] == "ww.py"]


def todas_chamadas(base):
    # Tudo o que o `python` falso registrou, na ordem: ww.py e export_tflite.py.
    caminho = os.path.join(base, "chamadas.txt")
    if not os.path.exists(caminho):
        return []
    with open(caminho, encoding="utf-8") as f:
        return [linha.split() for linha in f if linha.strip()]


def run_info(base):
    with open(os.path.join(base, "run_info.txt"), encoding="utf-8") as f:
        return f.read()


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


def test_sample_roda_depois_do_eval_e_antes_do_alldone(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base)
    assert r.returncode == 0, r.stderr
    # a coleta de versões do run_info.txt também usa o python, sem subcomando: fica de fora
    ordem = [c[1] for c in todas_chamadas(base) if len(c) > 1]
    assert ordem.index("eval") < ordem.index("sample")
    # o sample é o export_tflite.py sample out/check.wav, e o ALLDONE é a última linha do stage
    sample = [c for c in todas_chamadas(base) if c[:2] == ["export_tflite.py", "sample"]]
    assert sample and sample[0][2] == "out/check.wav"
    assert stages(base)[-1].endswith("ALLDONE")


def test_sample_nao_roda_se_o_eval_falha(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base, fail="ww.py eval")
    assert r.returncode != 0
    assert "sample" not in [c[1] for c in todas_chamadas(base) if len(c) > 1]


def test_run_info_tem_commit_avx_e_gpu(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base)
    assert r.returncode == 0, r.stderr
    texto = run_info(base)
    assert "commit: " + SHA_STUB in texto
    assert "avx: yes" in texto or "avx: no" in texto
    assert "gpu: none" in texto


def test_gpu_none_quando_nvidia_smi_falha(tmp_path):
    base = str(tmp_path)
    montar(base)
    # Imita o runtime sem driver: o binário existe, falha e escreve o erro em stdout.
    montar_nvidia_smi(base, "NVIDIA-SMI has failed", 9)
    r = rodar(base)
    assert r.returncode == 0, r.stderr
    texto = run_info(base)
    assert "gpu: none" in texto
    assert "NVIDIA-SMI" not in texto


def test_gpu_nome_quando_nvidia_smi_responde(tmp_path):
    base = str(tmp_path)
    montar(base)
    montar_nvidia_smi(base, "Tesla T4", 0)
    r = rodar(base)
    assert r.returncode == 0, r.stderr
    assert "gpu: Tesla T4" in run_info(base)


def test_run_info_sem_caminho_absoluto_nem_hostname(tmp_path):
    base = str(tmp_path)
    montar(base)
    montar_artefatos(base)
    r = rodar(base)
    assert r.returncode == 0, r.stderr
    texto = run_info(base)
    assert "/home/" not in texto
    assert "/Users/" not in texto
    home = os.environ.get("HOME")
    if home and home != "/":
        assert home not in texto
    host = socket.gethostname()
    if host:
        assert host not in texto
    # O du só pode ter anexado caminhos relativos.
    caminhos = {linha.split()[-1] for linha in texto.splitlines() if linha.strip()}
    assert {"data", "models", "out"} <= caminhos


def test_run_info_registra_nproc(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base)
    assert r.returncode == 0, r.stderr
    nproc = [l for l in run_info(base).splitlines() if l.startswith("nproc: ")]
    assert nproc, run_info(base)
    assert nproc[0].split(": ", 1)[1].isdigit()


def test_nproc_que_falha_nao_derruba_a_cadeia(tmp_path):
    base = str(tmp_path)
    montar(base)
    montar_nproc(base, "não deu", 1)
    r = rodar(base)
    assert r.returncode == 0, r.stderr
    texto = run_info(base)
    assert "nproc: unknown" in texto
    assert "não deu" not in texto
    assert stages(base)[-1].endswith("ALLDONE")


def test_setup_falha_nao_copia_run_info_antigo(tmp_path):
    base = os.path.join(str(tmp_path), "run")
    destino = os.path.join(str(tmp_path), "save")
    montar(base)
    montar_setup_falha(base)
    escrever(os.path.join(base, "run_info.txt"), "commit: OLD\ngpu: OLD\n")
    r = rodar(base, save=destino)
    assert r.returncode != 0
    assert any("FAILED" in linha for linha in stages(base))
    # O run_info.txt da execução anterior não pode vazar para o WW_SAVE.
    for nome in os.listdir(destino):
        caminho = os.path.join(destino, nome)
        if os.path.isfile(caminho):
            with open(caminho, encoding="utf-8", errors="replace") as f:
                assert "OLD" not in f.read(), nome


def test_ww_save_copia_apos_sucesso(tmp_path):
    base = os.path.join(str(tmp_path), "run")
    destino = os.path.join(str(tmp_path), "save")
    montar(base)
    montar_artefatos(base)
    r = rodar(base, save=destino)
    assert r.returncode == 0, r.stderr
    nomes = set(os.listdir(destino))
    assert {"stage.txt", "run_info.txt", "setup.log", "data.log", "eval.log", "sample.log"} <= nomes
    assert {"report.json", "val_pick.json", "head.pt", "myword.onnx", "check.wav"} <= nomes
    assert {"melspectrogram.onnx", "embedding_model.onnx"} <= nomes
    with open(os.path.join(destino, "stage.txt"), encoding="utf-8") as f:
        assert f.read().rstrip().endswith("ALLDONE")


def test_ww_save_copia_apos_falha(tmp_path):
    base = os.path.join(str(tmp_path), "run")
    destino = os.path.join(str(tmp_path), "save")
    montar(base)
    montar_artefatos(base)
    r = rodar(base, fail="ww.py train", save=destino)
    assert r.returncode != 0
    nomes = set(os.listdir(destino))
    assert {"stage.txt", "run_info.txt", "setup.log", "train.log"} <= nomes
    assert {"report.json", "head.pt", "myword.onnx", "check.wav"} <= nomes
    assert {"melspectrogram.onnx", "embedding_model.onnx"} <= nomes
    with open(os.path.join(destino, "stage.txt"), encoding="utf-8") as f:
        assert "FAILED" in f.read()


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
