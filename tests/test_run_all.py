"""O encadeamento de colab/run_all.sh, com stubs no lugar do setup, do python e do git.

Copia o run_all.sh para uma pasta temporária e põe um `colab/setup.sh` falso e um `python`
falso (que anota os argumentos e falha sob pedido) na frente do PATH. O `git` também é
falso, para o commit do run_info.txt não depender de um repositório real. Nenhum tempo é
medido: os asserts só olham o stage.txt, o run_info.txt, a pasta do WW_SAVE e as chamadas
gravadas.

Roda com `.venv/bin/python -m pytest -q tests/test_run_all.py` ou `python tests/test_run_all.py`.
"""
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_ALL = os.path.join(RAIZ, "colab", "run_all.sh")

SHA_STUB = "0123456789abcdef0123456789abcdef01234567"

PY_STUB = """#!/usr/bin/env bash
# `python -I -c ...` é só a biblioteca padrão (o nome da palavra): roda de verdade, e não entra no registro
if [ "$1" = "-I" ]; then exec "$REAL_PY" "$@"; fi
printf '%s\\n' "$*" >> "$STUB_RECORD"
if [ "$1" = "ww.py" ]; then
  # o que work/ e out/ tinham no momento de cada chamada, para os testes de cache
  printf '%s: work=[%s] out=[%s]\\n' "$2" "$(ls work 2>/dev/null | tr '\\n' ' ')" "$(ls out 2>/dev/null | tr '\\n' ' ')" >> "$STUB_RECORD.snap"
fi
# `ww.py cache ...` decide o que cada tar leva e confere hashes: é a lógica de verdade, sobre a cópia do ww.py
if [ "$1" = "ww.py" ] && [ "$2" = "cache" ]; then
  exec "$REAL_PY" "$@"
fi
# o `drop` de verdade só quando o teste pede: a linha `cache_drop:` sai das regras de proveniência
if [ "$1" = "ww.py" ] && [ "$2" = "drop" ] && [ -n "${STUB_REAL_DROP:-}" ]; then
  exec "$REAL_PY" "$@"
fi
if [ -n "${WW_FAIL:-}" ] && [ "$*" = "$WW_FAIL" ]; then
  echo "stub falhou de propósito: $*" >&2
  exit 1
fi
# as saídas que cada etapa escreve em out/. STUB_MTIME põe a data delas: `stage` (a do stage.txt, que é anterior a
# tudo o que o run escreve) ou outra data, para o `touch -d`; o que o run publica não pode depender dela
novo() {
  echo novo > "$1"
  case "${STUB_MTIME:-}" in "") ;; stage) touch -r stage.txt "$1";; *) touch -d "$STUB_MTIME" "$1";; esac
}
if [ "$1" = "ww.py" ] && [ "$2" = "train" ]; then
  mkdir -p out; for f in head.pt val_pick.json jabuti.onnx; do novo "out/$f"; done
fi
if [ "$1" = "ww.py" ] && [ "$2" = "eval" ]; then mkdir -p out; novo out/report.json; fi
if [ "$1" = "ww.py" ] && [ "$2" = "bench" ]; then mkdir -p out; novo out/wake.json; novo out/bench.json; fi
if [ "$1" = "export_tflite.py" ] && [ "$2" = "sample" ]; then mkdir -p out; novo "$3"; fi
# o teste que quer mexer em work/ depois de certa etapa põe bin/depois_<etapa>
if [ "$1" = "ww.py" ] && [ -x "bin/depois_$2" ]; then "bin/depois_$2"; fi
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
    # O `ww.py cache` roda de verdade (o ROOT dele é a pasta do arquivo): a cópia fica em `base`.
    shutil.copy(os.path.join(RAIZ, "ww.py"), os.path.join(base, "ww.py"))
    shutil.copytree(os.path.join(RAIZ, "words"), os.path.join(base, "words"))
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


def envelhecer(*caminhos):
    """Marca arquivos como da execução anterior: modificados bem antes de qualquer run."""
    antes = time.time() - 3600
    for c in caminhos:
        os.utime(c, (antes, antes))


def montar_artefatos(base):
    # Os arquivos pequenos que o save() e o du devem enxergar. Só o nome importa aqui. Os de out/ são de
    # um run anterior (envelhecidos): o save() só leva o que o run escreve de novo, como o models/.
    for d in ("data", "out", "models"):
        os.makedirs(os.path.join(base, d))
    for nome in ("report.json", "val_pick.json", "head.pt", "jabuti.onnx", "check.wav"):
        escrever(os.path.join(base, "out", nome), "x")
        envelhecer(os.path.join(base, "out", nome))
    for nome in ("melspectrogram.onnx", "embedding_model.onnx"):
        escrever(os.path.join(base, "models", nome), "x")


def rodar(base, small=False, fail=None, save=None, mtime=None, gen_parts=None, log=None, **extra):
    """`extra` leva as outras variáveis do script: dev_only=True, cache=<pasta>, test_cache=<pasta>, head=<pasta>,
    musan_train=True, mine=True, mine_head=<arquivo>.
    `mtime` é a data que o python falso dá ao que escreve em out/ (ver STUB_MTIME)."""
    env = dict(os.environ)
    env.pop("STUB_MTIME", None)
    if mtime:
        env["STUB_MTIME"] = mtime
    env["PATH"] = os.path.join(base, "bin") + os.pathsep + env["PATH"]
    env["STUB_RECORD"] = os.path.join(base, "chamadas.txt")
    env["REAL_PY"] = sys.executable
    for chave in ("WW_SMALL", "WW_FAIL", "GEN_PARTS", "WW_SAVE", "WW_DEV_ONLY", "WW_CACHE", "WW_TEST_CACHE",
                  "WW_HEAD", "WW_WORD", "WW_MUSAN_TRAIN", "WW_MINE", "WW_MINE_HEAD",
                  "WW_CV", "WW_CLONE", "MDC_API_KEY", "WW_CV_FAILED"):
        env.pop(chave, None)
    if small:
        env["WW_SMALL"] = "1"
    if fail:
        env["WW_FAIL"] = fail
    if save:
        env["WW_SAVE"] = save
    if gen_parts:
        env["GEN_PARTS"] = str(gen_parts)
    for nome, valor in extra.items():
        if valor:
            env["WW_" + nome.upper()] = "1" if valor is True else valor
    cmd = ["bash", os.path.join(base, "colab", "run_all.sh")]
    if log:  # como o comando documentado: `nohup bash colab/run_all.sh > <log> 2>&1`, sem terminal
        with open(os.path.join(base, log), "w", encoding="utf-8") as f:
            return subprocess.run(cmd, cwd=base, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
    return subprocess.run(cmd, cwd=base, env=env, capture_output=True, text=True)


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
    assert [c[1] for c in chamadas(base)] == ["data", "gen", "gen", "gen", "feats", "train", "eval", "bench"]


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
    # O log da etapa que falhou sai, e é o deste run.
    with open(os.path.join(destino, "setup.log"), encoding="utf-8") as f:
        assert "setup falhou de propósito" in f.read()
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
    assert {"report.json", "val_pick.json", "head.pt", "jabuti.onnx", "check.wav"} <= nomes  # escritos neste run
    assert {"melspectrogram.onnx", "embedding_model.onnx"} <= nomes
    with open(os.path.join(destino, "report.json"), encoding="utf-8") as f:
        assert f.read() == "novo\n"  # o do run, não o "x" que estava em out/
    with open(os.path.join(destino, "stage.txt"), encoding="utf-8") as f:
        assert f.read().rstrip().endswith("ALLDONE")


def test_ww_save_copia_apos_falha(tmp_path):
    base = os.path.join(str(tmp_path), "run")
    destino = os.path.join(str(tmp_path), "save")
    montar(base)
    montar_artefatos(base)
    r = rodar(base, fail="ww.py eval", save=destino)
    assert r.returncode != 0
    nomes = set(os.listdir(destino))
    assert {"stage.txt", "run_info.txt", "setup.log", "eval.log"} <= nomes
    assert {"head.pt", "jabuti.onnx", "val_pick.json"} <= nomes  # o train deste run escreveu
    assert "report.json" not in nomes and "check.wav" not in nomes  # o eval e o sample não rodaram
    assert {"melspectrogram.onnx", "embedding_model.onnx"} <= nomes
    with open(os.path.join(destino, "stage.txt"), encoding="utf-8") as f:
        assert "FAILED" in f.read()


# O que o usuário guarda na pasta do WW_SAVE, com nomes que um glob ou uma regra de nome confundiria com os do
# script (`*.log`, `*.onnx`, `*.tmp`, `gen*.log`, `gen007.log`, `123.onnx`): nada disso é do script, e o run nunca os toca.
DO_USUARIO = {"notas.txt": b"meu", "manual.tmp": b"meu manual", "analise.log": b"meu log", "modelo.onnx": b"meu modelo",
              "gen_notas.log": b"meu gen", "genes.log": b"meus genes", "gen007.log": b"meu gen 7", "123.onnx": b"meu 123"}
# O que uma publicação anterior deixa no destino: com isto (ou com qualquer um dos quatro primeiros) o run recusa.
DA_PUBLICACAO = ("stage.txt", "run_info.txt", "work.tar", "test.tar", "report.json", "head.pt", "jabuti.onnx", "gen0.log",
                 "work.tar.tmp", "check.wav")


def antigos(base, destino):
    """O que a execução anterior deixou na pasta de trabalho (out/ e os logs, envelhecidos) e o que o usuário
    guarda no destino, que é novo: o destino nunca tem a saída de outra publicação."""
    os.makedirs(os.path.join(base, "out"), exist_ok=True)
    velhos = [os.path.join(base, "out", n) for n in ("report.json", "val_pick.json", "head.pt", "jabuti.onnx", "check.wav")]
    velhos += [os.path.join(base, n) for n in ("train.log", "sample.log", "drop.log")]
    for v in velhos:
        escrever(v, "OLD " + os.path.basename(v))
    envelhecer(*velhos)
    escrever(os.path.join(base, "stage.txt"), "00:00:00 ALLDONE OLD\n")
    os.makedirs(destino, exist_ok=True)
    for n, dados in DO_USUARIO.items():
        with open(os.path.join(destino, n), "wb") as f:
            f.write(dados)


def so_o_novo(destino):
    """Nada no destino é de antes, e cada arquivo do usuário está lá com os mesmos bytes."""
    for n, dados in DO_USUARIO.items():
        assert os.path.exists(os.path.join(destino, n)), n
        with open(os.path.join(destino, n), "rb") as f:
            assert f.read() == dados, n
    for n in lista(destino):
        if n not in DO_USUARIO:
            assert b"OLD" not in open(os.path.join(destino, n), "rb").read(), n


def test_save_nao_publica_saida_de_execucao_anterior_depois_de_alldone(tmp_path):
    cab = b"cabeca escolhida"
    escolhida = str(tmp_path / "escolhida")
    os.makedirs(escolhida)
    for n, d in (("head.pt", cab), ("jabuti.onnx", b"onnx escolhido")):
        with open(os.path.join(escolhida, n), "wb") as f:
            f.write(d)
    relatorio(escolhida, head_sha256=sha_de(cab), onnx_sha256=sha_de(b"onnx escolhido"))
    for modo, extra in (("dev-only", {"dev_only": True}), ("smoke", {"small": True}), ("cabeça escolhida", {"head": escolhida})):
        base, destino = str(tmp_path / f"run-{modo}"), str(tmp_path / f"save-{modo}")
        montar(base)
        escrever_work(base, {"stamp.json": b"{}"})
        antigos(base, destino)
        r = rodar(base, save=destino, **extra)
        assert r.returncode == 0 and stages(base)[-1].endswith("ALLDONE"), (modo, r.stderr)
        assert not any("OLD" in l for l in stages(base)), modo  # o stage.txt recomeça a cada run
        so_o_novo(destino)
        nomes = lista(destino)
        assert "test.tar" not in nomes and "test.tar.sha256" not in nomes, modo  # sem teste, sem o de antes
        assert open(os.path.join(destino, "report.json")).read() == "novo\n", modo
        assert membros(os.path.join(destino, "work.tar")) == ["stamp.json"], modo
        assert ("check.wav" in nomes) == (modo == "smoke" or modo == "cabeça escolhida"), modo
        assert ("val_pick.json" in nomes) == (modo != "cabeça escolhida"), modo  # sem train, o de antes não vale
        assert ("train.log" in nomes) == (modo != "cabeça escolhida"), modo


def datar(caminhos, quando):
    for c in caminhos:
        os.utime(c, (quando, quando))


def test_save_publica_pelo_que_o_run_escreveu_e_nao_pela_data_dos_arquivos(tmp_path):
    # O save() decidia pelo relógio dos arquivos: um check.wav antigo com data futura saía depois de um ALLDONE sem
    # sample, e um relatório novo com a data do início ficava de fora. Quem escreveu o quê é registro do script.
    cab = b"cabeca escolhida"
    escolhida = str(tmp_path / "escolhida")
    os.makedirs(escolhida)
    for n, d in (("head.pt", cab), ("jabuti.onnx", b"onnx escolhido")):
        with open(os.path.join(escolhida, n), "wb") as f:
            f.write(d)
    relatorio(escolhida, head_sha256=sha_de(cab), onnx_sha256=sha_de(b"onnx escolhido"))
    velhos = ("report.json", "val_pick.json", "head.pt", "jabuti.onnx", "check.wav")
    agora = time.time()
    for quando, data in (("futura", agora + 86400), ("agora", agora), ("daqui a pouco", agora + 5)):
        # 1) dev-only até o ALLDONE: sem sample, o check.wav antigo não sai; o relatório novo sai com data de antes
        for mtime in ("stage", "1 day ago"):
            base, destino = str(tmp_path / f"run-dev-{quando}-{mtime[:5]}"), str(tmp_path / f"save-dev-{quando}-{mtime[:5]}")
            montar(base)
            montar_artefatos(base)
            datar([os.path.join(base, "out", n) for n in velhos], data)
            r = rodar(base, save=destino, dev_only=True, mtime=mtime)
            assert r.returncode == 0 and stages(base)[-1].endswith("ALLDONE"), (quando, mtime, r.stderr)
            assert "check.wav" not in lista(destino), (quando, mtime)
            assert open(os.path.join(destino, "report.json")).read() == "novo\n", (quando, mtime)
            assert open(os.path.join(destino, "head.pt")).read() == "novo\n", (quando, mtime)
        # 2) recusa antes do data: nada de out/ foi escrito, então nada de out/ sai
        base, destino = str(tmp_path / f"run-recusa-{quando}"), str(tmp_path / f"save-recusa-{quando}")
        montar(base)
        montar_artefatos(base)
        datar([os.path.join(base, "out", n) for n in velhos], data)
        r = rodar(base, save=destino, dev_only=True, test_cache=str(tmp_path / "r0"))
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), quando
        assert not [n for n in lista(destino) if n in velhos], quando
        # 3) cabeça escolhida: sem train, o val_pick.json antigo não sai
        base, destino = str(tmp_path / f"run-cab-{quando}"), str(tmp_path / f"save-cab-{quando}")
        montar(base)
        montar_artefatos(base)
        datar([os.path.join(base, "out", n) for n in velhos], data)
        r = rodar(base, save=destino, head=escolhida, mtime="stage")
        assert r.returncode == 0 and stages(base)[-1].endswith("ALLDONE"), (quando, r.stderr)
        assert "val_pick.json" not in lista(destino), quando
        assert open(os.path.join(destino, "report.json")).read() == "novo\n", quando
        assert open(os.path.join(destino, "head.pt"), "rb").read() == cab, quando  # copiada pelo run


def test_ww_save_copia_o_log_do_train_que_falha_sem_saida_antiga(tmp_path):
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    montar_artefatos(base)
    escrever(os.path.join(base, "train.log"), "OLD train.log\n")
    r = rodar(base, fail="ww.py train", save=destino)
    assert r.returncode != 0
    nomes = set(lista(destino))
    assert {"stage.txt", "run_info.txt", "setup.log", "data.log", "train.log"} <= nomes  # o log da etapa que falhou
    assert "OLD" not in open(os.path.join(destino, "train.log")).read()  # é o deste run, não o de antes
    for n in ("report.json", "val_pick.json", "head.pt", "jabuti.onnx", "check.wav", "eval.log", "sample.log"):
        assert n not in nomes, n  # o train falhou antes de escrever, e o resto nem rodou
    assert "FAILED" in open(os.path.join(destino, "stage.txt")).read()


def test_recusa_antes_do_data_nao_publica_saida_de_execucao_anterior(tmp_path):
    r0 = str(tmp_path / "r0")
    os.makedirs(r0)
    fazer_tar(os.path.join(r0, "test.tar"), {"clips_pos_test.npz": b"t"})
    origem = str(tmp_path / "origem")
    os.makedirs(origem)
    fazer_tar(os.path.join(origem, "work.tar"), {"stamp.json": b"{}", "stream_test.json": b"[]"})
    casos = {"flags incompatíveis": {"dev_only": True, "test_cache": r0}, "nome de teste no work.tar": {"cache": origem},
             "setup que falha": {}}
    for i, (caso, extra) in enumerate(casos.items()):
        base, destino = str(tmp_path / f"run{i}"), str(tmp_path / f"save{i}")
        montar(base)
        if caso == "setup que falha":
            montar_setup_falha(base)
        antigos(base, destino)
        r = rodar(base, save=destino, **extra)
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), caso
        so_o_novo(destino)
        nomes = lista(destino)
        for n in ("report.json", "val_pick.json", "head.pt", "jabuti.onnx", "check.wav", "test.tar", "test.tar.sha256",
                  "work.tar", "work.tar.sha256", "train.log", "sample.log"):
            assert n not in nomes, (caso, n)
        assert "stage.txt" in nomes and "notas.txt" in nomes, caso


def test_a_palavra_nao_vira_caminho_e_o_destino_nao_perde_nada(tmp_path):
    # O nome do ONNX vem do JSON da palavra: um nome com `/` não pode apontar para fora do destino.
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    with open(os.path.join(base, "words", "estranha.json"), "w", encoding="utf-8") as f:
        json.dump({"name": "../fora", "positives": ["x"], "hard_negatives": ["y"]}, f)
    os.makedirs(destino)
    escrever(str(tmp_path / "fora.onnx"), "de fora")
    escrever(os.path.join(destino, "modelo.onnx"), "meu modelo")
    rodar(base, save=destino, word="words/estranha.json")  # o ww.py de verdade recusa o nome; o script, antes, não o usa
    assert open(str(tmp_path / "fora.onnx")).read() == "de fora"
    assert open(os.path.join(destino, "modelo.onnx")).read() == "meu modelo"


def test_destino_com_a_saida_de_uma_publicacao_anterior_e_recusado_sem_tocar_em_nada(tmp_path):
    # O destino de cada run é novo. Com qualquer sinal de uma publicação anterior, o run recusa antes de escrever
    # ou remover: o destino fica byte a byte como estava (os arquivos do usuário e os da publicação), o python não
    # roda, e o motivo sai com FAILED no stderr e no stage.txt da pasta da execução.
    for marca in ("stage.txt", "run_info.txt", "work.tar", "test.tar"):
        base, destino = str(tmp_path / f"run-{marca}"), str(tmp_path / f"save-{marca}")
        montar(base)
        os.makedirs(destino)
        for n, d in DO_USUARIO.items():
            with open(os.path.join(destino, n), "wb") as f:
                f.write(d)
        for n in DA_PUBLICACAO if marca == "stage.txt" else (marca,):
            escrever(os.path.join(destino, n), "da publicação anterior " + n)
        antes = arvore(destino)
        r = rodar(base, save=destino)
        assert r.returncode != 0 and "FAILED" in r.stderr and marca in r.stderr, (marca, r.stderr)
        assert any("FAILED" in l for l in stages(base)), marca
        assert chamadas(base) == [] and not os.path.exists(os.path.join(base, "setup.log")), marca
        assert arvore(destino) == antes, marca
    # Um stage.txt que é link para o nada também é sinal: o -e não o vê, o -L sim. O link fica, e o alvo não nasce.
    base, destino = str(tmp_path / "run-link"), str(tmp_path / "save-link")
    montar(base)
    os.makedirs(destino)
    alvo = str(tmp_path / "alvo-que-nao-existe")
    os.symlink(alvo, os.path.join(destino, "stage.txt"))
    r = rodar(base, save=destino)
    assert r.returncode != 0 and "FAILED" in r.stderr and "stage.txt" in r.stderr, r.stderr
    assert chamadas(base) == [] and not os.path.exists(os.path.join(base, "setup.log"))
    assert lista(destino) == ["stage.txt"] and os.readlink(os.path.join(destino, "stage.txt")) == alvo
    assert not os.path.lexists(alvo)


def test_duas_execucoes_no_mesmo_destino_a_segunda_e_recusada_e_a_primeira_fica(tmp_path):
    # Palavras diferentes no mesmo destino deixavam os dois ONNX ao lado do relatório novo, e um nome inválido
    # deixava o ONNX anterior: a segunda execução, com qualquer palavra, nem começa.
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    for nome in ("outra", "../fora"):
        with open(os.path.join(base, "words", f"{os.path.basename(nome)}.json"), "w", encoding="utf-8") as f:
            json.dump({"name": nome, "positives": ["x"], "hard_negatives": ["y"]}, f)
    os.makedirs(destino)
    with open(os.path.join(destino, "modelo.onnx"), "wb") as f:
        f.write(b"meu modelo")  # um ONNX avulso do usuário
    r = rodar(base, save=destino)
    assert r.returncode == 0 and stages(base)[-1].endswith("ALLDONE"), r.stderr
    depois_da_primeira = arvore(destino)
    assert {"jabuti.onnx", "modelo.onnx", "report.json", "stage.txt"} <= set(depois_da_primeira)
    for palavra in (None, "words/outra.json", "words/fora.json"):
        extra = {"word": palavra} if palavra else {}
        base2 = str(tmp_path / f"run2-{os.path.basename(palavra or 'mesma')}")
        montar(base2)
        shutil.copy(os.path.join(base, "words", "outra.json"), os.path.join(base2, "words", "outra.json"))
        shutil.copy(os.path.join(base, "words", "fora.json"), os.path.join(base2, "words", "fora.json"))
        r = rodar(base2, save=destino, **extra)
        assert r.returncode != 0 and "FAILED" in r.stderr, (palavra, r.stderr)
        assert chamadas(base2) == [], palavra
        assert arvore(destino) == depois_da_primeira, palavra  # o ONNX anterior e o avulso ficam, e nada entra


def test_destino_que_nao_e_uma_pasta_usavel_e_recusado(tmp_path):
    # Um arquivo, um link que aponta para o nada e uma pasta sem permissão: nada é criado, apagado ou escrito.
    casos = {"arquivo": lambda d: escrever(d, "um arquivo"),
             "link sem alvo": lambda d: os.symlink(str(tmp_path / "nao-existe"), d)}
    if os.geteuid() != 0:  # o root atravessa a permissão
        casos["pasta sem permissão"] = lambda d: (os.makedirs(d), os.chmod(d, 0o500))
    for nome, fazer in casos.items():
        base, destino = str(tmp_path / f"run-{nome}"), str(tmp_path / f"save-{nome}")
        montar(base)
        fazer(destino)
        r = rodar(base, save=destino)
        if os.path.isdir(destino) and not os.path.islink(destino):
            os.chmod(destino, 0o700)
        assert r.returncode != 0 and "FAILED" in r.stderr, (nome, r.stderr)
        assert chamadas(base) == [], nome
        assert not os.path.exists(str(tmp_path / "nao-existe")), nome
        if nome == "arquivo":
            assert open(destino).read() == "um arquivo"
        if nome == "pasta sem permissão":
            assert lista(destino) == []


def test_os_gen_de_mais_partes_e_o_gen007_do_usuario_nao_se_confundem(tmp_path):
    # O runner gera gen0.log a gen7.log com 8 partes (sem zero à esquerda). O `gen007.log` do usuário, o `123.onnx` e
    # o `modelo.onnx` não são do script: depois do ALLDONE, de uma falha e de uma recusa ficam com os mesmos bytes.
    for modo, extra in (("alldone", {}), ("falha", {"fail": "ww.py eval"}), ("recusa", {"test_cache": "/nao/existe"})):
        base, destino = str(tmp_path / f"run-{modo}"), str(tmp_path / f"save-{modo}")
        montar(base)
        antigos(base, destino)
        r = rodar(base, save=destino, gen_parts=8, **extra)
        assert (r.returncode == 0) == (modo == "alldone"), (modo, r.stderr)
        for n, d in DO_USUARIO.items():
            assert open(os.path.join(destino, n), "rb").read() == d, (modo, n)
        if modo != "recusa":
            assert {f"gen{i}.log" for i in range(8)} <= set(lista(destino)), modo


def test_o_diagnostico_do_run_e_publicado_byte_a_byte_como_no_run_log(tmp_path):
    # `nohup bash colab/run_all.sh > run.log 2>&1`: o que o script diz (o motivo de uma recusa, o erro do tar ou do
    # ww.py) ia para o run.log e, antes da regra dos registros, para o destino. Agora o script o guarda num log
    # da execução, `run_all.log`, e o publica. Um run_all.log e um run.log antigos, preparados antes, não vazam.
    # Cada recusa roda várias vezes: a cópia tem que ter a última linha, e não só a que já tinha chegado ao arquivo.
    for i in range(12):
        base, destino = str(tmp_path / f"run{i}"), str(tmp_path / f"save{i}")
        montar(base)
        escrever(os.path.join(base, "run.log"), "OLD run.log\n")
        escrever(os.path.join(base, "run_all.log"), "OLD run_all.log\n")
        r = rodar(base, save=destino, log="run.log", cache=str(tmp_path / "sem-cache"))
        assert r.returncode != 0
        run_log = open(os.path.join(base, "run.log"), "rb").read()
        assert b"WW_CACHE" in run_log and b"OLD" not in run_log, run_log
        assert open(os.path.join(destino, "run_all.log"), "rb").read() == run_log, i
        assert "run.log" not in lista(destino), i
        assert not any(b"OLD" in open(os.path.join(destino, n), "rb").read() for n in lista(destino)), i
    # o run que dá certo e o que falha em uma etapa também publicam o log (vazio quando não houve diagnóstico)
    for modo, extra in (("alldone", {}), ("falha", {"fail": "ww.py eval"})):
        base, destino = str(tmp_path / f"run-{modo}"), str(tmp_path / f"save-{modo}")
        montar(base)
        rodar(base, save=destino, log="run.log", **extra)
        assert open(os.path.join(destino, "run_all.log"), "rb").read() == open(os.path.join(base, "run.log"), "rb").read(), modo


def test_o_log_do_run_so_e_copiado_depois_de_o_tee_acabar(tmp_path):
    # Um tee que só grava depois de ler tudo e de uma pausa: copiar o log sem esperar o processo que o grava
    # publicaria um arquivo sem as linhas do motivo.
    real = shutil.which("tee")
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    escrever(os.path.join(base, "bin", "tee"),
             "#!/usr/bin/env bash\nt=$(mktemp)\ncat > \"$t\"\nsleep 0.5\n%s \"$@\" < \"$t\"\nrm -f \"$t\"\n" % real)
    r = rodar(base, save=destino, log="run.log", cache=str(tmp_path / "sem-cache"))
    assert r.returncode != 0
    run_log = open(os.path.join(base, "run.log"), "rb").read()
    assert b"WW_CACHE" in run_log
    assert open(os.path.join(destino, "run_all.log"), "rb").read() == run_log


def test_tee_do_log_que_morre_nao_cala_o_failed_nem_o_save(tmp_path):
    # O tee do run_all.log morto de fora (sai logo, ou depois da linha inicial): o script escrevia no stderr sem
    # leitor e morria de SIGPIPE, sem FAILED no stage.txt e sem save(). O die (WW_CACHE sem work.tar) e o on_err
    # (o eval que falha) têm que terminar com FAILED, no stage.txt da execução e no WW_SAVE.
    for i, tee in enumerate(("exit 0\n", "IFS= read -r linha\nexit 0\n")):
        for modo, extra in (("die", {"cache": str(tmp_path / "sem-cache")}), ("on_err", {"fail": "ww.py eval"})):
            base, destino = str(tmp_path / f"run-{i}-{modo}"), str(tmp_path / f"save-{i}-{modo}")
            montar(base)
            escrever(os.path.join(base, "bin", "tee"), "#!/usr/bin/env bash\n" + tee)
            r = rodar(base, save=destino, log="run.log", **extra)
            assert r.returncode == 1, (i, modo, r.returncode)
            assert stages(base)[-1].split(" ", 1)[1].startswith("FAILED"), (i, modo)
            assert "FAILED" in open(os.path.join(destino, "stage.txt"), encoding="utf-8").read(), (i, modo)


def test_nome_da_palavra_que_nao_e_texto_valido_nao_vira_nome_de_arquivo(tmp_path):
    # `"name": 123` e `"name": "modelo\n"` o ww.py recusa. O script lê o nome antes dele, só com a biblioteca
    # padrão: 123 virava "123", e o fim de linha de "modelo\n" era cortado pela substituição de comando. Com um
    # ww.py que aceita tudo, nada disso chega a out/<nome>.onnx: o ONNX do usuário no destino fica como está.
    # Com o nome válido "modelo", o run publica out/modelo.onnx, e o modelo.onnx do usuário é substituído (a regra
    # do destino: o nome que este run escreve lá).
    meu = {"123.onnx": b"meu 123", "modelo.onnx": b"meu modelo"}
    for nome, valido in ((123, False), ("modelo\n", False), ("modelo", True)):
        base, destino = str(tmp_path / f"run-{nome!r}"), str(tmp_path / f"save-{nome!r}")
        montar(base)
        escrever(os.path.join(base, "ww.py"), "import sys\nsys.exit(0)\n")  # aceita qualquer palavra
        with open(os.path.join(base, "words", "outra.json"), "w", encoding="utf-8") as f:
            json.dump({"name": nome, "positives": ["x"], "hard_negatives": ["y"]}, f)
        os.makedirs(os.path.join(base, "out"))
        for n in ("123.onnx", "modelo.onnx"):  # de uma execução anterior: o run não os escreveu
            escrever(os.path.join(base, "out", n), "de antes " + n)
        os.makedirs(destino)
        for n, d in meu.items():
            with open(os.path.join(destino, n), "wb") as f:
                f.write(d)
        r = rodar(base, save=destino, word="words/outra.json")
        assert r.returncode == 0, (nome, r.stderr)
        for n, d in meu.items():
            if valido and n == "modelo.onnx":
                continue
            assert open(os.path.join(destino, n), "rb").read() == d, (nome, n)
        if valido:  # o controle: com um nome válido, o script publica o out/<nome>.onnx
            assert open(os.path.join(destino, "modelo.onnx"), "rb").read() == b"de antes modelo.onnx"
        else:
            assert not any(b"de antes" in open(os.path.join(destino, n), "rb").read() for n in lista(destino)), nome


def test_no_destino_so_muda_o_arquivo_do_usuario_com_nome_que_o_run_escreve(tmp_path):
    # A regra do destino, como o README, o plano e o cabeçalho do script a escrevem. Em pasta sem a saída de
    # outra publicação, o arquivo do usuário com o nome de algo que este run escreve lá é substituído, e o
    # work.tar.tmp dele vira o tar; com nome que este run não escreveu (o report.json depois de um eval que
    # falha) ou com outro nome (gen007.log, notas.txt), fica com os mesmos bytes.
    meus = {"report.json": b"meu relatorio", "head.pt": b"minha cabeca", "run_all.log": b"meu log",
            "melspectrogram.onnx": b"meu mel", "work.tar.tmp": b"meu tmp", "work.tar.sha256": b"meu sha",
            "gen007.log": b"meu gen 7", "notas.txt": b"minhas notas"}
    for modo, extra in (("alldone", {}), ("eval falha", {"fail": "ww.py eval"})):
        base, destino = str(tmp_path / f"run-{modo}"), str(tmp_path / f"save-{modo}")
        montar(base)
        montar_artefatos(base)
        escrever_work(base, {"stamp.json": b"{}"})
        os.makedirs(destino)
        for n, d in meus.items():
            with open(os.path.join(destino, n), "wb") as f:
                f.write(d)
        r = rodar(base, save=destino, **extra)
        assert (r.returncode == 0) == (modo == "alldone"), (modo, r.stderr)
        depois = {n: open(os.path.join(destino, n), "rb").read() for n in lista(destino)}
        assert depois["gen007.log"] == b"meu gen 7" and depois["notas.txt"] == b"minhas notas", modo
        assert depois["head.pt"] == b"novo\n" and depois["melspectrogram.onnx"] == b"x", modo
        assert depois["run_all.log"] == open(os.path.join(base, "run_all.log"), "rb").read(), modo
        assert "work.tar.tmp" not in depois and membros(os.path.join(destino, "work.tar")) == ["stamp.json"], modo
        assert depois["work.tar.sha256"].split()[0].decode() == sha_de(depois["work.tar"]), modo
        assert depois["report.json"] == (b"novo\n" if modo == "alldone" else b"meu relatorio"), modo


def test_link_do_usuario_com_nome_publicado_continua_link_e_o_alvo_e_sobrescrito(tmp_path):
    # O `cp -f` do save() escreve através de um link: o texto do README, do plano e do cabeçalho diz que o link
    # continua link e que o arquivo para onde ele aponta é sobrescrito. O alvo fica fora do destino.
    base, destino, fora = str(tmp_path / "run"), str(tmp_path / "save"), str(tmp_path / "fora")
    montar(base)
    montar_artefatos(base)
    escrever_work(base, {"stamp.json": b"{}", "stream_test.npz": b"v1t"})  # com teste, o run faz o test.tar
    os.makedirs(destino)
    os.makedirs(fora)
    nomes = ("report.json", "val_pick.json", "check.wav", "work.tar.sha256", "test.tar.sha256")
    for n in nomes:
        with open(os.path.join(fora, n), "wb") as f:
            f.write(b"de fora " + n.encode())
        os.symlink(os.path.join(fora, n), os.path.join(destino, n))
    r = rodar(base, save=destino)
    assert r.returncode == 0, r.stderr
    for n in nomes:
        assert os.path.islink(os.path.join(destino, n)), n
        assert open(os.path.join(fora, n), "rb").read() != b"de fora " + n.encode(), n
    assert open(os.path.join(fora, "report.json"), "rb").read() == b"novo\n"
    assert open(os.path.join(fora, "work.tar.sha256"), "rb").read().split()[0].decode() == sha_de(
        open(os.path.join(destino, "work.tar"), "rb").read())


def test_link_do_usuario_para_nada_com_nome_publicado_continua_link_e_o_arquivo_nao_sai(tmp_path):
    # O `cp -f` do save() não escreve através de um link para nada, e o `|| true` esconde o erro: o run termina
    # bem sem o arquivo. O texto do README e do plano diz isso.
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    montar_artefatos(base)
    os.makedirs(destino)
    alvos = {n: str(tmp_path / "nao-existe" / n) for n in ("report.json", "wake.json")}
    for n, alvo in alvos.items():
        os.symlink(alvo, os.path.join(destino, n))
    r = rodar(base, save=destino)
    assert r.returncode == 0, r.stderr
    assert stages(base)[-1].endswith("ALLDONE")
    for n, alvo in alvos.items():
        assert os.path.islink(os.path.join(destino, n)) and os.readlink(os.path.join(destino, n)) == alvo, n
        assert not os.path.exists(os.path.dirname(alvo)), n


# ---------------------------------------------------------------- caches, dev-only, fixture, cabeça (T22)
def etapas(base):
    # as etapas do ww.py, sem as consultas `cache ...` do próprio script
    return [c[1] for c in chamadas(base) if c[1] != "cache"]


def snapshots(base):
    """`{etapa: [conteúdo de work/ e de out/ em cada chamada]}`, anotados pelo python falso."""
    out = {}
    with open(os.path.join(base, "chamadas.txt.snap"), encoding="utf-8") as f:
        for linha in f:
            etapa, resto = linha.rstrip("\n").split(": work=[", 1)
            work, saida = resto.split("] out=[")
            out.setdefault(etapa, []).append((work.split(), saida.rstrip("] ").split()))
    return out


def sha_de(dados):
    return hashlib.sha256(dados).hexdigest()


def fazer_tar(tar, arquivos):
    """Um tar de nomes soltos (como o script empacota) e o .sha256 ao lado dele; devolve o sha256."""
    return fazer_tar_com(tar, [(nome, "arq", dados) for nome, dados in arquivos.items()])


def fazer_tar_com(tar, itens):
    """Como `fazer_tar`, mas cada item é `(nome, tipo, dados)`: `arq` (bytes), `link` ou `hard` (o alvo), `dir`."""
    with tarfile.open(tar, "w") as t:
        for nome, tipo, dados in itens:
            info = tarfile.TarInfo(nome)
            if tipo == "arq":
                info.size = len(dados)
                t.addfile(info, io.BytesIO(dados))
                continue
            info.type = {"link": tarfile.SYMTYPE, "hard": tarfile.LNKTYPE, "dir": tarfile.DIRTYPE,
                         "chr": tarfile.CHRTYPE, "blk": tarfile.BLKTYPE, "fifo": tarfile.FIFOTYPE}[tipo]
            info.linkname = dados if tipo in ("link", "hard") else ""
            t.addfile(info)
    with open(tar, "rb") as f:
        sha = sha_de(f.read())
    with open(tar + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{sha}  {os.path.basename(tar)}\n")
    return sha


def membros(tar):
    with tarfile.open(tar) as t:
        return sorted(t.getnames())


def stream_falso(split, geracao="aaaaaaaaaaaa", n=2):
    """O manifesto e os `n` shards de um stream publicado, com bytes quaisquer."""
    nomes = [f"stream_{split}_{geracao}_{i}.npz" for i in range(n)]
    arq = {nome: f"{nome}".encode() for nome in nomes}
    arq[f"stream_{split}.json"] = json.dumps(nomes).encode()
    return arq


def shards_de(arq):
    return {n: sha_de(d) for n, d in arq.items() if n.startswith("stream_") and n.endswith(".npz")}


def relatorio(pasta, **chaves):
    os.makedirs(pasta, exist_ok=True)
    with open(os.path.join(pasta, "report.json"), "w", encoding="utf-8") as f:
        json.dump(chaves, f, indent=1)


def escrever_work(base, arquivos):
    os.makedirs(os.path.join(base, "work"), exist_ok=True)
    for nome, dados in arquivos.items():
        with open(os.path.join(base, "work", nome), "wb") as f:
            f.write(dados)


def lista(pasta):
    return sorted(os.listdir(pasta)) if os.path.isdir(pasta) else []


def com_teste(base):
    """Um work/ de um run completo: dev e teste publicados, a geração interrompida de cada um, e o resto."""
    arq = {}
    for split in ("val", "test"):
        arq.update(stream_falso(split))
        arq.update(stream_falso(split, "bbbbbbbbbbbb", 3))  # publicação interrompida: ninguém cita
        arq.pop(f"stream_{split}.json")
        arq.update(stream_falso(split))  # o manifesto cita a geração aaaa
        arq[f"stream_{split}_aaaaaaaaaaaa_0.npz.emb.npz"] = b"sobra"
        arq[f"stream_{split}.json.tmp123"] = b"[]"
    arq.update({"clips_pos_val.npz": b"v", "clips_pos_test.npz": b"t", "clips_sent_test.p0of3.npz": b"t",
                "feat_pos.npy": b"f", "stamp.json": b"{}", "split.json": b"{}", "provenance.json": b"{}"})
    escrever_work(base, arq)
    return arq


DEV_ESPERADO = ["clips_pos_val.npz", "feat_pos.npy", "provenance.json", "split.json", "stamp.json",
                "stream_val.json", "stream_val_aaaaaaaaaaaa_0.npz", "stream_val_aaaaaaaaaaaa_1.npz"]
TESTE_ESPERADO = ["clips_pos_test.npz", "clips_sent_test.p0of3.npz", "stream_test.json",
                  "stream_test_aaaaaaaaaaaa_0.npz", "stream_test_aaaaaaaaaaaa_1.npz"]


def test_sem_flags_de_cache_o_run_info_so_ganha_as_linhas_none(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base)
    assert r.returncode == 0, r.stderr
    linhas = run_info(base).splitlines()
    assert "cache: none" in linhas and "test_cache: none" in linhas and "WW_DEV_ONLY: " in linhas
    assert not [l for l in linhas if l.startswith(("cache_drop", "head:", "onnx:"))]
    assert etapas(base) == ["data", "gen", "gen", "gen", "feats", "train", "eval", "bench"]
    assert [c for c in chamadas(base) if c[1] == "cache"] == []  # sem WW_SAVE nem flag, sem consulta


def test_wwcache_poe_o_work_de_volta_antes_do_gen_e_empacota_so_no_save_do_run(tmp_path):
    base, origem, destino = (str(tmp_path / n) for n in ("run", "origem", "save"))
    montar(base)
    dev = stream_falso("val")
    arq = dict(dev, **{"stamp.json": b'{"word": "x"}', "clips_pos_val.npz": b"c", "feat_pos.npy": b"f"})
    os.makedirs(origem)
    sha = fazer_tar(os.path.join(origem, "work.tar"), arq)
    relatorio(origem, shards_sha256={"val": shards_de(dev)})
    antes = {n: open(os.path.join(origem, n), "rb").read() for n in lista(origem)}
    r = rodar(base, save=destino, cache=origem, dev_only=True)
    assert r.returncode == 0, r.stderr
    assert etapas(base) == ["data", "drop", "gen", "gen", "gen", "feats", "train", "eval", "bench"]
    for _, (work, _) in enumerate(snapshots(base)["gen"]):
        assert set(arq) <= set(work)  # o work/ restaurado já está lá antes do 1o gen
    with open(os.path.join(base, "work", "stamp.json"), "rb") as f:
        assert f.read() == b'{"word": "x"}'  # o stamp é o do cache, byte a byte
    texto = run_info(base)
    assert f"cache: restored {sha}" in texto and "test_cache: none" in texto and "cache_drop:" in texto
    assert {n: open(os.path.join(origem, n), "rb").read() for n in lista(origem)} == antes  # a origem não mudou
    assert membros(os.path.join(destino, "work.tar")) == sorted(arq)  # o pack é do run, na pasta dele
    assert "test.tar" not in lista(destino)


def test_wwsave_igual_a_pasta_restaurada_recusa(tmp_path):
    base, origem = str(tmp_path / "run"), str(tmp_path / "origem")
    montar(base)
    os.makedirs(origem)
    fazer_tar(os.path.join(origem, "work.tar"), {"stamp.json": b"{}"})
    antes = {n: open(os.path.join(origem, n), "rb").read() for n in lista(origem)}
    r = rodar(base, save=origem, cache=origem)
    assert r.returncode != 0 and any("FAILED" in l for l in stages(base))
    # a pasta restaurada fica como estava: nem o save() dos logs mexe nela
    assert {n: open(os.path.join(origem, n), "rb").read() for n in lista(origem)} == antes
    assert chamadas(base) == []


def test_wwsave_igual_a_qualquer_origem_recusa_antes_de_salvar(tmp_path):
    # A origem de cada flag (cache, test_cache, head) nunca é a pasta de save: nem pelo mesmo caminho, nem por
    # um link, nem por um caminho com `..`. A recusa vem antes de qualquer `save()`, também quando outra
    # flag já seria recusada (WW_TEST_CACHE com WW_DEV_ONLY): a origem fica byte a byte como estava.
    for flag in ("cache", "test_cache", "head"):
        for forma in ("igual", "alias", "com ..", "relativo"):
            for incompativel in (False, True):
                nome = f"{flag}-{forma.replace(' ', '')}-{int(incompativel)}"
                base, origem = str(tmp_path / f"run-{nome}"), str(tmp_path / f"origem-{nome}")
                montar(base)
                os.makedirs(origem)
                fazer_tar(os.path.join(origem, "work.tar"), {"stamp.json": b"{}"})
                fazer_tar(os.path.join(origem, "test.tar"), {"clips_pos_test.npz": b"t"})
                for n, d in (("head.pt", b"cabeca"), ("jabuti.onnx", b"onnx"), ("report.json", b"{}")):
                    with open(os.path.join(origem, n), "wb") as f:
                        f.write(d)
                antes = {n: open(os.path.join(origem, n), "rb").read() for n in lista(origem)}
                destino = {"igual": origem, "com ..": os.path.join(origem, "..", os.path.basename(origem)),
                           "alias": str(tmp_path / f"alias-{nome}"),
                           "relativo": os.path.relpath(origem, base)}[forma]
                if forma == "alias":
                    os.symlink(origem, destino)
                extra = {flag: origem}
                if incompativel:  # a recusa das flags incompatíveis chamava o save() antes de olhar a origem
                    outro = str(tmp_path / f"outro-{nome}")
                    os.makedirs(outro)
                    extra.update(dev_only=True, **({} if flag == "test_cache" else {"test_cache": outro}))
                r = rodar(base, save=destino, **extra)
                assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), nome
                assert "FAILED" in r.stderr, (nome, r.stderr)
                assert chamadas(base) == [], nome
                assert {n: open(os.path.join(origem, n), "rb").read() for n in lista(origem)} == antes, nome


def test_wwsave_igual_a_origem_sem_sinal_de_publicacao_recusa_pela_regra_da_origem(tmp_path):
    # A pasta da cabeça escolhida pode não ter stage.txt, run_info.txt nem tar: a regra do destino novo não a pega.
    # A regra da origem sim, pelo mesmo caminho, por um link e por um caminho com `..`: a pasta fica como estava.
    for forma in ("igual", "alias", "com .."):
        base, origem = str(tmp_path / f"run-{forma.replace(' ', '')}"), str(tmp_path / f"origem-{forma.replace(' ', '')}")
        montar(base)
        os.makedirs(origem)
        for n, d in (("head.pt", b"cabeca"), ("jabuti.onnx", b"onnx"), ("report.json", b"{}")):
            with open(os.path.join(origem, n), "wb") as f:
                f.write(d)
        antes = arvore(origem)
        destino = {"igual": origem, "com ..": os.path.join(origem, "..", os.path.basename(origem)),
                   "alias": str(tmp_path / f"alias-{forma.replace(' ', '')}")}[forma]
        if forma == "alias":
            os.symlink(origem, destino)
        r = rodar(base, save=destino, head=origem)
        assert r.returncode != 0 and "origem" in r.stderr and "FAILED" in r.stderr, (forma, r.stderr)
        assert chamadas(base) == [] and arvore(origem) == antes, forma


def test_pasta_da_execucao_que_e_origem_ou_destino_recusa_sem_escrever_nada(tmp_path):
    # A pasta da execução é também a da cabeça escolhida (e o save), com flags incompatíveis: a recusa apagava o
    # run_info.txt da origem e trocava o stage.txt dela. Não pode haver escrita nem remoção em qualquer pasta
    # que o run protege; o FAILED vai só para o stderr.
    for forma in ("caminho direto", "alias do destino", "alias da origem", "origem relativa", "dentro da origem",
                  "o save é a pasta da execução"):
        raiz = tmp_path / forma.replace(" ", "-")
        raiz.mkdir()
        outra, livre, alias = str(raiz / "outra"), str(raiz / "livre"), str(raiz / "alias")
        os.makedirs(outra)
        if forma == "dentro da origem":  # a pasta da execução está dentro da origem, e o save é outro
            dono = str(raiz / "origem")
            base = os.path.join(dono, "run")
        elif forma == "o save é a pasta da execução":  # sem origem: o destino é a própria pasta da execução
            dono = base = str(raiz / "run")
        else:  # a pasta da execução é a origem
            dono = base = str(raiz / "origem")
        montar(base)
        for n in ("run_info.txt", "stage.txt", "head.pt", "jabuti.onnx", "report.json", "notas.txt"):
            escrever(os.path.join(dono, n), "da origem " + n)
        os.symlink(dono, alias)
        incompativel = dict(dev_only=True, test_cache=outra)  # a recusa dessas flags vinha depois de apagar os registros
        extra = {"caminho direto": dict(save=dono, head=dono, **incompativel),
                 "alias do destino": dict(save=alias, head=dono, **incompativel),
                 "alias da origem": dict(save=dono, head=alias, **incompativel),
                 "origem relativa": dict(save=os.path.relpath(dono, base), head=os.path.relpath(dono, base), **incompativel),
                 "dentro da origem": dict(save=livre, head=dono),
                 "o save é a pasta da execução": dict(save=dono)}[forma]
        antes = arvore(str(raiz))
        r = rodar(base, **extra)
        assert r.returncode != 0 and "FAILED" in r.stderr, (forma, r.stderr)  # o FAILED, com o motivo, sai no stderr
        assert arvore(str(raiz)) == antes, forma  # nem um arquivo a mais, a menos ou trocado, em nenhuma pasta
        assert not os.path.exists(livre), forma
        assert not os.path.exists(os.path.join(base, "chamadas.txt")), forma  # o python não rodou


def test_work_tar_com_nome_de_teste_para_antes_de_extrair_em_todos_os_modos(tmp_path):
    for i, (small, dev) in enumerate(((False, False), (True, False), (False, True), (True, True))):
        base, origem, destino = (str(tmp_path / f"{n}{i}") for n in ("run", "origem", "save"))
        montar(base)
        os.makedirs(origem)
        fazer_tar(os.path.join(origem, "work.tar"), {"stamp.json": b"{}", "clips_pos_val.npz": b"c",
                                                     "stream_test_aaaaaaaaaaaa_0.npz": b"t"})
        r = rodar(base, small=small, save=destino, cache=origem, dev_only=dev)
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), (small, dev)
        assert "data" not in etapas(base), (small, dev)  # nada rodou depois da recusa
        assert lista(os.path.join(base, "work")) == [], (small, dev)  # nada foi extraído
        assert not [n for n in lista(destino) if "test" in n or n.endswith(".tar")], (small, dev)


def test_tar_com_link_ou_caminho_que_nao_e_plano_para_antes_de_extrair(tmp_path):
    # Um membro regular de nome comum vem antes: se algo for extraído antes da recusa, work/ não fica vazio.
    for flag, tar, bom in (("cache", "work.tar", "stamp.json"), ("test_cache", "test.tar", "clips_pos_test.npz")):
        alvo = "stream_test.json" if flag == "test_cache" else "notes.json"
        casos = {
            "link simbólico": [(alvo, "link", "/etc/hostname")],
            "link duro": [(alvo, "hard", bom)],
            "caminho com ..": [("../fora.txt", "arq", b"x")],
            "subpasta": [("sub/" + bom, "arq", b"x")],
            "pasta": [("sub", "dir", "")],
            # nome válido para o tar: só o tipo do cabeçalho é o que sobra para recusar
            "dispositivo chr": [(alvo, "chr", "")],
            "dispositivo blk": [(alvo, "blk", "")],
            "fifo": [(alvo, "fifo", "")],
        }
        for caso, ruim in casos.items():
            base, origem = str(tmp_path / f"run-{flag}-{caso}"), str(tmp_path / f"origem-{flag}-{caso}")
            montar(base)
            os.makedirs(origem)
            fazer_tar_com(os.path.join(origem, tar), [(bom, "arq", b"ok")] + ruim)
            r = rodar(base, **{flag: origem})
            assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), (flag, caso)
            assert "data" not in etapas(base), (flag, caso)
            assert lista(os.path.join(base, "work")) == [], (flag, caso)  # nada foi extraído
            assert not os.path.lexists(os.path.join(base, "fora.txt")), (flag, caso)


def arvore(pasta):
    """`{caminho relativo: bytes}` de tudo o que está sob a pasta (vazio se ela não existe)."""
    out = {}
    for raiz, _, nomes in os.walk(pasta):
        for n in nomes:
            caminho = os.path.join(raiz, n)
            with open(caminho, "rb") as f:
                out[os.path.relpath(caminho, pasta)] = f.read()
    return out


def test_um_tar_recusado_ao_lado_de_um_bom_nao_deixa_nada_em_work(tmp_path):
    # O work.tar é bom; o test.tar não é. Nada do work.tar pode ficar em work/: os dois são conferidos antes
    # de o work.tar ser extraído. O work/ que já existia fica byte a byte como estava.
    dev, teste = stream_falso("val"), stream_falso("test")
    bom_dev = dict(dev, **{"stamp.json": b'{"word": "x"}', "clips_pos_val.npz": b"c"})
    bom_teste = dict(teste, **{"clips_pos_test.npz": b"t"})

    def r0_de(pasta, tipo):
        os.makedirs(pasta)
        tar = os.path.join(pasta, "test.tar")
        relatorio(pasta, shards_sha256={"test": shards_de(teste)})
        if tipo == "link":
            fazer_tar_com(tar, [("clips_pos_test.npz", "arq", b"t"), ("stream_test.json", "link", "/etc/hostname")])
        elif tipo == "sha256 errado":
            fazer_tar(tar, bom_teste)
            with open(tar + ".sha256", "w", encoding="utf-8") as f:
                f.write("0" * 64 + "  test.tar\n")
        elif tipo == "ilegível":
            with open(tar, "wb") as f:
                f.write(b"isto nao e um tar" * 100)
            with open(tar + ".sha256", "w", encoding="utf-8") as f:
                f.write(sha_de(b"isto nao e um tar" * 100) + "  test.tar\n")
        elif tipo == "bom":
            fazer_tar(tar, bom_teste)
        # "ausente": a pasta não tem test.tar

    for tipo in ("link", "sha256 errado", "ilegível", "ausente", "bom"):
        base, origem, r0 = (str(tmp_path / f"{n}-{tipo}") for n in ("run", "origem", "r0"))
        montar(base)
        escrever_work(base, {"keep.bin": b"antes"})
        os.makedirs(origem)
        fazer_tar(os.path.join(origem, "work.tar"), bom_dev)
        relatorio(origem, shards_sha256={"val": shards_de(dev)})
        r0_de(r0, tipo)
        antes = arvore(os.path.join(base, "work"))
        r = rodar(base, cache=origem, test_cache=r0)
        if tipo == "bom":  # o controle: os dois tars bons entram, e o que já estava em work/ fica
            assert r.returncode == 0, r.stderr
            assert set(bom_dev) | set(bom_teste) | {"keep.bin"} <= set(arvore(os.path.join(base, "work")))
            continue
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), tipo
        assert "data" not in etapas(base), tipo
        assert arvore(os.path.join(base, "work")) == antes, tipo
        assert not os.path.exists(os.path.join(base, "work", "stamp.json")), tipo


def test_manifesto_do_dev_que_cita_shard_de_teste_nao_poe_o_teste_no_work_tar(tmp_path):
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    teste = stream_falso("test")
    arq = dict(teste, **{"clips_pos_val.npz": b"v",
                         "stream_val.json": json.dumps(sorted(n for n in teste if n.endswith(".npz"))).encode()})
    escrever_work(base, arq)
    r = rodar(base, save=destino)
    assert r.returncode == 0, r.stderr
    assert membros(os.path.join(destino, "work.tar")) == ["clips_pos_val.npz"]  # o manifesto do dev não publica nada
    assert membros(os.path.join(destino, "test.tar")) == sorted(teste)


def test_wwtestcache_com_small_ou_dev_only_falha_antes_de_desempacotar(tmp_path):
    for i, (small, dev) in enumerate(((True, False), (False, True), (True, True))):
        base, r0 = str(tmp_path / f"run{i}"), str(tmp_path / f"r0{i}")
        montar(base)
        os.makedirs(r0)
        fazer_tar(os.path.join(r0, "test.tar"), {n: b"t" for n in TESTE_ESPERADO})
        r = rodar(base, small=small, test_cache=r0, dev_only=dev)
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), (small, dev)
        assert chamadas(base) == [] and lista(os.path.join(base, "work")) == [], (small, dev)


def test_execucao_completa_empacota_o_dev_no_work_tar_e_o_teste_no_test_tar(tmp_path):
    # A publicação interrompida de cada split deixou geração sem referência, `.emb.npz` e o
    # temporário do manifesto: nada disso entra nos dois tars, e cada tar tem só o que é dele.
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    com_teste(base)
    r = rodar(base, save=destino)
    assert r.returncode == 0, r.stderr
    assert membros(os.path.join(destino, "work.tar")) == DEV_ESPERADO
    assert membros(os.path.join(destino, "test.tar")) == TESTE_ESPERADO
    for tar in ("work.tar", "test.tar"):
        with open(os.path.join(destino, tar), "rb") as f:
            assert open(os.path.join(destino, tar + ".sha256")).read().split()[0] == sha_de(f.read())
    assert not [n for n in lista(destino) if n.endswith(".tmp")]
    assert stages(base)[-1].endswith("ALLDONE")


def test_sample_que_falha_nao_perde_o_pack_do_fim(tmp_path):
    # O pack do fim vem logo depois do eval: o sample só lê o shard 0, e o cache já está guardado.
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    escrever_work(base, stream_falso("val"))
    r = rodar(base, save=destino, fail="export_tflite.py sample out/check.wav")
    assert r.returncode != 0 and any("FAILED" in l for l in stages(base))
    assert membros(os.path.join(destino, "work.tar")) == sorted(stream_falso("val"))
    assert "sample" in [c[1] for c in todas_chamadas(base) if len(c) > 1]


def test_cache_v1_de_arquivo_unico_vai_para_o_tar_certo(tmp_path):
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    escrever_work(base, {"stream_val.npz": b"v1", "stream_test.npz": b"v1t", "feat_pos.npy": b"f"})
    r = rodar(base, save=destino)
    assert r.returncode == 0, r.stderr
    assert membros(os.path.join(destino, "work.tar")) == ["feat_pos.npy", "stream_val.npz"]
    assert membros(os.path.join(destino, "test.tar")) == ["stream_test.npz"]


def test_smoke_e_dev_only_passam_as_flags_e_nao_deixam_nome_de_teste(tmp_path):
    for i, (small, dev) in enumerate(((True, False), (False, True), (True, True))):
        base, destino = str(tmp_path / f"run{i}"), str(tmp_path / f"save{i}")
        montar(base)
        com_teste(base)
        r = rodar(base, small=small, save=destino, dev_only=dev)
        assert r.returncode == 0, (small, dev, r.stderr)
        for c in chamadas(base):  # toda chamada do ww.py, as consultas do script também
            assert ("--small" in c) == small and ("--dev-only" in c) == dev, c
        assert "test.tar" not in lista(destino) and "test.tar.sha256" not in lista(destino)
        assert membros(os.path.join(destino, "work.tar")) == DEV_ESPERADO
        assert not [n for n in lista(destino) if "_test" in n or n.startswith("stream_test")]


def test_bench_roda_depois_do_eval_e_antes_do_sample_e_o_save_leva_o_manifesto_e_o_json(tmp_path):
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    r = rodar(base, save=destino)
    assert r.returncode == 0, r.stderr
    ordem = [c[1] for c in todas_chamadas(base) if len(c) > 1]
    assert ordem.index("eval") < ordem.index("bench") < ordem.index("sample") and ordem.count("bench") == 1
    etapa = [l.split()[1] for l in stages(base)]
    assert etapa.index("eval") < etapa.index("bench") < etapa.index("sample")
    assert {"wake.json", "bench.json", "bench.log"} <= set(lista(destino))
    assert open(os.path.join(destino, "wake.json"), "rb").read() == b"novo\n"


def test_bench_passa_o_small_e_o_dev_only_e_roda_em_toda_execucao(tmp_path):
    for i, (small, dev) in enumerate(((False, False), (True, False), (False, True), (True, True))):
        base = str(tmp_path / f"run{i}")
        montar(base)
        r = rodar(base, small=small, dev_only=dev)
        assert r.returncode == 0, (small, dev, r.stderr)
        bench = [c for c in chamadas(base) if c[1] == "bench"]
        assert len(bench) == 1 and ("--small" in bench[0]) == small and ("--dev-only" in bench[0]) == dev, bench


def test_bench_nao_roda_se_o_eval_falha(tmp_path):
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    r = rodar(base, save=destino, fail="ww.py eval")
    assert r.returncode != 0
    assert "bench" not in [c[1] for c in todas_chamadas(base) if len(c) > 1]
    assert not {"wake.json", "bench.json", "bench.log"} & set(lista(destino))


def test_bench_que_falha_guarda_o_pack_do_fim_e_o_log_e_nao_publica_o_json(tmp_path):
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    montar_artefatos(base)
    escrever_work(base, stream_falso("val"))
    # os dois arquivos de um run anterior estão em out/: sem registro deste run, nada sai
    for n in ("wake.json", "bench.json"):
        escrever(os.path.join(base, "out", n), "de antes")
    r = rodar(base, save=destino, fail="ww.py bench")
    assert r.returncode != 0 and any("FAILED" in l for l in stages(base))
    assert membros(os.path.join(destino, "work.tar")) == sorted(stream_falso("val"))
    assert "bench.log" in lista(destino) and not {"wake.json", "bench.json"} & set(lista(destino))
    assert "sample" not in [c[1] for c in todas_chamadas(base) if len(c) > 1]


def test_bench_que_falha_guarda_no_pack_do_fim_os_streams_que_o_eval_publicou(tmp_path):
    # Os streams nascem no eval (dev em train, teste em eval), não antes do run: só o pack do fim, que vem logo
    # depois do eval e antes do bench, os leva para o cache. Mover o bench para antes dele perde o teste.
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    montar_artefatos(base)
    escrever_work(base, {"stamp.json": b"{}"})
    dev, teste = stream_falso("val"), stream_falso("test")
    linhas = "".join(f"printf '%s' '{d.decode()}' > work/{n}\n" for n, d in {**dev, **teste}.items())
    escrever(os.path.join(base, "bin", "depois_eval"), "#!/usr/bin/env bash\n" + linhas)
    r = rodar(base, save=destino, fail="ww.py bench")
    assert r.returncode != 0 and any("FAILED" in l for l in stages(base))
    assert set(dev) <= set(membros(os.path.join(destino, "work.tar")))
    assert set(teste) <= set(membros(os.path.join(destino, "test.tar")))


def test_sample_pega_o_fixture_no_smoke_e_some_no_dev_only(tmp_path):
    esperado = {(True, False): True, (True, True): True, (False, True): False, (False, False): False}
    for i, ((small, dev), com_flag) in enumerate(esperado.items()):
        base = str(tmp_path / f"run{i}")
        montar(base)
        r = rodar(base, small=small, dev_only=dev)
        assert r.returncode == 0, r.stderr
        sample = [c for c in todas_chamadas(base) if c[:2] == ["export_tflite.py", "sample"]]
        if dev and not small:
            assert sample == [], (small, dev)  # sem teste e sem fixture, não há áudio para o check
        else:
            assert len(sample) == 1 and ("--small" in sample[0]) == com_flag, (small, dev, sample)


def test_wwtestcache_poe_os_arquivos_do_teste_em_work_antes_do_eval(tmp_path):
    base, r0 = str(tmp_path / "run"), str(tmp_path / "r0")
    montar(base)
    teste = stream_falso("test")
    teste.update({"clips_pos_test.npz": b"t"})
    os.makedirs(r0)
    sha = fazer_tar(os.path.join(r0, "test.tar"), teste)
    relatorio(r0, shards_sha256={"val": {}, "test": shards_de(teste)})
    r = rodar(base, test_cache=r0)
    assert r.returncode == 0, r.stderr
    assert set(teste) <= set(snapshots(base)["eval"][0][0])
    assert f"test_cache: restored {sha}" in run_info(base) and "cache: none" in run_info(base)
    # o shard restaurado difere do que o report da R0 lista: FAILED, e o eval não roda
    base2 = str(tmp_path / "run2")
    montar(base2)
    relatorio(r0, shards_sha256={"val": {}, "test": {n: "0" * 64 for n in shards_de(teste)}})
    r = rodar(base2, test_cache=r0)
    assert r.returncode != 0 and any("FAILED" in l for l in stages(base2))
    assert "eval" not in etapas(base2) and "data" not in etapas(base2)  # o tar é conferido antes de extrair


def test_wwcache_confere_os_shards_do_dev_e_do_fixture_antes_do_eval(tmp_path):
    # O fixture só é exigido no smoke, onde o report da origem lista o dev e o fixture.
    dev, fixture = stream_falso("val"), stream_falso("fixture")
    for split, small in (("val", False), ("fixture", True)):
        for certo in (True, False):
            base, origem = str(tmp_path / f"run{split}{certo}"), str(tmp_path / f"origem{split}{certo}")
            montar(base)
            arq = dict(dev, **fixture) if small else dict(dev)
            os.makedirs(origem)
            fazer_tar(os.path.join(origem, "work.tar"), dict(arq, **{"stamp.json": b"{}"}))
            listas = {"val": shards_de(dev), **({"fixture": shards_de(fixture)} if small else {})}
            if not certo:
                listas[split] = {n: "0" * 64 for n in listas[split]}
            relatorio(origem, shards_sha256=listas)
            r = rodar(base, small=small, cache=origem, dev_only=True)
            if certo:
                assert r.returncode == 0 and "eval" in etapas(base), (split, r.stderr)
            else:
                assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), split
                assert "eval" not in etapas(base) and "data" not in etapas(base), split  # o tar, antes de extrair


def test_cache_parcial_com_sha_valido_no_tar_para_antes_do_eval(tmp_path):
    # O tar passa na lista e no .sha256 dele, e cada shard que sobrou tem o hash do report. O que falta
    # é a lista: manifesto ausente, shard ausente, lista truncada e ordem trocada. O report da origem lista os quatro.
    for flag, split, tar in (("cache", "val", "work.tar"), ("test_cache", "test", "test.tar")):
        completo = stream_falso(split, n=3)
        nomes = json.loads(completo[f"stream_{split}.json"])
        casos = {
            "sem manifesto": {n: completo[n] for n in nomes},
            "sem um shard": {k: v for k, v in completo.items() if k != nomes[2]},
            "lista truncada": dict({n: completo[n] for n in nomes[:2]},
                                   **{f"stream_{split}.json": json.dumps(nomes[:2]).encode()}),
            # os mesmos shards, cada um com o hash do report, no manifesto em outra ordem
            "ordem trocada": dict(completo, **{f"stream_{split}.json": json.dumps(nomes[::-1]).encode()}),
        }
        for caso, arq in casos.items():
            base, origem = str(tmp_path / f"run-{flag}-{caso}"), str(tmp_path / f"origem-{flag}-{caso}")
            montar(base)
            os.makedirs(origem)
            fazer_tar(os.path.join(origem, tar), dict(arq, **{"stamp.json": b"{}"} if flag == "cache" else {}))
            relatorio(origem, shards_sha256={split: shards_de(completo)})
            r = rodar(base, dev_only=(flag == "cache"), **{flag: origem})
            assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), (flag, caso)
            assert "eval" not in etapas(base) and "data" not in etapas(base), (flag, caso)


def test_tar_que_nao_traz_o_stream_do_report_para_antes_do_data_mesmo_com_o_work_cheio(tmp_path):
    # O tar passa na lista de membros e no .sha256 dele; falta um shard que o manifesto cita. O work/ já tem
    # o stream inteiro (o que o `verify` do fim conferiria e aprovaria): a conferência é a do que o tar traz.
    for flag, split, tar in (("cache", "val", "work.tar"), ("test_cache", "test", "test.tar")):
        completo = stream_falso(split, n=3)
        nomes = json.loads(completo[f"stream_{split}.json"])
        base, origem = str(tmp_path / f"run-{flag}"), str(tmp_path / f"origem-{flag}")
        montar(base)
        escrever_work(base, dict(completo, **{"keep.bin": b"antes"}))
        os.makedirs(origem)
        sem_um = {k: v for k, v in completo.items() if k != nomes[2]}
        fazer_tar(os.path.join(origem, tar), dict(sem_um, **{"stamp.json": b"{}"} if flag == "cache" else {}))
        relatorio(origem, shards_sha256={split: shards_de(completo)})
        antes = arvore(os.path.join(base, "work"))
        r = rodar(base, dev_only=(flag == "cache"), **{flag: origem})
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), flag
        assert "data" not in etapas(base) and "eval" not in etapas(base), flag
        assert arvore(os.path.join(base, "work")) == antes, flag


def test_shard_base_a_mais_no_tar_para_antes_do_data_com_o_work_identico(tmp_path):
    # O tar traz o manifesto e os shards que o report lista, com os hashes certos, e mais um shard base de outra
    # geração. Antes do gate, ele ia para work/ e o eval de teste o lia. Um tar de cada tipo; o work/ não muda.
    for flag, split, tar in (("cache", "val", "work.tar"), ("test_cache", "test", "test.tar")):
        completo = stream_falso(split)
        arq = dict(completo, **{"stamp.json": b"{}"} if flag == "cache" else {})
        for caso, nome in (("outra geração", f"stream_{split}_bbbbbbbbbbbb_0.npz"),
                           ("embeddings", f"stream_{split}_aaaaaaaaaaaa_0.npz.emb.npz")):
            base, origem = str(tmp_path / f"run-{flag}-{caso}"), str(tmp_path / f"origem-{flag}-{caso}")
            montar(base)
            escrever_work(base, {"keep.bin": b"antes"})
            os.makedirs(origem)
            fazer_tar(os.path.join(origem, tar), dict(arq, **{nome: b"a mais"}))
            relatorio(origem, shards_sha256={split: shards_de(completo)})
            antes = arvore(os.path.join(base, "work"))
            r = rodar(base, dev_only=(flag == "cache"), **{flag: origem})
            assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), (flag, caso)
            assert nome in r.stderr, (flag, caso, r.stderr)
            assert "data" not in etapas(base) and "eval" not in etapas(base), (flag, caso)
            assert arvore(os.path.join(base, "work")) == antes, (flag, caso)
        # o controle: o mesmo tar sem o que sobra passa e alcança o data
        base, origem = str(tmp_path / f"run-{flag}-ok"), str(tmp_path / f"origem-{flag}-ok")
        montar(base)
        os.makedirs(origem)
        fazer_tar(os.path.join(origem, tar), arq)
        relatorio(origem, shards_sha256={split: shards_de(completo)})
        rodar(base, dev_only=(flag == "cache"), **{flag: origem})
        assert "data" in etapas(base), flag


def test_wwcache_exige_o_val_no_report_e_recusa_o_v1(tmp_path):
    # O tar não traz stream de val e o report não o lista: o eval montaria e pontuaria outro stream. Parar.
    # O v1 (o report lista `val: {}`) tem o arquivo único no tar, mas sem hash por shard, e o `drop` o apagaria.
    base_arq = {"stamp.json": b"{}", "clips_pos_val.npz": b"c"}
    casos = {
        "report sem shards": (base_arq, {}),
        "report só com o fixture": (base_arq, {"fixture": {}}),
        "v1 no report, sem o arquivo no tar": (base_arq, {"val": {}}),
        "v1 no report e no tar": (dict(base_arq, **{"stream_val.npz": b"v1"}), {"val": {}}),
    }
    for i, (caso, (arq, shards)) in enumerate(casos.items()):
        base, origem = str(tmp_path / f"run{i}"), str(tmp_path / f"origem{i}")
        montar(base)
        os.makedirs(origem)
        fazer_tar(os.path.join(origem, "work.tar"), arq)
        relatorio(origem, shards_sha256=shards)
        r = rodar(base, cache=origem, dev_only=True)
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), caso
        assert "eval" not in etapas(base) and "data" not in etapas(base), caso
        assert "v1" in r.stderr or "não lista" in r.stderr, (caso, r.stderr)


def test_o_que_o_data_ou_o_gen_mexem_em_work_ainda_para_antes_do_eval(tmp_path):
    # O tar já foi conferido antes de extrair; depois dele o data, o drop e o gen podem trocar um shard.
    dev, teste = stream_falso("val"), stream_falso("test")
    for flag, tar, arq, shards, alvo in (("cache", "work.tar", dev, {"val": shards_de(dev)}, "stream_val_aaaaaaaaaaaa_1.npz"),
                                         ("test_cache", "test.tar", teste, {"test": shards_de(teste)}, "stream_test_aaaaaaaaaaaa_0.npz")):
        for hook in ("depois_data", "depois_gen"):
            base, origem = str(tmp_path / f"run-{flag}-{hook}"), str(tmp_path / f"origem-{flag}-{hook}")
            montar(base)
            os.makedirs(origem)
            fazer_tar(os.path.join(origem, tar), dict(arq, **{"stamp.json": b"{}"} if flag == "cache" else {}))
            relatorio(origem, shards_sha256=shards)
            escrever(os.path.join(base, "bin", hook), f"#!/usr/bin/env bash\necho trocado > work/{alvo}\n")
            r = rodar(base, dev_only=(flag == "cache"), **{flag: origem})
            assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), (flag, hook)
            assert "eval" not in etapas(base) and "data" in etapas(base), (flag, hook)


def test_wwhead_nao_treina_copia_a_cabeca_e_confere_o_report(tmp_path):
    nome = "jabuti"  # o nome da palavra padrão (words/jabuti.json)
    cab, onnx = b"cabeca escolhida", b"onnx escolhido"
    escolhida = str(tmp_path / "escolhida")
    os.makedirs(escolhida)
    for n, d in (("head.pt", cab), (f"{nome}.onnx", onnx), ("melspectrogram.onnx", b"m"), ("embedding_model.onnx", b"e")):
        with open(os.path.join(escolhida, n), "wb") as f:
            f.write(d)
    relatorio(escolhida, head_sha256=sha_de(cab), onnx_sha256=sha_de(onnx))
    base = str(tmp_path / "run")
    montar(base)
    r = rodar(base, head=escolhida)
    assert r.returncode == 0, r.stderr
    assert "train" not in etapas(base) and "eval" in etapas(base)
    with open(os.path.join(base, "out", "head.pt"), "rb") as f:
        assert f.read() == cab
    with open(os.path.join(base, "out", f"{nome}.onnx"), "rb") as f:
        assert f.read() == onnx
    assert "melspectrogram.onnx" not in lista(os.path.join(base, "out"))
    assert f"head: {sha_de(cab)}" in run_info(base) and f"onnx: {sha_de(onnx)}" in run_info(base)
    # a cabeça ou o ONNX do report não bate com o arquivo copiado: FAILED antes do eval
    for chave in ("head_sha256", "onnx_sha256"):
        dados = {"head_sha256": sha_de(cab), "onnx_sha256": sha_de(onnx), chave: "0" * 64}
        relatorio(escolhida, **dados)
        base2 = str(tmp_path / f"run_{chave}")
        montar(base2)
        r = rodar(base2, head=escolhida)
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base2)), chave
        assert "eval" not in etapas(base2), chave


def test_extracao_que_falha_sozinha_termina_em_failed_antes_do_data(tmp_path):
    # A lista dos membros e o .sha256 passam; só o `tar -xf` falha. Um tar por flag.
    real = shutil.which("tar")
    dev, teste = stream_falso("val"), stream_falso("test")
    for flag, tar, arq, shards in (("cache", "work.tar", dict(dev, **{"stamp.json": b"{}", "clips_pos_val.npz": b"c"}), {"val": shards_de(dev)}),
                                   ("test_cache", "test.tar", dict(teste, **{"clips_pos_test.npz": b"t"}), {"test": shards_de(teste)})):
        base, origem = str(tmp_path / f"run-{flag}"), str(tmp_path / f"origem-{flag}")
        montar(base)
        os.makedirs(origem)
        fazer_tar(os.path.join(origem, tar), arq)
        relatorio(origem, shards_sha256=shards)  # o tar passa também na conferência contra o report
        escrever(os.path.join(base, "bin", "tar"),
                 "#!/usr/bin/env bash\ncase \" $* \" in *\" -xf \"*) echo 'a extração falhou' >&2; exit 2;; esac\n"
                 "exec %s \"$@\"\n" % real)
        r = rodar(base, **{flag: origem})
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), flag
        assert not stages(base)[-1].endswith("ALLDONE") and "data" not in etapas(base), flag
        # o controle: sem o stub o mesmo tar passa a lista, o .sha256 e a extração
        base2 = str(tmp_path / f"run2-{flag}")
        montar(base2)
        rodar(base2, **{flag: origem})
        assert "data" in etapas(base2), flag  # o controle alcança o data: só o `tar -xf` do stub falha


def test_sha256_errado_do_tar_para_antes_do_data_com_manifesto_e_report_certos(tmp_path):
    # O par tar–report é bom: o manifesto, os shards e os hashes do report batem. Só o .sha256 ao lado do tar é
    # outro. Sem esse par, o gate recusa antes por falta de report, e a conferência do sha256 nunca é exercida.
    for flag, split, tar in (("cache", "val", "work.tar"), ("test_cache", "test", "test.tar")):
        completo = stream_falso(split)
        arq = dict(completo, **{"stamp.json": b"{}"} if flag == "cache" else {})
        base, origem = str(tmp_path / f"run-{flag}"), str(tmp_path / f"origem-{flag}")
        montar(base)
        escrever_work(base, {"keep.bin": b"antes"})
        os.makedirs(origem)
        fazer_tar(os.path.join(origem, tar), arq)
        relatorio(origem, shards_sha256={split: shards_de(completo)})
        # o controle: com o .sha256 certo o mesmo par passa e alcança o data
        ctrl = str(tmp_path / f"run-ctrl-{flag}")
        montar(ctrl)
        rodar(ctrl, dev_only=(flag == "cache"), **{flag: origem})
        assert "data" in etapas(ctrl), flag
        with open(os.path.join(origem, tar + ".sha256"), "w", encoding="utf-8") as f:
            f.write("0" * 64 + f"  {tar}\n")
        antes = arvore(os.path.join(base, "work"))
        r = rodar(base, dev_only=(flag == "cache"), **{flag: origem})
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), flag
        assert f"sha256 de {origem}/{tar} não confere" in r.stderr, (flag, r.stderr)
        assert "data" not in etapas(base) and "eval" not in etapas(base), flag
        assert arvore(os.path.join(base, "work")) == antes, flag


def test_tar_que_escreve_um_prefixo_e_falha_nao_deixa_o_temporario_no_destino(tmp_path):
    # O `tar -cf` escreve bytes no `<tar>.tmp` e falha: o temporário não pode ficar no destino. Um tar de cada tipo.
    real = shutil.which("tar")
    for tar in ("work.tar", "test.tar"):
        base, destino = str(tmp_path / f"run-{tar}"), str(tmp_path / f"save-{tar}")
        montar(base)
        escrever_work(base, dict(stream_falso("val"), **dict(stream_falso("test"), **{"stamp.json": b"{}"})))
        # só falha o tar que se pede: o outro roda de verdade
        escrever(os.path.join(base, "bin", "tar"),
                 "#!/usr/bin/env bash\nif [ \"$1\" = -cf ] && [ \"${2##*/}\" = \"%s.tmp\" ]; then\n"
                 "  printf 'prefixo do tar' > \"$2\"; echo 'tar quebrou no meio' >&2; exit 2\nfi\nexec %s \"$@\"\n" % (tar, real))
        r = rodar(base, save=destino)
        assert r.returncode != 0 and any("FAILED" in l for l in stages(base)), tar
        assert "tar quebrou no meio" in r.stderr, (tar, r.stderr)
        assert not [n for n in lista(destino) if n.endswith(".tmp")], (tar, lista(destino))
        assert tar not in lista(destino) and tar + ".sha256" not in lista(destino), tar


def test_rename_do_tar_que_falha_nao_deixa_o_temporario_no_destino(tmp_path):
    # O tar fica inteiro em `<tar>.tmp` e o `mv` para o nome final falha: o temporário também não fica.
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    escrever_work(base, {"stamp.json": b"{}"})
    escrever(os.path.join(base, "bin", "mv"),
             "#!/usr/bin/env bash\ncase \"$*\" in *.tar.tmp*) echo 'mv falhou' >&2; exit 1;; esac\nexec %s \"$@\"\n" % shutil.which("mv"))
    r = rodar(base, save=destino)
    assert r.returncode != 0 and any("FAILED" in l for l in stages(base))
    assert "mv falhou" in r.stderr, r.stderr
    assert not [n for n in lista(destino) if n.endswith(".tmp")] and "work.tar" not in lista(destino), lista(destino)


def test_falha_de_pack_ou_de_unpack_termina_em_failed(tmp_path):
    # pack: o tar falha
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    escrever_work(base, {"stamp.json": b"{}"})
    escrever(os.path.join(base, "bin", "tar"), "#!/usr/bin/env bash\necho 'tar quebrou' >&2\nexit 2\n")
    r = rodar(base, save=destino)
    assert r.returncode != 0 and any("FAILED" in l for l in stages(base))
    assert not stages(base)[-1].endswith("ALLDONE")
    # unpack: o tar do cache está corrompido, mas o .sha256 ao lado bate com ele
    base2, origem = str(tmp_path / "run2"), str(tmp_path / "origem")
    montar(base2)
    os.makedirs(origem)
    with open(os.path.join(origem, "work.tar"), "wb") as f:
        f.write(b"isto nao e um tar" * 100)
    with open(os.path.join(origem, "work.tar.sha256"), "w", encoding="utf-8") as f:
        f.write(sha_de(b"isto nao e um tar" * 100) + "  work.tar\n")
    r = rodar(base2, cache=origem)
    assert r.returncode != 0 and any("FAILED" in l for l in stages(base2)) and "data" not in etapas(base2)
    # a pasta do cache não tem work.tar
    base4 = str(tmp_path / "run4")
    montar(base4)
    r = rodar(base4, cache=str(tmp_path / "vazia"))
    assert r.returncode != 0 and "data" not in etapas(base4)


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


# ---------------------------------------------------------------- R1 e R2 (T25)
def nomes_das_etapas(base):
    return [linha.split(" ", 1)[1] for linha in stages(base)]


def test_wwmine_roda_o_mine_entre_o_feats_e_o_train_e_publica_o_log(tmp_path):
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    r = rodar(base, save=destino, mine=True, mine_head=str(tmp_path / "head.pt"))
    assert r.returncode == 0, r.stderr
    assert etapas(base) == ["data", "gen", "gen", "gen", "feats", "mine", "train", "eval", "bench"]
    nomes = nomes_das_etapas(base)
    assert nomes[nomes.index("mine") + 1] == "train"
    assert "mine.log" in lista(destino)
    assert "WW_MINE: 1" in run_info(base).splitlines()


def test_mine_que_falha_para_antes_do_train_e_publica_o_log(tmp_path):
    base, destino = str(tmp_path / "run"), str(tmp_path / "save")
    montar(base)
    r = rodar(base, save=destino, mine=True, fail="ww.py mine")
    assert r.returncode != 0 and any("FAILED" in l for l in stages(base))
    assert "train" not in etapas(base) and "mine.log" in lista(destino)


def test_sem_wwmine_igual_a_1_nao_ha_mine_e_o_run_info_registra_as_duas_variaveis(tmp_path):
    for valor in (None, "0"):
        base = str(tmp_path / f"run{valor}")
        montar(base)
        r = rodar(base, mine=valor, musan_train=True)
        assert r.returncode == 0, r.stderr
        assert "mine" not in etapas(base) and "mine" not in nomes_das_etapas(base)
        linhas = run_info(base).splitlines()
        assert f"WW_MINE: {valor or ''}" in linhas and "WW_MUSAN_TRAIN: 1" in linhas


def test_chamada_da_t27_sobre_a_r2_vencedora_nao_minera_nem_treina_e_confere_tudo_antes_do_eval(
        tmp_path, monkeypatch):
    # A T27 sobre a R2: WW_CACHE e WW_HEAD na pasta da R2, WW_TEST_CACHE na da R0, as variáveis da R2 e sem
    # WW_DEV_ONLY. O work/ da R2 tem registros de verdade, e o `drop` também é o de verdade.
    import numpy as np
    sys.path.insert(0, RAIZ)
    import ww
    r2, r0, base, obra = (str(tmp_path / n) for n in ("r2", "r0", "run", "obra"))
    minou = str(tmp_path / "cabeca_que_minerou.pt")
    with open(minou, "wb") as f:
        f.write(b"cabeca que minerou")
    monkeypatch.setattr(ww, "ROOT", obra)
    monkeypatch.setenv("WW_MINE_HEAD", minou)
    monkeypatch.delenv("WW_MLS_TRAIN_FILES", raising=False)
    os.makedirs(os.path.join(obra, "work"))
    ww.check_stamp(ww.WORD, False)
    with open(ww.path("work", "split.json"), "w", encoding="utf-8") as f:
        json.dump({"train_readers": [1], "val": {"readers": [9], "musan": []},
                   "test": {"readers": [8], "musan": []}}, f)
    for k in ("speech", "sent", "noise", "mined"):
        np.save(ww.path("work", f"feat_{k}.npy"), np.full((2, 16, 96), len(k), np.float16))
    ww.record_files(["feat_speech.npy", "feat_sent.npy", "feat_noise.npy", "feat_mined.npy"], False)
    dev = stream_falso("val")
    escrever_work(obra, dev)
    ww.record_stream("val", [ww.path("work", n) for n in dev if n.endswith(".npz")], False)
    arq = {}
    for n in os.listdir(ww.path("work")):
        with open(ww.path("work", n), "rb") as f:
            arq[n] = f.read()
    os.makedirs(r2)
    fazer_tar(os.path.join(r2, "work.tar"), arq)
    cab, onnx = b"cabeca da r2", b"onnx da r2"
    for n, d in (("head.pt", cab), ("jabuti.onnx", onnx)):
        with open(os.path.join(r2, n), "wb") as f:
            f.write(d)
    relatorio(r2, shards_sha256={"val": shards_de(dev)}, head_sha256=sha_de(cab), onnx_sha256=sha_de(onnx))
    teste = stream_falso("test")
    os.makedirs(r0)
    fazer_tar(os.path.join(r0, "test.tar"), teste)
    relatorio(r0, shards_sha256={"val": shards_de(dev), "test": shards_de(teste)})
    montar(base)
    monkeypatch.setenv("STUB_REAL_DROP", "1")
    r = rodar(base, cache=r2, head=r2, test_cache=r0, mine=True, mine_head=minou)
    assert r.returncode == 0, r.stderr
    assert "mine" not in etapas(base) and "train" not in etapas(base)
    with open(os.path.join(base, "drop.log"), encoding="utf-8") as f:
        assert "cache_drop: \n" in f.read()  # o drop de verdade rodou, e o cache_drop ficou vazio
    assert [l for l in run_info(base).splitlines() if l.startswith("cache_drop:")] == ["cache_drop: "]
    assert {"feat_mined.npy", "feat_speech.npy"} <= set(snapshots(base)["eval"][0][0])
    assert set(teste) <= set(snapshots(base)["eval"][0][0])  # o teste da R0 está em work/ antes do eval
    # as três conferências de hash vêm antes do eval, todas contra o report.json da pasta da própria flag
    feitas = [c[1:] for c in chamadas(base)]
    i = feitas.index(["eval"])
    for alvo in (["cache", "verify", "dev", r2], ["cache", "verify", "test", r0], ["cache", "verify", "head", r2]):
        assert feitas.index(alvo) < i, alvo


# ---------------------------------------------------------------- Common Voice e clonagem (T26 / T27)
SETUP_SH = os.path.join(RAIZ, "colab", "setup.sh")


def test_setup_sh_tem_sintaxe_valida():
    r = subprocess.run(["bash", "-n", SETUP_SH], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_run_info_registra_ww_cv_e_ww_clone(tmp_path):
    base = str(tmp_path)
    montar(base)
    r = rodar(base, cv=True, clone=True)
    assert r.returncode == 0, r.stderr
    linhas = run_info(base).splitlines()
    assert "WW_CV: 1" in linhas and "WW_CLONE: 1" in linhas


def test_falha_cv_com_ww_head_vai_ate_alldone_e_sem_ww_head_falha(tmp_path):
    # Prepara cabeçalho de WW_HEAD + cache R3 com stream suplementar pré-existente
    cab, onnx = b"cabeca r3", b"onnx r3"
    r3 = str(tmp_path / "r3")
    os.makedirs(r3)
    for n, d in (("head.pt", cab), ("jabuti.onnx", onnx)):
        with open(os.path.join(r3, n), "wb") as f:
            f.write(d)
    dev = stream_falso("val")
    dev_extra = dict(dev, **{
        "stamp.json": b"{}",
        "stream_val_extra_0.npz": b"extra0",
        "stream_val_extra_1.npz": b"extra1",
    })
    fazer_tar(os.path.join(r3, "work.tar"), dev_extra)
    relatorio(r3, shards_sha256={"val": shards_de(dev)}, head_sha256=sha_de(cab), onnx_sha256=sha_de(onnx))

    # Hook que no estágio `data` executa a regra real do ww.py com download_cv falhando
    cv_py_hook = """if [ "$1" = "ww.py" ] && [ "$2" = "data" ]; then
  exec "$REAL_PY" -c '
import os, types, ww
os.makedirs(ww.path("data"), exist_ok=True)
oww_d = ww.path("fake_oww")
os.makedirs(oww_d, exist_ok=True)
oww_m = types.ModuleType("openwakeword")
oww_m.__file__ = os.path.join(oww_d, "__init__.py")
import sys; sys.modules["openwakeword"] = oww_m
ww.fetch = lambda *a, **k: None
ww._marked = lambda src: src != "cv"
ww._show = lambda src: None
ww._libri_files = lambda: ["a.flac"]
ww.ensure_mls_transcripts = lambda *a, **k: None
ww.download_cv = lambda *a, **k: (_ for _ in ()).throw(OSError("falha simulada cv"))
ww.download_sources(False)
'
fi
"""

    def aplicar_hook(base):
        orig = open(os.path.join(base, "bin", "python"), encoding="utf-8").read()
        escrever(os.path.join(base, "bin", "python"), orig.replace(
            'printf \'%s\\n\' "$*" >> "$STUB_RECORD"\n',
            'printf \'%s\\n\' "$*" >> "$STUB_RECORD"\n' + cv_py_hook,
        ))
        # Confirma que WW_CV_FAILED=1 chega ao gen e ao eval, e ww.extra_streams devolve {}
        escrever(os.path.join(base, "bin", "depois_gen"),
                 '#!/usr/bin/env bash\n'
                 'test "${WW_CV_FAILED:-}" = "1" || { echo "sem WW_CV_FAILED no gen" >&2; exit 3; }\n')
        escrever(os.path.join(base, "bin", "depois_eval"),
                 '#!/usr/bin/env bash\n'
                 'test "${WW_CV_FAILED:-}" = "1" || { echo "sem WW_CV_FAILED no eval" >&2; exit 3; }\n'
                 '"$REAL_PY" -c "import ww; assert ww.extra_streams(False, (\'val\',)) == {}" || exit 4\n')

    # Caso 1: sem WW_HEAD -> falha no `data`
    base_fail = str(tmp_path / "sem_head")
    montar(base_fail)
    aplicar_hook(base_fail)
    r1 = rodar(base_fail, dev_only=True, cv=True, clone=True)
    assert r1.returncode != 0 and any("FAILED" in l for l in stages(base_fail))
    assert "gen" not in etapas(base_fail) and "eval" not in etapas(base_fail)

    # Caso 2: com WW_HEAD -> segue até ALLDONE, registra cv_download: failed, não pontua extra
    base_ok = str(tmp_path / "com_head")
    montar(base_ok)
    aplicar_hook(base_ok)
    r2 = rodar(base_ok, dev_only=True, cache=r3, head=r3, cv=True, clone=True)
    assert r2.returncode == 0, r2.stderr
    assert stages(base_ok)[-1].endswith("ALLDONE")
    assert "cv_download: failed" in run_info(base_ok).splitlines()
    assert "gen" in etapas(base_ok) and "eval" in etapas(base_ok) and "train" not in etapas(base_ok)
