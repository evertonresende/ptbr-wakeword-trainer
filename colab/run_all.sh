#!/usr/bin/env bash
# A cadeia inteira (dados → falas TTS → features → treino → avaliação), solta do notebook:
#   nohup bash colab/run_all.sh > run.log 2>&1 &
# Uma célula que estoura o tempo não mata o treino. Progresso em stage.txt; log por etapa em *.log.
# GEN_PARTS = processos de TTS em paralelo na mesma GPU (padrão 3).
# WW_SMALL=1 = versão pequena: --small em toda chamada do ww.py (o work/ fica marcado como small).
# WW_SAVE=<pasta> = copia para lá o que sobrevive ao runtime, no fim e também quando o run falha. Só o que o script
#   registrou que este run escreveu (o log de cada etapa que começou e os arquivos de out/ de cada etapa que
#   terminou bem), qualquer que seja a data dos arquivos. O destino é novo em cada run: se ele já tem a saída de uma
#   publicação anterior (stage.txt, run_info.txt, work.tar ou test.tar), ou o destino não é pasta, o run termina em
#   FAILED antes de qualquer escrita. O script só muda um arquivo do usuário lá se este run escreve lá um arquivo de
#   mesmo nome: substitui o arquivo (um log, report.json, val_pick.json, head.pt, o ONNX, wake.json, bench.json,
#   check.wav, os models/*.onnx, work.tar.sha256, test.tar.sha256; um link do usuário com um destes nomes continua
#   link, e o arquivo para onde ele aponta é sobrescrito; um link para nada continua como está e esse arquivo não é
#   publicado, salvo work.tar.sha256 e test.tar.sha256, que o script cria pelo link), e um work.tar.tmp ou
#   test.tar.tmp dele é sobrescrito e depois vira o tar ou é apagado. Com nome que este run não escreveu (o
#   report.json depois de um eval que falha) ou com outro nome, o arquivo do usuário fica como está. Nunca pode ser
#   a pasta de WW_CACHE,
#   WW_TEST_CACHE ou WW_HEAD, e a pasta da execução também não pode ser qualquer destas, nem estar dentro de
#   qualquer destas, nem ser o próprio WW_SAVE (recusa antes de qualquer escrita ou remoção).
#   Também empacota work/ em $WW_SAVE/work.tar (depois do feats e do eval) e, na execução completa, os
#   artefatos oficiais do teste em $WW_SAVE/test.tar, cada um com o .sha256 ao lado.
# WW_DEV_ONLY=1 = --dev-only em toda chamada do ww.py: sem caminho de teste (sem sample, sem test.tar).
# WW_CACHE=<pasta de save de um run anterior> = desempacota o work.tar dela em work/ antes do data, depois de conferir
#   o conteúdo dele contra o report.json dessa pasta (a lista de shards de cada split, na ordem, e o sha256 de cada um).
# WW_TEST_CACHE=<pasta de save da R0> = desempacota o test.tar dela (não vale com WW_SMALL nem WW_DEV_ONLY).
# WW_HEAD=<pasta de save do run escolhido> = copia head.pt e o ONNX dela para out/ e pula o train.
# WW_MUSAN_TRAIN=1 = o feats faz o feat_musan, a fatia de treino do MUSAN, e o train o usa (R1, T25).
# WW_MINE=1 com WW_MINE_HEAD=<head.pt> = o `mine` roda antes do train e guarda em feat_mined.npy as janelas
#   negativas de treino que essa cabeça pontua com ≥ 0,5, e o train as usa (R2, T25). Com WW_HEAD, nem um nem outro.
# WW_CV=1 = baixa o Common Voice pt-BR (usando MDC_API_KEY do ambiente) e gera/pontua os streams suplementares (T26).
# WW_CLONE=1 = ativa WW_CV=1 + clonagem de voz com Chatterbox Multilingual sobre referências do Common Voice (T26).
set -e
cd "$(dirname "$0")/.."
st() { echo "$(date -u +%H:%M:%S) $*" >> stage.txt; }
info() { echo "$*" >> run_info.txt; }
# O que este run escreveu e o save() publica: nomes relativos à pasta da execução, na ordem em que nascem. Cada
# etapa registra o que sabe que escreveu: o log, antes de a etapa começar (o `>` o recria, e o de cada etapa que
# falha também sai); os arquivos de out/, só depois de a etapa terminar bem. O que já estava em out/ ou o que
# um run anterior deixou nunca entra, qualquer que seja a data do arquivo. O registro e o progresso recomeçam a
# cada run (abaixo).
pub=(stage.txt run_info.txt run_all.log)
# O que vale a pena guardar fora do runtime: o registro, o progresso, os logs e os arquivos pequenos que o
# export e o check precisam depois. Só copia o que este run registrou e que existe.
save() {
  # O log do run (abaixo) é gravado por um processo à parte: devolve o stderr ao terminal e espera o tee acabar,
  # senão a cópia perde as últimas linhas.
  if [ -n "${tee_pid:-}" ]; then exec 2>&3; wait "$tee_pid" 2>/dev/null || true; tee_pid=; fi
  [ -n "${WW_SAVE:-}" ] || return 0
  mkdir -p "$WW_SAVE" 2>/dev/null || { echo "WW_SAVE não pôde ser criado" >&2; return 0; }
  for f in "${pub[@]}"; do
    [ -e "$f" ] && cp -f "$f" "$WW_SAVE"/ 2>/dev/null || true
  done
  for f in models/melspectrogram.onnx models/embedding_model.onnx; do
    [ -e "$f" ] && cp -f "$f" "$WW_SAVE"/ 2>/dev/null || true
  done
  return 0
}
# Falha com o motivo escrito: o mesmo fim do on_err, mas com a mensagem no stage.txt. O `|| true`: com o tee
# do log morto (abaixo), o echo falha, e o `set -e` sairia antes do FAILED e do save().
die() { echo "$*" >&2 || true; st "FAILED ($*)"; kill $(jobs -p) 2>/dev/null || true; save; exit 1; }
# Qualquer etapa que falhar: avisa no stage.txt, derruba os gen que ainda rodam na GPU e sai com o
# código real da etapa (sem o `exit`, o status vira o da última linha do trap).
on_err() { rc=$?; st "FAILED (exit $rc), veja os *.log"; kill $(jobs -p) 2>/dev/null || true; save; exit "$rc"; }
trap on_err ERR
# A primeira coisa, antes de qualquer escrita ou remoção: nem a pasta de save nem a pasta da execução podem
# ser pasta de origem deste run (WW_CACHE, WW_TEST_CACHE, WW_HEAD), nem pelo mesmo caminho, nem por um link, nem
# por um caminho com `..`; a pasta da execução também não pode estar dentro de qualquer origem, nem ser o save. Vem
# antes do setup e de toda outra recusa, e sem o save(), que copiaria o stage.txt e os logs para dentro da pasta
# que não pode mudar. O FAILED, com o motivo, sai sempre no stderr; quando a própria pasta da execução é
# protegida, só nele: o stage.txt e o run_info.txt dela são da origem.
same() { [ "$(realpath -m "$1")" = "$(realpath -m "$2")" ] || [ "$1" -ef "$2" ]; }
inside() { local a b; a=$(realpath -m "$1"); b=$(realpath -m "$2"); case "$a/" in "$b"/*) return 0;; esac; return 1; }
why=; here_ok=1
for src in "${WW_CACHE:-}" "${WW_TEST_CACHE:-}" "${WW_HEAD:-}"; do
  [ -n "$src" ] || continue
  if [ -n "${WW_SAVE:-}" ] && same "$WW_SAVE" "$src"; then why="WW_SAVE é pasta de origem deste run: $src"; fi
  if inside "$PWD" "$src"; then
    why="a pasta da execução é pasta de origem deste run, ou está dentro dela: $src"; here_ok=0
  fi
done
if [ -z "$why" ] && [ -n "${WW_SAVE:-}" ] && same "$WW_SAVE" "$PWD"; then
  why="WW_SAVE é a pasta da execução"; here_ok=0
fi
# O destino de cada run é novo: uma pasta que não existe, ou que não tem a saída de uma publicação anterior (o
# stage.txt, o run_info.txt e os dois tars são o que todo run publica primeiro ou sempre). O script não apaga
# o que outro run publicou: o .tmp de um tar que ele não terminou é sobrescrito, e a saída de dois runs nunca se
# mistura. Um arquivo do usuário no destino só muda se este run escreve lá um arquivo de mesmo nome (ver o
# cabeçalho).
if [ -z "$why" ] && [ -n "${WW_SAVE:-}" ]; then
  if [ -e "$WW_SAVE" ] || [ -L "$WW_SAVE" ]; then
    [ -d "$WW_SAVE" ] && [ -r "$WW_SAVE" ] && [ -w "$WW_SAVE" ] && [ -x "$WW_SAVE" ] ||
      why="WW_SAVE existe e não é uma pasta que este run possa usar: $WW_SAVE"
    for f in stage.txt run_info.txt work.tar test.tar; do
      if [ -z "$why" ] && { [ -e "$WW_SAVE/$f" ] || [ -L "$WW_SAVE/$f" ]; }; then
        why="WW_SAVE já tem a saída de uma execução anterior ($f): use outra pasta"
      fi
    done
  fi
fi
if [ -n "$why" ]; then
  echo "FAILED ($why)" >&2
  if [ "$here_ok" = 1 ]; then rm -f stage.txt run_info.txt; st "FAILED ($why)"; fi
  exit 1
fi
# Nada da execução anterior entra no que este run publica. O progresso e o registro recomeçam aqui
# (o stage.txt só cresce, e o save() copiava o de antes junto).
rm -f stage.txt run_info.txt
# O que o script diz no stderr (o motivo de uma recusa, o erro do tar ou do `ww.py cache`) também vai para o
# run_all.log, que o save() publica: no comando com `nohup ... > run.log`, o run.log fica na pasta da execução
# e some com o runtime. Só começa aqui, depois das recusas de pasta, que não escrevem nada nem publicam nada.
# Um tee morto de fora deixa o stderr sem leitor: com o SIGPIPE padrão, a escrita seguinte matava o script sem
# FAILED e sem save(). Com um handler, a escrita só falha; ignorar o sinal (`trap '' PIPE`) passaria aos filhos.
trap : PIPE
exec 3>&2; : > run_all.log; exec 2> >(tee run_all.log >&3); tee_pid=$!
# O nome do ONNX da palavra (out/<nome>.onnx), lido do JSON dela só com a biblioteca padrão: o ww.py importa
# módulos que o setup instala, e isto roda antes dele. Quem publica (WW_SAVE) ou copia a cabeça (WW_HEAD) o usa;
# sem um nome válido, o ONNX fica de fora.
onnx=
if [ -n "${WW_SAVE:-}" ] || [ -n "${WW_HEAD:-}" ]; then
  # A mesma regra do ww.py (`load_word`), no valor JSON: só texto de a-z, 0-9, `_` e `-`, inteiro (um número ou
  # um fim de linha não viram nome de arquivo).
  onnx=$(python -I -c 'import json, re, sys
n = json.load(open(sys.argv[1], encoding="utf-8"))["name"]
if not (isinstance(n, str) and re.fullmatch(r"[a-z0-9_-]+", n)):
    sys.exit(1)
print(n)' \
    "${WW_WORD:-words/jabuti.json}" 2>/dev/null) || onnx=
fi
SMALL=()
if [ "${WW_SMALL:-}" = "1" ]; then SMALL=(--small); fi
DEV=()
if [ "${WW_DEV_ONLY:-}" = "1" ]; then DEV=(--dev-only); fi
small=0; dev=0
if [ "${WW_SMALL:-}" = "1" ]; then small=1; fi
if [ "${WW_DEV_ONLY:-}" = "1" ]; then dev=1; fi
# Os sinalizadores de toda chamada do ww.py.
ARGS=("${SMALL[@]}" "${DEV[@]}")
# sha256 de um tar, conferido com o .sha256 que ficou ao lado dele (imprime o hash).
tar_sha() {
  local got want
  { [ -f "$1" ] && [ -f "$1.sha256" ]; } || { echo "falta $1 ou $1.sha256" >&2; return 1; }
  got=$(sha256sum "$1" | cut -d' ' -f1) || return 1
  want=$(cut -d' ' -f1 "$1.sha256") || return 1
  { [ -n "$got" ] && [ "$got" = "$want" ]; } || { echo "o sha256 de $1 não confere" >&2; return 1; }
  echo "$got"
}
# Empacota work/ em $WW_SAVE/work.tar (e, sem WW_SMALL nem WW_DEV_ONLY, os artefatos oficiais do teste em
# test.tar). A lista de membros vem do `ww.py cache members`: só o manifesto de cada stream e os shards que
# ele cita. Cada tar nasce com nome temporário, vira o nome final e só então ganha o .sha256.
# Toda falha volta como status 1 (o `||` evita o `set -e` dentro da função, que sairia sem o on_err).
pack_one() {  # $1 = work|test, $2 = nome do tar
  local list; list=$(mktemp) || return 1
  python ww.py cache members "$1" "${ARGS[@]}" > "$list" || { rm -f "$list"; return 1; }
  if [ -s "$list" ]; then
    # Um tar que escreve parte dos bytes e falha não deixa o temporário no destino.
    tar -cf "$WW_SAVE/$2.tmp" -C work -T "$list" || { rm -f "$list" "$WW_SAVE/$2.tmp"; return 1; }
    mv -f "$WW_SAVE/$2.tmp" "$WW_SAVE/$2" || { rm -f "$list" "$WW_SAVE/$2.tmp"; return 1; }
    (cd "$WW_SAVE" && sha256sum "$2" > "$2.sha256") || { rm -f "$list"; return 1; }
  else
    echo "nada de $1 para empacotar em $2" >&2
  fi
  rm -f "$list"
}
pack_work() {
  [ -n "${WW_SAVE:-}" ] || return 0
  st pack
  mkdir -p "$WW_SAVE" || return 1
  pack_one work work.tar || return 1
  if [ "$small" = 0 ] && [ "$dev" = 0 ]; then pack_one test test.tar || return 1; fi
}
st setup; pub+=(setup.log); bash colab/setup.sh > setup.log 2>&1
# Registro da execução: comando, commit, data, máquina e versões. Nada absoluto, nem host name.
: > run_info.txt
info "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
info "commit: $(git rev-parse HEAD 2>/dev/null || echo none)"
info "command: bash colab/run_all.sh"
info "WW_SMALL: ${WW_SMALL:-}"
info "WW_DEV_ONLY: ${WW_DEV_ONLY:-}"
info "WW_MUSAN_TRAIN: ${WW_MUSAN_TRAIN:-}"
info "WW_MINE: ${WW_MINE:-}"
info "WW_CV: ${WW_CV:-}"
info "WW_CLONE: ${WW_CLONE:-}"
if gpu_out=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null); then
  gpu=$(printf '%s\n' "$gpu_out" | head -1)
else
  gpu=
fi
info "gpu: ${gpu:-none}"
cpu=$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^[[:space:]]*//' || true)
info "cpu: ${cpu:-unknown}"
# A extração de features usa os.cpu_count() workers: o núcleo entra no registro.
# Em `if`, um nproc que falha não aciona o trap ERR; a saída dele também é descartada.
if nproc_out=$(nproc 2>/dev/null); then :; else nproc_out=; fi
info "nproc: ${nproc_out:-unknown}"
if grep -qw avx /proc/cpuinfo 2>/dev/null; then avx=yes; else avx=no; fi
info "avx: $avx"
ram=$(awk '/MemTotal/ {printf "%.1f GiB", $2/1048576}' /proc/meminfo 2>/dev/null || true)
info "ram: ${ram:-unknown}"
pyv=$(python -c 'import platform; print(platform.python_version())' 2>/dev/null || true)
info "python: ${pyv:-none}"
python - >> run_info.txt 2>/dev/null <<'PY' || true
from importlib import metadata
for dist in ("torch", "onnxruntime", "openwakeword", "kokoro", "piper-tts", "chatterbox-tts"):
    try:
        print(f"{dist}: {metadata.version(dist)}")
    except Exception:
        print(f"{dist}: none")
PY
# Caches (T22). Nada é extraído antes de as duas recusas terem passado: cada tar é conferido (membros, conteúdo, sha256)
# e só então os dois entram em work/, um depois do outro. Um tar bom ao lado de um ruim não deixa nada em work/.
if [ -n "${WW_TEST_CACHE:-}" ] && { [ "$small" = 1 ] || [ "$dev" = 1 ]; }; then
  die "WW_TEST_CACHE não vale com WW_SMALL nem com WW_DEV_ONLY: o teste oficial não entra aqui"
fi
cache_sha=none; test_cache_sha=none
if [ -n "${WW_CACHE:-}" ]; then
  st cache
  # Os membros vêm antes, pelo tipo e pelo nome: tar ilegível, link, caminho que não é plano ou artefato
  # oficial de teste no work.tar param o run, e nada é extraído. O conteúdo do tar (a lista de shards do dev e
  # o hash de cada um, em ordem) é conferido contra o report.json da pasta, ainda dentro do tar: o que já
  # estava em work/ não conta.
  python ww.py cache gate work "$WW_CACHE/work.tar" "$WW_CACHE" "${ARGS[@]}" || die "work.tar de WW_CACHE ilegível, com membro que não é arquivo plano, com artefato oficial de teste ou com shards que não são os do report.json de WW_CACHE"
  cache_sha=$(tar_sha "$WW_CACHE/work.tar") || die "work.tar de WW_CACHE sem o sha256 certo"
fi
if [ -n "${WW_TEST_CACHE:-}" ]; then
  st test_cache
  python ww.py cache gate test "$WW_TEST_CACHE/test.tar" "$WW_TEST_CACHE" "${ARGS[@]}" || die "test.tar de WW_TEST_CACHE ilegível, com membro que não é arquivo plano, com arquivo que não é do teste ou com shards que não são os do report.json de WW_TEST_CACHE"
  test_cache_sha=$(tar_sha "$WW_TEST_CACHE/test.tar") || die "test.tar de WW_TEST_CACHE sem o sha256 certo"
fi
if [ -n "${WW_CACHE:-}" ]; then
  mkdir -p work
  tar -xf "$WW_CACHE/work.tar" -C work || die "falha ao desempacotar o work.tar de WW_CACHE"
fi
if [ -n "${WW_TEST_CACHE:-}" ]; then
  mkdir -p work
  tar -xf "$WW_TEST_CACHE/test.tar" -C work || die "falha ao desempacotar o test.tar de WW_TEST_CACHE"
fi
if [ "$cache_sha" = none ]; then info "cache: none"; else info "cache: restored $cache_sha"; fi
if [ "$test_cache_sha" = none ]; then info "test_cache: none"; else info "test_cache: restored $test_cache_sha"; fi
rm -f work/.cv_failed
st data; pub+=(data.log); python ww.py data "${ARGS[@]}" > data.log 2>&1
if [ -f work/.cv_failed ]; then
  info "cv_download: failed"
  export WW_CV_FAILED=1
fi
# O data regrava o split e a lista de leitores: só agora dá para ver o que o cache não serve a este run.
if [ -n "${WW_CACHE:-}" ]; then
  st drop; pub+=(drop.log); python ww.py drop "${ARGS[@]}" > drop.log 2>&1
  grep '^cache_drop:' drop.log >> run_info.txt || info "cache_drop:"
fi
st gen; N=${GEN_PARTS:-3}; pids=()
for i in $(seq 0 $((N - 1))); do pub+=("gen$i.log"); python ww.py gen --part "$i/$N" "${ARGS[@]}" > "gen$i.log" 2>&1 & pids+=($!); done
for pid in "${pids[@]}"; do wait "$pid"; done
st feats; pub+=(feats.log); python ww.py feats "${ARGS[@]}" > feats.log 2>&1
pack_work
if [ -n "${WW_HEAD:-}" ]; then
  # A cabeça escolhida entra pronta: não treina.
  st head; mkdir -p out
  [ -n "$onnx" ] || die "não consegui o nome da palavra"
  cp "$WW_HEAD/head.pt" out/head.pt || die "falta head.pt em WW_HEAD"
  cp "$WW_HEAD/$onnx.onnx" "out/$onnx.onnx" || die "falta $onnx.onnx em WW_HEAD"
  pub+=(out/head.pt "out/$onnx.onnx")
  info "head: $(sha256sum out/head.pt | cut -d' ' -f1)"
  info "onnx: $(sha256sum "out/$onnx.onnx" | cut -d' ' -f1)"
else
  if [ "${WW_MINE:-}" = "1" ]; then st mine; pub+=(mine.log); python ww.py mine "${ARGS[@]}" > mine.log 2>&1; fi
  st train; pub+=(train.log); python ww.py train "${ARGS[@]}" > train.log 2>&1
  pub+=(out/head.pt out/val_pick.json ${onnx:+"out/$onnx.onnx"})
fi
# O que cada flag restaurou tem que ser, byte a byte, o que o report da origem diz: antes do eval pontuar. O tar já
# foi conferido antes de extrair; isto repete a conferência em work/, depois de o data, o drop e o gen mexerem nele.
if [ -n "${WW_CACHE:-}" ]; then
  python ww.py cache verify dev "$WW_CACHE" "${ARGS[@]}" || die "shard do dev ou do fixture difere do report.json de WW_CACHE"
fi
if [ -n "${WW_TEST_CACHE:-}" ]; then
  python ww.py cache verify test "$WW_TEST_CACHE" "${ARGS[@]}" || die "shard do teste difere do report.json de WW_TEST_CACHE"
fi
if [ -n "${WW_HEAD:-}" ]; then
  python ww.py cache verify head "$WW_HEAD" "${ARGS[@]}" || die "head.pt ou ONNX difere do report.json de WW_HEAD"
fi
st eval; pub+=(eval.log); python ww.py eval "${ARGS[@]}" > eval.log 2>&1; pub+=(out/report.json)
# O pack do fim vem logo depois do eval, antes do sample: o sample só lê o stream e escreve o wav, e se ele
# falhar o cache (com os streams) já está guardado.
pack_work
# O manifesto out/wake.json e o cronômetro out/bench.json (T23): depois do pack do fim, assim a falha do bench deixa
# os streams no cache; antes do sample, que só lê o stream (o shard 0 do teste; no smoke, o fixture).
st bench; pub+=(bench.log); python ww.py bench "${ARGS[@]}" > bench.log 2>&1; pub+=(out/wake.json out/bench.json)
# O wav do `check` sai daqui: voz de teste (no smoke, o fixture), com a palavra e as parecidas. Antes do fim,
# e o save copia. Um run só com o dev não tem teste nem fixture: sem sample.
if [ "$dev" = 0 ] || [ "$small" = 1 ]; then
  st sample; pub+=(sample.log); python export_tflite.py sample out/check.wav "${SMALL[@]}" > sample.log 2>&1; pub+=(out/check.wav)
fi
# Uso de disco no fim, em caminhos relativos, para o run_info dizer onde o espaço foi.
for d in data voices models work out; do
  [ -d "$d" ] && du -sh "$d" 2>/dev/null >> run_info.txt || true
done
st ALLDONE
save
