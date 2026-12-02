#!/usr/bin/env bash
# A cadeia inteira (dados → falas TTS → features → treino → avaliação), solta do notebook:
#   nohup bash colab/run_all.sh > run.log 2>&1 &
# Uma célula que estoura o tempo não mata o treino. Progresso em stage.txt; log por etapa em *.log.
# GEN_PARTS = processos de TTS em paralelo na mesma GPU (padrão 3).
# WW_SMALL=1 = versão pequena: --small em toda chamada do ww.py (o work/ fica marcado como small).
# WW_SAVE=<pasta> = copia para lá o que sobrevive ao runtime, no fim e também quando o run falha. Nunca pode ser a
#   pasta de WW_CACHE, WW_TEST_CACHE ou WW_HEAD (recusa logo no começo, sem tocar nela).
#   Também empacota work/ em $WW_SAVE/work.tar (depois do feats e do eval) e, na execução completa, os
#   artefatos oficiais do teste em $WW_SAVE/test.tar, cada um com o .sha256 ao lado.
# WW_DEV_ONLY=1 = --dev-only em toda chamada do ww.py: sem caminho de teste (sem sample, sem test.tar).
# WW_CACHE=<pasta de save de um run anterior> = desempacota o work.tar dela em work/ antes do data.
# WW_TEST_CACHE=<pasta de save da R0> = desempacota o test.tar dela (não vale com WW_SMALL nem WW_DEV_ONLY).
# WW_HEAD=<pasta de save do run escolhido> = copia head.pt e o ONNX dela para out/ e pula o train.
set -e
cd "$(dirname "$0")/.."
st() { echo "$(date -u +%H:%M:%S) $*" >> stage.txt; }
info() { echo "$*" >> run_info.txt; }
# O que vale a pena guardar fora do runtime: o registro, o progresso, os logs e os arquivos
# pequenos que o export e o check precisam depois. Só copia o que existir.
save() {
  [ -n "${WW_SAVE:-}" ] || return 0
  mkdir -p "$WW_SAVE" 2>/dev/null || { echo "WW_SAVE não pôde ser criado" >&2; return 0; }
  for f in stage.txt run_info.txt *.log; do
    [ -e "$f" ] && cp -f "$f" "$WW_SAVE"/ 2>/dev/null || true
  done
  for f in out/report.json out/val_pick.json out/head.pt out/*.onnx out/check.wav; do
    [ -e "$f" ] && cp -f "$f" "$WW_SAVE"/ 2>/dev/null || true
  done
  for f in models/melspectrogram.onnx models/embedding_model.onnx; do
    [ -e "$f" ] && cp -f "$f" "$WW_SAVE"/ 2>/dev/null || true
  done
  return 0
}
# Falha com o motivo escrito: o mesmo fim do on_err, mas com a mensagem no stage.txt.
die() { echo "$*" >&2; st "FAILED ($*)"; kill $(jobs -p) 2>/dev/null || true; save; exit 1; }
# Qualquer etapa que falhar: avisa no stage.txt, derruba os gen que ainda rodam na GPU e sai com o
# código real da etapa (sem o `exit`, o status vira o da última linha do trap).
on_err() { rc=$?; st "FAILED (exit $rc), veja os *.log"; kill $(jobs -p) 2>/dev/null || true; save; exit "$rc"; }
trap on_err ERR
# A pasta de save nunca é pasta de origem deste run (WW_CACHE, WW_TEST_CACHE, WW_HEAD): nem pelo mesmo
# caminho, nem por um link, nem por um caminho com `..`. Esta recusa vem antes de tudo (do setup e de toda
# outra recusa) e sem o save(), que copiaria o stage.txt e os logs para dentro da pasta que não pode mudar.
if [ -n "${WW_SAVE:-}" ]; then
  for src in "${WW_CACHE:-}" "${WW_TEST_CACHE:-}" "${WW_HEAD:-}"; do
    if [ -n "$src" ] && { [ "$(realpath -m "$src")" = "$(realpath -m "$WW_SAVE")" ] || [ "$src" -ef "$WW_SAVE" ]; }; then
      st "FAILED (WW_SAVE é pasta de origem deste run: $src)"; echo "WW_SAVE não pode ser pasta de origem" >&2; exit 1
    fi
  done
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
    tar -cf "$WW_SAVE/$2.tmp" -C work -T "$list" || { rm -f "$list"; return 1; }
    mv -f "$WW_SAVE/$2.tmp" "$WW_SAVE/$2" || { rm -f "$list"; return 1; }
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
# Antes do setup: se ele falhar, o save() não leva o run_info.txt de uma execução anterior.
rm -f run_info.txt
st setup; bash colab/setup.sh > setup.log 2>&1
# Registro da execução: comando, commit, data, máquina e versões. Nada absoluto, nem host name.
: > run_info.txt
info "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
info "commit: $(git rev-parse HEAD 2>/dev/null || echo none)"
info "command: bash colab/run_all.sh"
info "WW_SMALL: ${WW_SMALL:-}"
info "WW_DEV_ONLY: ${WW_DEV_ONLY:-}"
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
for dist in ("torch", "onnxruntime", "openwakeword", "kokoro", "piper-tts"):
    try:
        print(f"{dist}: {metadata.version(dist)}")
    except Exception:
        print(f"{dist}: none")
PY
# Caches (T22). As duas recusas vêm antes de desempacotar qualquer coisa.
if [ -n "${WW_TEST_CACHE:-}" ] && { [ "$small" = 1 ] || [ "$dev" = 1 ]; }; then
  die "WW_TEST_CACHE não vale com WW_SMALL nem com WW_DEV_ONLY: o teste oficial não entra aqui"
fi
cache_sha=none; test_cache_sha=none
if [ -n "${WW_CACHE:-}" ]; then
  st cache
  # Os membros vêm antes, pelo tipo e pelo nome: tar ilegível, link, caminho que não é plano ou artefato
  # oficial de teste no work.tar param o run, e nada é extraído.
  python ww.py cache gate work "$WW_CACHE/work.tar" "${ARGS[@]}" || die "work.tar de WW_CACHE ilegível, com membro que não é arquivo plano ou com artefato oficial de teste"
  cache_sha=$(tar_sha "$WW_CACHE/work.tar") || die "work.tar de WW_CACHE sem o sha256 certo"
  mkdir -p work
  tar -xf "$WW_CACHE/work.tar" -C work || die "falha ao desempacotar o work.tar de WW_CACHE"
fi
if [ -n "${WW_TEST_CACHE:-}" ]; then
  st test_cache
  python ww.py cache gate test "$WW_TEST_CACHE/test.tar" "${ARGS[@]}" || die "test.tar de WW_TEST_CACHE ilegível, com membro que não é arquivo plano ou com arquivo que não é do teste"
  test_cache_sha=$(tar_sha "$WW_TEST_CACHE/test.tar") || die "test.tar de WW_TEST_CACHE sem o sha256 certo"
  mkdir -p work
  tar -xf "$WW_TEST_CACHE/test.tar" -C work || die "falha ao desempacotar o test.tar de WW_TEST_CACHE"
fi
if [ "$cache_sha" = none ]; then info "cache: none"; else info "cache: restored $cache_sha"; fi
if [ "$test_cache_sha" = none ]; then info "test_cache: none"; else info "test_cache: restored $test_cache_sha"; fi
st data; python ww.py data "${ARGS[@]}" > data.log 2>&1
# O data regrava o split e a lista de leitores: só agora dá para ver o que o cache não serve a este run.
if [ -n "${WW_CACHE:-}" ]; then
  st drop; python ww.py drop "${ARGS[@]}" > drop.log 2>&1
  grep '^cache_drop:' drop.log >> run_info.txt || info "cache_drop:"
fi
st gen; N=${GEN_PARTS:-3}; pids=()
for i in $(seq 0 $((N - 1))); do python ww.py gen --part "$i/$N" "${ARGS[@]}" > "gen$i.log" 2>&1 & pids+=($!); done
for pid in "${pids[@]}"; do wait "$pid"; done
st feats; python ww.py feats "${ARGS[@]}" > feats.log 2>&1
pack_work
if [ -n "${WW_HEAD:-}" ]; then
  # A cabeça escolhida entra pronta: não treina. O nome do ONNX vem da palavra, não de um glob (a pasta
  # de save também guarda os dois modelos de base).
  st head; mkdir -p out
  onnx=$(python ww.py cache name "${ARGS[@]}") || die "não consegui o nome da palavra"
  cp "$WW_HEAD/head.pt" out/head.pt || die "falta head.pt em WW_HEAD"
  cp "$WW_HEAD/$onnx.onnx" "out/$onnx.onnx" || die "falta $onnx.onnx em WW_HEAD"
  info "head: $(sha256sum out/head.pt | cut -d' ' -f1)"
  info "onnx: $(sha256sum "out/$onnx.onnx" | cut -d' ' -f1)"
else
  st train; python ww.py train "${ARGS[@]}" > train.log 2>&1
fi
# O que cada flag restaurou tem que ser, byte a byte, o que o report da origem diz: antes do eval pontuar.
if [ -n "${WW_CACHE:-}" ]; then
  python ww.py cache verify dev "$WW_CACHE" "${ARGS[@]}" || die "shard do dev ou do fixture difere do report.json de WW_CACHE"
fi
if [ -n "${WW_TEST_CACHE:-}" ]; then
  python ww.py cache verify test "$WW_TEST_CACHE" "${ARGS[@]}" || die "shard do teste difere do report.json de WW_TEST_CACHE"
fi
if [ -n "${WW_HEAD:-}" ]; then
  python ww.py cache verify head "$WW_HEAD" "${ARGS[@]}" || die "head.pt ou ONNX difere do report.json de WW_HEAD"
fi
st eval; python ww.py eval "${ARGS[@]}" > eval.log 2>&1
# O pack do fim vem logo depois do eval, antes do sample: o sample só lê o shard 0 e escreve o wav, e se ele
# falhar o cache (com os streams) já está guardado.
pack_work
# O wav do `check` sai daqui: voz de teste (no smoke, o fixture), com a palavra e as parecidas. Antes do fim,
# e o save copia. Um run só com o dev não tem teste nem fixture: sem sample.
if [ "$dev" = 0 ] || [ "$small" = 1 ]; then
  st sample; python export_tflite.py sample out/check.wav "${SMALL[@]}" > sample.log 2>&1
fi
# Uso de disco no fim, em caminhos relativos, para o run_info dizer onde o espaço foi.
for d in data voices models work out; do
  [ -d "$d" ] && du -sh "$d" 2>/dev/null >> run_info.txt || true
done
st ALLDONE
save
