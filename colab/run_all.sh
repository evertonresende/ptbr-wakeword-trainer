#!/usr/bin/env bash
# A cadeia inteira (dados → falas TTS → features → treino → avaliação), solta do notebook:
#   nohup bash colab/run_all.sh > run.log 2>&1 &
# Uma célula que estoura o tempo não mata o treino. Progresso em stage.txt; log por etapa em *.log.
# GEN_PARTS = processos de TTS em paralelo na mesma GPU (padrão 3).
# WW_SMALL=1 = versão pequena: --small em toda chamada do ww.py (o work/ fica marcado como small).
# WW_SAVE=<pasta> = copia para lá o que sobrevive ao runtime, no fim e também numa falha.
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
# Qualquer etapa que falhar: avisa no stage.txt, derruba os gen que ainda rodam na GPU e sai com o
# código real da etapa (sem o `exit`, o status vira o da última linha do trap).
on_err() { rc=$?; st "FAILED (exit $rc), veja os *.log"; kill $(jobs -p) 2>/dev/null || true; save; exit "$rc"; }
trap on_err ERR
SMALL=()
if [ "${WW_SMALL:-}" = "1" ]; then SMALL=(--small); fi
# Antes do setup: se ele falhar, o save() não leva o run_info.txt de uma execução anterior.
rm -f run_info.txt
st setup; bash colab/setup.sh > setup.log 2>&1
# Registro da execução: comando, commit, data, máquina e versões. Nada absoluto, nem host name.
: > run_info.txt
info "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
info "commit: $(git rev-parse HEAD 2>/dev/null || echo none)"
info "command: bash colab/run_all.sh"
info "WW_SMALL: ${WW_SMALL:-}"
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
st data; python ww.py data "${SMALL[@]}" > data.log 2>&1
st gen; N=${GEN_PARTS:-3}; pids=()
for i in $(seq 0 $((N - 1))); do python ww.py gen --part "$i/$N" "${SMALL[@]}" > "gen$i.log" 2>&1 & pids+=($!); done
for pid in "${pids[@]}"; do wait "$pid"; done
st feats; python ww.py feats "${SMALL[@]}" > feats.log 2>&1
st train; python ww.py train "${SMALL[@]}" > train.log 2>&1
st eval; python ww.py eval "${SMALL[@]}" > eval.log 2>&1
# O wav do `check` sai daqui: voz de teste, com a palavra e as parecidas. Antes do fim, e o save copia.
st sample; python export_tflite.py sample out/check.wav > sample.log 2>&1
# Uso de disco no fim, em caminhos relativos, para o run_info dizer onde o espaço foi.
for d in data voices models work out; do
  [ -d "$d" ] && du -sh "$d" 2>/dev/null >> run_info.txt || true
done
st ALLDONE
save
