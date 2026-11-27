#!/usr/bin/env bash
# A cadeia inteira (dados → falas TTS → features → treino → avaliação), solta do notebook:
#   nohup bash colab/run_all.sh > run.log 2>&1 &
# Uma célula que estoura o tempo não mata o treino. Progresso em stage.txt; log por etapa em *.log.
# GEN_PARTS = processos de TTS em paralelo na mesma GPU (padrão 3).
# WW_SMALL=1 = versão pequena: --small em toda chamada do ww.py (o work/ fica marcado como small).
set -e
cd "$(dirname "$0")/.."
st() { echo "$(date -u +%H:%M:%S) $*" >> stage.txt; }
# Qualquer etapa que falhar: avisa no stage.txt, derruba os gen que ainda rodam na GPU e sai com o
# código real da etapa (sem o `exit`, o status vira o da última linha do trap).
on_err() { rc=$?; st "FAILED (exit $rc), veja os *.log"; kill $(jobs -p) 2>/dev/null || true; exit "$rc"; }
trap on_err ERR
SMALL=()
if [ "${WW_SMALL:-}" = "1" ]; then SMALL=(--small); fi
st setup; bash colab/setup.sh > setup.log 2>&1
st data; python ww.py data "${SMALL[@]}" > data.log 2>&1
st gen; N=${GEN_PARTS:-3}; pids=()
for i in $(seq 0 $((N - 1))); do python ww.py gen --part "$i/$N" "${SMALL[@]}" > "gen$i.log" 2>&1 & pids+=($!); done
for pid in "${pids[@]}"; do wait "$pid"; done
st feats; python ww.py feats "${SMALL[@]}" > feats.log 2>&1
st train; python ww.py train "${SMALL[@]}" > train.log 2>&1
st eval; python ww.py eval "${SMALL[@]}" > eval.log 2>&1
st ALLDONE
