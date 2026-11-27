#!/usr/bin/env bash
# A cadeia inteira (dados → falas TTS → features → treino → avaliação), solta do notebook:
#   nohup bash colab/run_all.sh > run.log 2>&1 &
# Uma célula que estoura o tempo não mata o treino. Progresso em stage.txt; log por etapa em *.log.
# GEN_PARTS = processos de TTS em paralelo na mesma GPU (padrão 3).
set -e
cd "$(dirname "$0")/.."
st() { echo "$(date -u +%H:%M:%S) $*" >> stage.txt; }
# Qualquer etapa que falhar: avisa no stage.txt e derruba os gen que ainda rodam na GPU.
trap 'st "FAILED (exit $?), veja os *.log"; kill $(jobs -p) 2>/dev/null' ERR
st setup; bash colab/setup.sh > setup.log 2>&1
st data; python ww.py data > data.log 2>&1
st gen; N=${GEN_PARTS:-3}; pids=()
for i in $(seq 0 $((N - 1))); do python ww.py gen --part "$i/$N" > "gen$i.log" 2>&1 & pids+=($!); done
for pid in "${pids[@]}"; do wait "$pid"; done
st feats; python ww.py feats > feats.log 2>&1
st train; python ww.py train > train.log 2>&1
st eval; python ww.py eval > eval.log 2>&1
st ALLDONE
