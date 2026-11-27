#!/usr/bin/env bash
# Dependências do ww.py (testado no Colab, Python 3.13). kokoro/misaki 0.9.4 declaram Python < 3.13 e puxam
# spacy (não instala no 3.13): vão sem dependências, e o ww.py troca o spacy por um módulo vazio.
set -e
pip install -q --no-deps --ignore-requires-python kokoro==0.9.4 misaki==0.9.4 openwakeword==0.6.0
pip install -q piper-tts==1.8.0 soundfile scipy loguru addict regex espeakng-loader num2words phonemizer-fork \
  huggingface-hub transformers onnx onnxruntime
python -c "import kokoro, piper, onnx, onnxruntime, openwakeword; print('deps ok')"
