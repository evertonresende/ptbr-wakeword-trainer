#!/usr/bin/env bash
# Dependências do ww.py (testado no Colab, Python 3.13). kokoro/misaki 0.9.4 declaram Python < 3.13 e puxam
# spacy (não instala no 3.13): vão sem dependências, e o ww.py troca o spacy por um módulo vazio.
set -e
pip install -q --no-deps --ignore-requires-python kokoro==0.9.4 misaki==0.9.4 openwakeword==0.6.0
pip install -q piper-tts==1.8.0 soundfile scipy loguru addict regex espeakng-loader num2words phonemizer-fork \
  huggingface-hub transformers onnx onnxruntime
if [ "${WW_CLONE:-}" = "1" ]; then
  pip install -q --no-deps chatterbox-tts==0.1.7 s3tokenizer==0.3.0 conformer==0.3.2
  pip install -q librosa==0.11.0 diffusers==0.29.0 resemble-perth==1.0.1 einops omegaconf pyloudnorm pydub PyWavelets
fi
python -c "import kokoro, piper, onnx, onnxruntime, openwakeword; print('deps ok')"
if [ "${WW_CLONE:-}" = "1" ]; then
  python -c "from chatterbox.mtl_tts import ChatterboxMultilingualTTS; print('clone deps ok')"
fi
