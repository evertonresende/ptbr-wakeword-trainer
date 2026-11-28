# Third-party licences

Only sources that allow commercial use go into training. Checked in November 2026; check again before you ship.

| What | Used for | Licence | Commercial use | Source |
|---|---|---|---|---|
| openWakeWord 0.6.0 (code) | features, streaming scoring | Apache 2.0 | ✅ | pypi.org/project/openwakeword |
| `melspectrogram` + `embedding_model` (release v0.5.1; also the `.tflite` files that `export_tflite.py mel` downloads from the same release) | shared base that ships with your head | the README says all pre-trained models are CC BY-NC-SA 4.0; the embedding derives from Google's `speech_embedding` (Apache 2.0) | ⚠️ **unclear, check before shipping** | github.com/dscripka/openWakeWord/releases/tag/v0.5.1 |
| Your trained head (`out/<name>.onnx`) | the wake word | yours, trained only on the sources below | ✅ | `ww.py` |
| Piper `pt_BR-faber-medium` | training voice | dataset CC0; base hifi_tts_92 (Hi-Fi TTS, CC BY 4.0) | ✅ | huggingface.co/rhasspy/piper-voices |
| Piper `pt_BR-cadu-medium` | training voice | dataset CC0; base rdh (CC0) | ✅ | same |
| Piper `pt_BR-jeff-medium` | TEST voice (never trains) | dataset CC0; base rdh (CC0) | ✅ | same |
| ~~Piper `pt_BR-edresson-low`~~ | **not used** | dataset CC BY 4.0, but based on "ryan" (RyanSpeech, **CC BY-NC-SA 4.0**) | ❌ | same |
| Kokoro-82M (model + voices) | training, validation and test voices | Apache 2.0 | ✅ | huggingface.co/hexgrad/Kokoro-82M |
| FLEURS pt_br (Google) | real speech (negatives), validation and test | CC BY 4.0 (attribution) | ✅ | huggingface.co/datasets/google/fleurs |
| Multilingual LibriSpeech, Portuguese (Meta) | real speech (negatives), validation and test (~37 h in training) | CC BY 4.0 (attribution) | ✅ | openslr.org/94 (files from `dl.fbaipublicfiles.com/mls`) |
| LibriSpeech dev-clean (English) | real speech (negatives), training only, optional | CC BY 4.0 (attribution) | ✅ | openslr.org/12 |
| Piper / espeak-ng (programs) | only generate training audio | GPL-3.0 | ✅ (tool; not shipped) | — |

Datasets, voices and models are downloaded by `ww.py` (`data` and `gen`) and `export_tflite.py mel`; none of them are stored in this repo.

Recordings of real people stay on your machine, outside the repo, and are only used for measuring.
