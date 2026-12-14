# Third-party licences

Only sources that allow commercial use go into training. The openWakeWord base models (`melspectrogram` and `embedding_model`) ship with your head. The upstream repo gives them no licence of their own, and its README puts all of its included pre-trained models under CC BY-NC-SA 4.0 (non-commercial). Their commercial use here is the owner's decision (2026-11-28), not an upstream licence: see [openWakeWord base models](#openwakeword-base-models). Checked in November 2026; check again before you ship.

| What | Used for | Licence | Commercial use | Source |
|---|---|---|---|---|
| openWakeWord 0.6.0 (code) | features, streaming scoring | Apache 2.0 | ✅ | pypi.org/project/openwakeword |
| `melspectrogram` + `embedding_model` (release v0.5.1: the `.onnx` files that `ww.py data` downloads and the `.tflite` files that `export_tflite.py mel` downloads) | shared base that ships with your head | none per file upstream; the upstream README puts all of its included pre-trained models under CC BY-NC-SA 4.0 (non-commercial): see [openWakeWord base models](#openwakeword-base-models) | ✅ **by the owner's decision (2026-11-28), not an upstream licence** | github.com/dscripka/openWakeWord/releases/tag/v0.5.1 |
| Your trained head (`out/<name>.onnx`) | the wake word | yours, trained only on the sources below | ✅ | `ww.py` |
| Piper `pt_BR-faber-medium` | training voice | dataset CC0; base hifi_tts_92 (Hi-Fi TTS, CC BY 4.0) | ✅ | huggingface.co/rhasspy/piper-voices |
| Piper `pt_BR-cadu-medium` | training voice | dataset CC0; base rdh (CC0) | ✅ | same |
| Piper `pt_BR-jeff-medium` | TEST voice (never trains) | dataset CC0; base rdh (CC0) | ✅ | same |
| ~~Piper `pt_BR-edresson-low`~~ | **not used** | dataset CC BY 4.0, but based on "ryan" (RyanSpeech, **CC BY-NC-SA 4.0**) | ❌ | same |
| Kokoro-82M (model + voices) | training, validation and test voices | Apache 2.0 | ✅ | huggingface.co/hexgrad/Kokoro-82M |
| FLEURS pt_br (Google) | real speech (negatives), validation and test | CC BY 4.0 (attribution) | ✅ | huggingface.co/datasets/google/fleurs |
| Multilingual LibriSpeech, Portuguese (Meta) | real speech (negatives), validation and test (~37 h in training) | CC BY 4.0 (attribution) | ✅ | openslr.org/94 (files from `dl.fbaipublicfiles.com/mls`) |
| MUSAN (OpenSLR resource 17) | real speech and noise (negatives): all the noise files and the music files whose licence allows it | CC BY 4.0; per-file music rule: keep only CC0, public domain, CC BY or CC BY-SA, read from the archive's own licence notes; if any music file's licence cannot be read, drop all music and use only the noise. Measured in v2 (`work/split.json` on R0/T27): `music_kept: false`, `music_files: 0`, `noise_files: 930` (noise files only were used). | ✅ | openslr.org/17 |
| LibriSpeech dev-clean (English) | real speech (negatives), training only, required in the full run and skipped in `--small` | CC BY 4.0 (attribution) | ✅ | openslr.org/12 |
| Chatterbox Multilingual (`chatterbox-tts==0.1.7`, `ResembleAI/chatterbox` @ `5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18`) | voice cloning of Common Voice references (`WW_CLONE=1`, T26; retired upstream research, every output carries a Perth watermark) | MIT | ✅ | huggingface.co/ResembleAI/chatterbox and pypi.org/project/chatterbox-tts |
| Common Voice Scripted Speech 26.0 - Brazilian Portuguese (`cmruxo9ew00d3md07veethj6k`) | voice-cloning references and supplementary FA streams (`WW_CV=1`, T26; terms ban re-hosting and speaker re-identification; no clip or speaker id enters the repo) | CC0-1.0 | ✅ | mozilladatacollective.com/datasets/cmruxo9ew00d3md07veethj6k |
| Piper / espeak-ng (programs) | only generate training audio | GPL-3.0 | ✅ (tool; not shipped) | — |

Datasets, voices and models are downloaded by `ww.py` (`data` and `gen`) and `export_tflite.py mel`; none of them are stored in this repo.

Recordings of real people stay on your machine, outside the repo, and are only used for measuring.

## openWakeWord base models

Read on 2026-11-28 from upstream `main` at commit `368c037` (github.com/dscripka/openWakeWord/tree/368c03716d1e92591906a84949bc477f3a834455). Quotes are as the README renders them.

**What the sources say**

- README, "License": "All of the code in this repository is licensed under the Apache 2.0 license. All of the included pre-trained models are licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license due to the inclusion of datasets with unknown or restrictive licensing as part of the training data."
- README, "Model Architecture", on `melspectrogram`: "an ONNX implementation of Torch's melspectrogram function with fixed parameters is used".
- The same section, on `embedding_model`: "This model is provided by Google as a TFHub module under an Apache-2.0 license. For openWakeWord, this model was manually re-implemented", and it "gains its strong performance from extensive pre-training on large amounts of data".
- `notebooks/converting_google_speech_embedding_model.ipynb` copies the weights of Google's model into that re-implementation: `reimplemented_model.set_weights(embedding_model.get_weights())`.
- Google's `speech_embedding` model on Kaggle (`google/speech-embedding`, TensorFlow1, version 1) lists its licence as Apache 2.0: www.kaggle.com/models/google/speech-embedding. The README's TF Hub link now returns 404. The archive that T29 converts (1,336,273 bytes, sha256 `0f626c42009c1eb916401b7b2800229a211e43100115bc591b9afbf1b60da27f`) downloads from tfhub.dev/google/speech_embedding/1?tf-hub-format=compressed, which redirects to it (read 2026-12-04).

**What the sources do not say**

- No upstream file gives `melspectrogram` or `embedding_model` a licence of its own. The "License" section names neither file. The "Pre-Trained Models" table lists only wake-word models, and the code keeps the two files apart from them (`FEATURE_MODELS`, not `MODELS`, in `openwakeword/__init__.py`), but no text says that the licence sentence leaves them out.
- The Apache 2.0 above is the licence of Google's original model. It is not a licence that openWakeWord gives to its `embedding_model` files.
- Issues #313, #338, #346, #348 and #357 (github.com/dscripka/openWakeWord/issues) ask this question. On 2026-11-28 all five are open, with no reply from the maintainer.

**What the owner decided (2026-11-28)**

- `melspectrogram` may be used commercially. The README describes it as a fixed-parameter transform, not as a trained model. This is the owner's decision, not an upstream licence.
- `embedding_model` may be used commercially. The owner was shown the "License" sentence above, was told that CC BY-NC-SA 4.0 does not allow commercial use, and answered "embedding ok". This is the owner's decision, not an upstream licence, and it does not change what the sources say.
- Check again if upstream answers one of those issues or changes its README.
