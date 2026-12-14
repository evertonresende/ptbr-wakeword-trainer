# ptbr-wakeword-trainer

Train your own **wake word in Brazilian Portuguese**, for free, and run it **on a phone**.

The pipeline makes thousands of synthetic utterances say your word, mixes them into hours of real Portuguese speech, trains a small [openWakeWord](https://github.com/dscripka/openWakeWord) head, and scores it the way a phone hears it: 80 ms audio blocks, streaming, on voices the model never saw.

> **Honest status.** Under the v2 frozen protocol (`27.42` listening h on 5 unseen test voices, December 2026), `jabuti` reached **84.3% recall at 1.386 false alarms/h** (`1.0%` hard negatives firing; worst voice `piper:jeff` `38.3%`; Common Voice test stream `2.136 FA/h` across `78` speakers) — failing the ≥85% recall and ≤1.0 FA/h v2 pass targets while clearing hard-negative (`≤2%`), size, and CPU latency (`p95 6.31 ms`, `RTF 0.0582`) targets. Under the original v1 run (November 2026, `7.83` listening h), `jabuti` reached **84.2% at 1.41 FA/h**, and the first word reached **70.5% at 0.38 FA/h**. **No real people (`ww.py real`) and no phone run have been measured yet.** Details, R0–R2 dev comparisons, and checkpoints: [RESULTS.md](RESULTS.md) and `results/jabuti-v2/`.

| At a glance (measured on `jabuti v2`) | Value | Record |
|---|---|---|
| Streaming test (`28.09 h` stream, 5 unseen voices) | **84.3% recall** (600 pos) · **1.386 FA/h** (27.42 h listening) · 1.0% hard negatives | [RESULTS.md](RESULTS.md), `results/jabuti-v2/final/report.json` |
| Common Voice pt-BR test stream (`78` speakers) | **2.136 FA/h** (`2.81 h`, 6 alarms, streaming) | [RESULTS.md](RESULTS.md), `results/jabuti-v2/final/report.json` |
| Streaming parity (TFLite vs `openwakeword.Model`) | **`1.69e-5`** max diff · identical triggers after 26-block warm-up | [Running on a phone](#running-on-a-phone) |
| Head & CPU bench (`1` thread, 80 ms block) | `213,889` params (`856,923 B` ONNX) · **p50 4.12 ms / p95 6.31 ms / RTF 0.0582** | `results/jabuti-v2/final/bench.json` |
| Automated CI suite | **372 pytest tests** (Python 3.11 & 3.13, Linux) | [tests.yml](.github/workflows/tests.yml) |

## Why

- Commercial wake word engines for mobile are paid per device, and most free tools are English-first.
- openWakeWord already has a good shared audio front-end (melspectrogram + speech embedding). A new word only needs a small head of ~214k parameters (`build_head()` in `ww.py`), trained in minutes on a GPU.
- The hard part is the data: voices, similar-sounding words, and real background speech in Portuguese. That is what this repo does.

## How it works

```mermaid
flowchart LR
  D["data (FLEURS pt_br + MLS pt + MUSAN + LibriSpeech)"] --> G["gen (Piper + Kokoro-82M, speaker-disjoint)"]
  G --> F["feats (2 s window + noise/reverb -> 16x96)"]
  F --> T["train (PyTorch MLP 214k, val-selected)"]
  T --> E["eval (28.09 h test stream + Common Voice, 80 ms blocks)"]
  E --> X["export_tflite (patched [1, 1760] + parity 1.69e-5)"]
```

1. **`data`**: downloads Piper pt-BR voices, the openWakeWord base models, and real Portuguese speech:
   - [FLEURS pt_br](https://huggingface.co/datasets/google/fleurs);
   - [Multilingual LibriSpeech pt](https://openslr.org/94);
   - LibriSpeech English, required in the full run and skipped with `--small`.
2. **`gen`**: [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) and Piper say three kinds of text:
   - your word;
   - the **hard negatives** (words that sound like it);
   - common sentences.
   It uses 40+ voices and voice mixes, with speed and intonation varied. Speakers are split so **test voices never appear in training**.
3. **`feats`**: places each clip at the end of a 2 s window over noise, other people talking, or room reverb, then turns it into openWakeWord embeddings (16 × 96).
4. **`train`**: a small MLP head (PyTorch). False alarms weigh more and more during training. The checkpoint is picked on a validation stream, never on the test.
5. **`eval`**: builds an 8.5 h test stream of real speech with 1,500 synthetic utterances inserted at known times. It runs `openwakeword.Model` block by block, like a phone, and reports:
   - recall;
   - false alarms per **listening** hour;
   - how often the hard negatives fire.
   Threshold and patience (consecutive blocks) are chosen on validation only.

## Quick start (Google Colab, GPU)

```bash
git clone <this repo> ww && cd ww
cp words/jabuti.json words/myword.json   # edit name, positives, hard_negatives
export WW_WORD=words/myword.json
nohup bash colab/run_all.sh > run.log 2>&1 &   # survives a notebook cell timeout
tail -F stage.txt   # "FAILED" here means: read the *.log of that step
```

- `WW_SMALL=1 bash colab/run_all.sh` runs the same script in a tiny version (`--small` on every step), to check the setup. Or run `python ww.py all --small` by hand.
  - A small run has no test: the test clips are not made, and a fixture (a stream built like the dev stream, from the dev sources and clips, in `work/stream_fixture_*`) takes the test's place in `eval` (`fixture_*` keys in `report.json`) and in `export_tflite.py sample --small`. Its numbers are no result.
- `WW_DEV_ONLY=1` passes `--dev-only` to every `ww.py` call: no test clip, no test stream, no test key in `report.json`, and no `sample` (with `WW_SMALL=1` as well, the fixture runs as above). Use it for every run that picks between recipes.
- `WW_SAVE=<folder> bash colab/run_all.sh` copies `stage.txt`, `run_info.txt`, the `*.log`, the small `out/` files (`report.json`, `val_pick.json`, `head.pt`, `<name>.onnx`, `wake.json`, `bench.json`, `check.wav`) and the two base `models/*.onnx` into `<folder>` after success and after failure. Point it at a mounted drive on Colab so the results survive a dead runtime. It publishes only what the script registered as written by this run, whatever the dates of the files: `stage.txt` and `run_info.txt` start over at each run, each stage's log, and the `out/` files of each stage that ended well; an `out/` file left by an earlier run is not published. Use a new folder for each run: if `<folder>` already holds the output of an earlier publication (`stage.txt`, `run_info.txt`, `work.tar` or `test.tar`), or is not a folder the run can use, the run ends in `FAILED` before it writes anything. Otherwise a file of yours in `<folder>` changes only if this run writes a file of the same name there: it is replaced (a log such as `run_all.log` or `setup.log`, `report.json`, `val_pick.json`, `head.pt`, `<name>.onnx`, `wake.json`, `bench.json`, `check.wav`, a base `models/*.onnx`, `work.tar.sha256`, `test.tar.sha256`; a link of yours with such a name stays a link and the file it points to is overwritten; a link to nothing stays as it is, and that file is not published, except `work.tar.sha256` and `test.tar.sha256`, which the script creates through the link), and a `work.tar.tmp` or `test.tar.tmp` of yours is overwritten by the pack, then renamed to the tar or removed. A name this run did not write stays as it is (after an `eval` failure, a `report.json` of yours stays next to the new `head.pt`), and so does every other name. What the script says on stderr (why it refused, a `tar` or `ww.py cache` error) is also kept in `run_all.log` and copied with the rest, because the `run.log` of the `nohup` line stays in the run folder.
  - It also packs `work/` into `<folder>/work.tar` after `feats` and after `eval`, with `work.tar.sha256` next to it. Each base stream goes in as its manifest and the shards it lists; leftovers of an interrupted publication stay out. Without `WW_SMALL` and `WW_DEV_ONLY`, the official test files (the test clips and the test stream) go apart into `test.tar` (and its `.sha256`), never into `work.tar`.
- `WW_CACHE=<save folder of an earlier run>` unpacks that run's `work.tar` into `work/` before `data`; `WW_TEST_CACHE=<save folder of the run that made the test files>` also unpacks its `test.tar` (not allowed with `WW_SMALL` or `WW_DEV_ONLY`); `WW_HEAD=<save folder of the chosen run>` copies its `head.pt` and `<name>.onnx` into `out/` and skips `train`. The run refuses a `work.tar` that holds a test file, refuses a tar member that is not a regular file with a flat name (a link, a `..` path), refuses `WW_SAVE` equal to any of the three folders it reads, and a run folder that is one of them or inside one, by the same path or through a link, before it writes anything, and checks both tars (members, content, sha256) before it unpacks either: for each split the run needs, the report in that folder must list the shards, and the tar must hold exactly that list, in order and with the same sha256 (a single-file v1 cache has no hash, so it is refused). The same check runs again on `work/` before `eval`, which also stops if `head.pt` or the ONNX does not have the sha256 there. After the unpack, `ww.py drop` deletes what the cache cannot give this run (`work/provenance.json` records what each file was built from) and `run_info.txt` gets `cache_drop: <names>`; it also records `cache:`, `test_cache:`, `head:` and `onnx:`.
- `run_info.txt` is written after `setup` and records the UTC date, the commit SHA, the command, `WW_SMALL`, the GPU name, the CPU model, `nproc`, `avx: yes|no`, the RAM and the versions of Python, torch, onnxruntime, openwakeword, kokoro and piper-tts; the disk use of `data voices models work out` is appended at the end. The old file (and the old `stage.txt`) is removed before `setup`, so a failed setup never leaves the previous run's record behind.
- After a small run, delete `work/` and `out/` before the real run: the scripts keep finished steps, and stop if `work/` belongs to another word or another `--small`.
- Every step can also run alone: `python ww.py data|gen|feats|train|eval|bench`. `bench` runs after `eval` and before `sample`, with the same `--small` and `--dev-only` flags.
- Outputs:
  - `out/<name>.onnx` (the head);
  - `out/report.json` (all the curves);
  - `out/report.json` → `threshold_from_val` and `patience_from_val` (the operating point, chosen on validation; `ww.py real` uses it).
  - `out/report.json` → `shards_sha256` (the sha256 of each stream shard), `head_sha256` and `onnx_sha256` (the head and the ONNX `eval` measured).
  - `out/wake.json`: a manifest for any openWakeWord-style runtime: the file names of the head and of the two feature models, their sha256, the sample rate, the 1280-sample block, the threshold and patience of `report.json`, the 26 warm-up blocks and the phrase. The file names are bare, because `WW_SAVE` copies the three ONNX files flat.
  - Optional v2 switches used during exploration and evaluation: `WW_MUSAN_TRAIN=1` adds the MUSAN training noise slice to training batches; `WW_MINE=1` with `WW_MINE_HEAD=<path>` mines windows scored ≥ 0.5 into `work/feat_mined.npy` before `train`; `WW_CV=1` enables Common Voice pt-BR supplementary FA streams (and `WW_CLONE=1` enables Chatterbox voice cloning when `MDC_API_KEY` is provided via environment / Colab secret).
  - `out/bench.json`: `ww.py bench` streams 600 s of shard 0 of the test stream (300 s of the fixture with `--small`; dev shard 0 with `--dev-only`) through `openwakeword.Model` on one CPU thread, one 80 ms block at a time, and records `p50_ms`, `p95_ms`, `mean_ms` and `rtf` (mean ÷ 80 ms) without the first 26 blocks, plus `blocks`, `threads`, `head_params` and the bytes of each model file that exists (the head ONNX, the two feature ONNX files, the TFLite files). A shard shorter than the length stops the run. Measured in T27 final (`results/jabuti-v2/final/bench.json`, 2026-12-14 UTC, Colab T4 runtime CPU, 1 thread): `p50 4.12 ms`, `p95 6.31 ms`, `mean 4.65 ms`, `RTF 0.0582` over `7,474` blocks (`head_params` `213,889`).

**What to expect**
- **v1 baseline** (`bash colab/run_all.sh` on `jabuti`, 2026-11-28 UTC, Colab T4; `results/jabuti/{run_info.txt,stage.txt}`):
  - **Disk:** 6.1G of `data`, 181M of `voices`, 2.4M of `models`, 4.2G of `work` and 3.9M of `out`.
  - **Speed:** `gen` produced 15,543 clips in 29m31s, and `train` took 12m42s for the whole stage (inside those 12m42s, building the 3.71 h validation stream took 11m02s and the 20,000 steps + ONNX export took 1m31s).
- **v2 full baseline R0** (`bash colab/run_all.sh`, 2026-12-04/05 UTC, Colab T4; `results/jabuti-v2/r0/{run_info.txt,stage.txt}`):
  - **Disk:** `12G` `data`, `181M` `voices`, `2.4M` `models`, `6.8G` `work`, `4.1M` `out` (with Common Voice streams in T27 final `results/jabuti-v2/final/run_info.txt`, `work` is `7.4G`).
  - **Speed:** end-to-end `5h 14m 36s` (`gen` 28m03s, `feats` 59m09s, `train` 51m00s including 15.31 h dev stream, `eval` 2h52m51s including 28.09 h test stream build and 4,849 s `openwakeword.Model` pass, `bench` 39s). Restoring R0's caches in T27 final with `WW_CV=1` ran in `1h 58m 25s` (`eval` 1h50m41s, `bench` 45s).
- **Memory:** feature extraction runs real speech and common sentences through up to `WORKERS` ONNX processes (`min(os.cpu_count(), 6)` in `ww.py`, one thread each), and embeds `noise`, `pos` and `neg` with `AudioFeatures.embed_clips(..., ncpu=os.cpu_count())`, while full stream construction holds int16 shards briefly in RAM (~7.3 GB RSS during R0's 28.09 h test stream build on a 12.7 GiB runtime). Use a machine with plenty of RAM or keep streams sharded (`SHARD_H = 8.5`).

⚠️ **What has and has not run.** v1 (`jabuti` and the first word) and v2 (**R0**, **R1**, **R2**, **T26 smoke**, and **T27 final** + `ww.py bench` + `export_tflite.py` mel/head/check) ran on Colab T4 runtimes (details in [RESULTS.md](RESULTS.md) and `results/jabuti-v2/`). Still **not run**:
- real people measured with `python ww.py real` (owner action O2 pending);
- running any trained model on a phone;
- a full cloning run (**R3**, skipped after T26 smoke hit `3.175 s/clip > 3.0 s/clip`);
- the leave-one-voice-out script on `jabuti` (script not included in this repo);
- `diag.py` on the `jabuti` model.

Report what breaks.

## Choosing a word

A JSON file in `words/`:

```json
{ "name": "jabuti",
  "positives": ["Jabuti", "Ei, Jabuti", "Oi, Jabuti"],
  "hard_negatives": ["jabuticaba", "jaburu", "já busco", "tatu", "minuto"] }
```

- **3 syllables or more** is easier than 2. Rare sound combinations help.
- **`hard_negatives` matter most.** Include:
  - words that start the same;
  - words that end the same;
  - short phrases with the same syllables;
  - names people say near the device.
- A phrase that sounds *exactly* like the word cannot be learned as a negative; it will trigger. In our runs, one near-homophone was the main false trigger.
- **Test with people.** Have each person say the word ~20 times and talk normally for 1 minute, then run `python ww.py real <folder>`. Synthetic voices are not enough to promise anything.

## Running on a phone

`python export_tflite.py mel` and `python export_tflite.py head` give you three TFLite files. Extra packages: `pip install tflite ai-edge-litert tensorflow`. `check` needs a CPU with AVX.

**Measured on jabuti v2 (`T27`, 2026-12-14 UTC, commit `bbaf583`)** and **v1 (`2026-11-28` UTC, `904bf4e`)** with `python export_tflite.py mel`, `python export_tflite.py head` and `python export_tflite.py check out/check.wav --reference out/reference.json`, in Colab runtimes (Tesla T4 GPU attached; TFLite runs on CPU through XNNPACK with AVX):

| Measure | v2 (`T27`, 2026-12-14) | v1 (2026-11-28) |
|---|---|---|
| mel, maximum difference TFLite vs ONNX | `7.6293945e-06` | `1.5258789e-05` |
| embedding, maximum difference TFLite vs ONNX | `3.4332275e-05` | `3.4332275e-05` |
| head on one fixed random input (raw score, not a diff) | TFLite `0.9999492`, ONNX `0.9999492` | TFLite `0.9984748`, ONNX `0.9984748` |
| streaming after 26 warm-up blocks, max diff TFLite vs `openwakeword.Model` | `1.6927719116210938e-05` | `1.1414289474487305e-05` |

At the v2 validation operating point (`thr=0.99`, `patience=3`), both sides trigger at `[36.96, 54.4, 62.0, 69.2]` s (`disparos iguais: sim`). In v1 (`thr=0.995`, `patience=3`), both triggered at `[53.76, 60.72, 64.16, 67.52]` s (v1 recorded `tflite 2.18.0`, `ai-edge-litert 2.4.1` and `tensorflow 2.21.0`).

| File | Input | Output |
|---|---|---|
| `melspectrogram_1760.tflite` | 1760 samples (int16 values as float32) | 8 × 32 |
| `embedding_model.tflite` | 76 × 32 × 1 | 96 |
| `<name>_head.tflite` | 16 × 96 | score 0–1 |

**Per 1280-sample block (80 ms at 16 kHz):**
1. Keep the last 1760 samples (the buffer starts with 480 zeros). Run the mel model on them, transform `x / 10 + 2`, and append the 8 new frames to a 76-frame window that starts filled with 1.
2. Run the embedding model on that window and append the result to a 16-row window that starts filled with 0.
3. Run the head on the 16 rows.

**When to fire:** ignore the first 26 blocks (warm-up). Fire after `patience` consecutive blocks ≥ threshold, then stay deaf for 1 s. The count of consecutive blocks does not restart after firing (`tests/test_scoring.py` pins this).

**Checking your port:**
- `python export_tflite.py sample out/check.wav` builds the wav the check needs from shard 0 of the test base stream, the first shard that `work/stream_test.json` lists (test voices only, never trained on). The single file `work/stream_test.npz` of the old cache is only the fallback when no manifest publishes the stream. It keeps at least 30 s of real speech without any inserted word, at least 5 positives and 5 hard negatives with 1 s before and 1.5 s after each, at most 3 minutes in total, and prints the events it used with their times. It starts the wav with free speech so the events never land in the 26-block warm-up that `check` discards. `colab/run_all.sh` runs it right after `eval`, and `WW_SAVE` copies the wav out. With `--small` it reads the whole smoke fixture instead (a small run has no test, and one 0.1 h smoke shard can hold fewer than 5 hard negatives), and a `WW_DEV_ONLY` run without `WW_SMALL` skips it. The wav is never committed.
- `python export_tflite.py check out/check.wav --reference out/reference.json` compares TFLite against ONNX and against `openwakeword.Model`. It reads `threshold_from_val` and `patience_from_val` from `out/report.json` and runs `ww.triggers` on both score series, so the answer is about the operating point the phone will use, not about an arbitrary 0.95. It prints the maximum difference after warm-up, the trigger times of each side, and one line `disparos iguais: sim` or `disparos iguais: não`.
- The reference JSON has the exact mel frames, embeddings and scores per block, so a port in another language can be unit-tested against it.

Why the mel model is patched: the original has a dynamic `[1, 1]` input. Mobile runtimes without tensor resize silently run it with the wrong size, so the input is fixed to `[1, 1760]`.

## Repo layout

| File | What |
|---|---|
| `ww.py` | the whole pipeline (data, gen, feats, train, eval, real) |
| `words/*.json` | one wake word per file |
| `export_tflite.py` | TFLite export and checks for mobile |
| `diag.py` | recall per voice, and which hard negatives fired |
| `colab/` | dependency setup and the full run |
| `tests/test_scoring.py` | the scoring rules (triggers, patience, false alarms per hour) |

Code comments are in Portuguese.

## License

- Code: [Apache 2.0](LICENSE).
- Datasets, voices and base models have their own licences: see [THIRD_PARTY.md](THIRD_PARTY.md).
- ⚠️ openWakeWord base models: commercial use of `melspectrogram` and `embedding_model` is the owner's decision (2026-11-28), not an upstream licence; the upstream README puts all of its included pre-trained models under CC BY-NC-SA 4.0 (non-commercial). Sources and decision: [THIRD_PARTY.md](THIRD_PARTY.md#openwakeword-base-models).
