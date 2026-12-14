# Results (November–December 2026)

Two words were trained with this pipeline. `jabuti v2` (December 2026) is the follow-up evaluation under a frozen multi-hour protocol with speaker-disjoint MLS readers, held-out MUSAN noise slices, exact per-voice counts, Wilson/Poisson 95% confidence intervals, and committed manifests in `results/jabuti-v2/`. The `jabuti` (November 2026) section is the original v1 run of `words/jabuti.json`; the rest of the file is the first word.

## jabuti v2 (December 2026)

Frozen targets and protocol ([docs/PLAN.md](docs/PLAN.md#v2-targets)) evaluated in two full test runs only: baseline **R0** (`af60373`, test #1) and **T27 final** (`bbaf583`, test #2), with all recipe comparisons (**R1**, **R2**, **T26 smoke**) judged strictly on the shared dev base stream (`val`, 14.84 listening hours).

- **Feature chain:** T29 ended in a final Fail (**no clean chain**: step 2 measured `C2 2.913e+01` and C5 `65,893,849` elements over rule with clean dev recall `0.865` vs stored `0.920`; step 4 measured clean vs TF1 archive `4.578e-05`, upstream ONNX vs archive `1.531e+01`, and copy-by-position vs upstream ONNX `1.531e+01`). Therefore every v2 number (stored R0 embeddings, official streaming pass, bench, TFLite export check, and Common Voice supplementary streams) and the committed `results/jabuti-v2/*/wake.json` files use the upstream openWakeWord v0.5.1 feature files (`melspectrogram.onnx` and `embedding_model.onnx`).
- **T27 final run provenance:**
  - **Command:** `WW_CV=1 WW_CACHE=<local>/r0_cache WW_HEAD=<local>/r0_cache WW_TEST_CACHE=<local>/r0_cache WW_SAVE=<local>/save_t27_final bash colab/run_all.sh` (identical checkpoint `head.pt` `661e14c7...b480` and `jabuti.onnx` `e8f86173...809d` as R0, plus Common Voice pt-BR supplementary streams).
  - **Date:** 2026-12-14 UTC (`date_utc: 2026-12-14T10:26:24Z`; `10:25:59` → `12:24:24 ALLDONE` in `results/jabuti-v2/final/stage.txt`), followed on the same runtime by TFLite export + second `ww.py bench`.
  - **Machine:** Tesla T4 GPU, Intel(R) Xeon(R) CPU @ 2.00GHz (`nproc: 2`, `avx: yes`), 12.7 GiB RAM, Python 3.13.18 (`torch 2.14.1+cu130`, `onnxruntime 1.32.0`, `openwakeword 0.6.0`, `kokoro 0.9.4`, `piper-tts 1.8.0`).
  - **Commit:** `bbaf5831235ac845d320854521fbfee7401d7aa4`.
  - **Artifacts:** `results/jabuti-v2/final/{report.json,run_info.txt,stage.txt,bench.json,wake.json}` and `results/jabuti-v2/r0/{report.json,run_info.txt,stage.txt,bench.json,wake.json}`.

### v2 target table (T27 final, `test_streaming_official` + `bench.json`)

| Metric | Pass (must) | Goal | Measured (T27 final) | Verdict |
|---|---|---|---|---|
| FA/h on test base stream (`27.42` listening h; FLEURS + MLS + MUSAN + TTS) | point ≤ 1.0 **and** 95% upper ≤ 1.5 (on ≥ 24 listening h) | point ≤ 0.5 and upper ≤ 1.0 | **1.386 FA/h** `[0.981, 1.902]` (38 alarms in 27.42 h: 35 real speech, 3 TTS sentences) | **Fail** |
| Recall on 5 unseen test voices (600 pos, dev pick `thr=0.99, patience=3`) | ≥ 85% (v1: 84.2%) | ≥ 90% | **84.3%** `[81.2%, 87.0%]` (506 / 600) | **Fail** |
| Worst of the 5 test voices | reported | ≥ 70% | **`piper:jeff`: 38.3%** `[30.1%, 47.3%]` (46 / 120) | Reported (below Goal) |
| Hard negatives that fire (`test_streaming_official`, 600 clips) | ≤ 5% | ≤ 2% | **1.0%** | **Goal** |
| Size | head ≤ 250k params and ≤ 1.0 MB ONNX; feature models apart | — | **213,889 params**, **`jabuti.onnx` 856,923 B** (`melspectrogram.onnx` 1,087,958 B; `embedding_model.onnx` 1,326,578 B) | **Pass** |
| CPU latency, 1 thread (mel + embedding + head per 80 ms block, `7,474` blocks) | p50, p95 and RTF reported | RTF ≤ 0.1 **and** p95 ≤ 8 ms | **p50 4.12 ms**, **p95 6.31 ms**, **mean 4.65 ms**, **RTF 0.0582** | **Goal (both marks)** |
| Real voice (`O2`, `ww.py real`) | recall (Wilson 95% CI) + talk FA/h; `not run` while pending | — | **`not run`** | **`not run`** |
| Phone run | out of scope | — | **`not run`** | **`not run`** |

Note on TFLite sizes (recorded in `results/jabuti-v2/final/bench.json` after step 3 export on 2026-12-14 UTC): `jabuti_head.tflite` 861,880 B, `melspectrogram_1760.tflite` 1,092,516 B, `embedding_model.tflite` 1,330,312 B.

### R0 and final official test results (same head, upstream feature chain)

Because neither R1, R2, nor T26 beat R0 on dev (`val`), T27 scored the exact R0 checkpoint (`head_sha256` `661e14c7...b480`, `onnx_sha256` `e8f86173...809d`) on the identical cached test base shards (`28.09` stream h, `27.42` listening h). Consequently, all base-stream metrics in `results/jabuti-v2/r0/report.json` and `results/jabuti-v2/final/report.json` are bit-for-bit identical:

- **Important training-pool note (T24 F-a):** Under the v2 held-out reader split (`11` MLS readers in dev for `12.21` listening h, `28` MLS readers in test for `21.33` listening h, up to `4.0` h per reader), only **`46` MLS files from `3` training readers** (~`0.2` h of MLS) remained for R0's training pool (alongside `2,793` FLEURS train files and `2,703` LibriSpeech dev-clean files), whereas v1 trained on `9,000` MLS files (~`37` h).
- **R0 provenance:** `bash colab/run_all.sh` (2026-12-04T22:50:38Z → 2026-12-05T04:04:59Z, `af6037396b8dd8f549bdf42f32d08573274effbf`, Colab Tesla T4, 12.7 GiB, Python 3.13.16). R0 initial bench: `p50 3.74 ms`, `p95 5.70 ms`, `mean 4.17 ms`, `RTF 0.0521` (`7,474` blocks, 1 thread).
- **Batch recall-at-FA reference (`recall_at_fa`):** on dev (`val`), best recall at `FA/h ≤ 0.5` is `92.0%` at `0.404 FA/h` (`thr=0.99, patience=3`), and at `FA/h ≤ 1.0` is `92.8%` at `0.876 FA/h` (`thr=0.98, patience=3`). On test (`test_curves_batch`), no operating point cleared `FA/h ≤ 0.5`; at `FA/h ≤ 1.0`, best batch point is `82.2%` `[78.9%, 85.0%]` at `0.802 FA/h` `[0.503, 1.215]` with `0.17%` hard negatives firing (`thr=0.99, patience=4`).

| Held-out test voice (`n = 120` each) | Hits | Recall | Wilson 95% CI |
|---|---|---|---|
| `kokoro:am_michael` | 117 | **97.5%** | `[92.9%, 99.1%]` |
| `kokoro:af_sarah` | 116 | **96.7%** | `[91.7%, 98.7%]` |
| `kokoro:pm_santa` (Brazilian) | 114 | **95.0%** | `[89.5%, 97.7%]` |
| `kokoro:bf_emma` | 113 | **94.2%** | `[88.4%, 97.1%]` |
| `piper:jeff` (Brazilian speaker base) | 46 | **38.3%** | `[30.1%, 47.3%]` |

| Base test source | Alarms | Listening h | FA/h | Poisson 95% CI | Speakers |
|---|---|---|---|---|---|
| MLS pt (`test` + held-out `train` readers) | 29 | 21.33 | 1.36 | `[0.91, 1.95]` | 38 |
| TTS sentences | 4 | 1.18 | 3.39 | `[0.92, 8.67]` | — (5 test voices) |
| MUSAN noise slice (test) | 1 | 2.00 | 0.50 | `[0.01, 2.78]` | no speaker ids |
| FLEURS pt_br `test` | 4 | 3.24 | 1.23 | `[0.34, 3.16]` | not recorded (`null` in `splits`) |

### Dev comparisons and recipe choices (`val`, 14.84 listening h)

All recipe comparisons ran on Colab Tesla T4 (Intel Xeon 2.00 GHz, 12.7 GiB RAM, upstream feature chain) on the same cached `15.31` h (`14.84` listening h) dev base stream (`kokoro:bm_daniel` 133, `kokoro:hf_beta` 133, `kokoro:af_nicole` 134 positives; 21 MLS readers + 2.01 h MUSAN + 0.83 h TTS):

| Run | Command & variable | Date (UTC) & SHA | Dev Recall | Dev FA/h | Hard negs | Choice & reason |
|---|---|---|---|---|---|---|
| **R0** | `bash colab/run_all.sh` (v1 recipe on v2 split: 46 MLS train files) | 2026-12-04 (`af60373`) | **92.0%** `[88.9%, 94.3%]` (`368/400`) | **0.404** `[0.148, 0.880]` (`4` real, `2` TTS) | **1.75%** | **Winner** (`thr=0.99, patience=3`, step 18,000) |
| **R1** | `WW_DEV_ONLY=1 WW_MUSAN_TRAIN=1 WW_CACHE=…` (+301 MUSAN train noise slices, 21,083 windows) | 2026-12-05 (`45f344b`) | **91.25%** `[88.1%, 93.6%]` (`365/400`) | **0.472** `[0.190, 0.972]` (`6` real, `1` TTS) | **1.0%** | Dropped: passes rule (`≤0.5` FA/h, `≤10%` hn), lower dev recall than R0 |
| **R2** | `WW_DEV_ONLY=1 WW_MINE=1 WW_CACHE=… WW_MINE_HEAD=…` (mine R0 negs ≥ 0.5) | 2026-12-05 (`45f344b`) | **92.0%** `[88.9%, 94.3%]` (`368/400`) | **0.404** `[0.148, 0.880]` (`4` real, `2` TTS) | **1.75%** | Dropped: frozen mining rule selected **`mined: 0`** windows on R0's own training negatives, so R2's training repeated R0's identically (does not show mining failed on unseen data) |
| **T26 smoke** | `WW_SMALL=1 WW_DEV_ONLY=1 WW_CV=1 WW_CLONE=1` (Chatterbox voice cloning on Common Voice pt-BR) | 2026-12-14 (`6ffca25`) | — (smoke fixture, not comparable) | — | — | **R3 skipped (D3 fallback):** cloning measured **`3.175` s/clip** (`> 3.0` s/clip cap), so cloning stopped at smoke and R0 remained the final recipe |

### Common Voice pt-BR supplementary streams (T27 final, `WW_CV=1`)

Measured in `results/jabuti-v2/final/report.json` (`extra_streams`, upstream feature chain, `thr=0.99, patience=3`), with disjoint speakers drawn from Common Voice Scripted Speech 26.0 Portuguese (`202` total speakers across the archive, `0` speaker IDs in git):

| Stream | Speakers | Listening h | Alarms | FA/h | Poisson 95% CI |
|---|---|---|---|---|---|
| `val.common_voice` (`batch`) | 74 | 2.074 | 5 | **2.411** | `[0.783, 5.625]` |
| `test.common_voice` (`batch`) | 78 | 2.809 | 5 | **1.780** | `[0.578, 4.154]` |
| `test.common_voice` (`streaming_official`) | 78 | 2.809 | 6 | **2.136** | `[0.784, 4.649]` |

### T27 TFLite export and parity check (`export_tflite.py`)

Measured on 2026-12-14 UTC on the same Colab Tesla T4 runtime (`bbaf583`, TensorFlow CPU XNNPACK / LiteRT delegate, AVX):
- **mel** max abs diff TFLite vs ONNX: `7.6293945e-06`
- **embedding** max abs diff TFLite vs ONNX: `3.4332275e-05`
- **head** on fixed random input: TFLite `0.9999492`, ONNX `0.9999492`
- **streaming** TFLite vs `openwakeword.Model` after 26 warm-up blocks: `1.6927719116210938e-05`
- **Triggers at dev pick (`thr=0.99, patience=3`):** `[36.96, 54.4, 62.0, 69.2]` s on both sides (`disparos iguais: sim`)

## jabuti (v1, November 2026)

Official run of the example word (`words/jabuti.json`), full pipeline on Colab.

- **Command:** `bash colab/run_all.sh` (no `WW_SMALL`).
- **Date:** 2026-11-28 UTC (`date_utc: 2026-11-28T02:58:47Z`; the run went from `02:58:08` to `06:41:01` in `stage.txt`).
- **Machine:** Tesla T4 GPU, Intel(R) Xeon(R) CPU @ 2.00GHz, 12.7 GiB of RAM.
- **Commit:** `904bf4e96a6c2493863b5d2c447db76201ecf9eb`.

Command, `date_utc`, machine and commit come from `results/jabuti/run_info.txt`; the stage start and end times come from `results/jabuti/stage.txt`.

| Set | Recall | FA/h (listening h) | Stream | Hard negatives that fire |
|---|---|---|---|---|
| Test, streaming | **84.2%** (600 positives) | **1.41** (11 alarms in 7.83 h: 4 in real speech, 7 in TTS sentences) | 8.49 h | 0.5% |

- **Threshold and patience:** 0.995 and 3 consecutive blocks, both taken from validation (`threshold_from_val`, `patience_from_val`), not from the default. On that validation point the recall was 93.5% at 0.31 FA/h (3.23 h listening, 1 alarm in a TTS sentence).
- **FA/h** divides by the listening hours, which exclude the time inside the inserted word and hard-negative windows. The stream hours are shown with their own label.
- **Verdict against the target (≥80% at ≤1 FA/h):** the recall clears the target; the false alarm rate does not. The result is reported as it is.

Every number above is from `results/jabuti/report.json` (`test_streaming_official` and `val_at_pick`).

## First word (November 2026)

The first word trained with this pipeline was a 3-syllable Brazilian Portuguese word. The word itself is not published; the numbers and the lessons are.

**Verdict: below the target.** The target was ≥80% detection with ≤1 false alarm per hour. The best balanced model (round 1) reached **70.5% at 0.38 false alarms/h**. All numbers come from **synthetic voices only** (machine not recorded): no real people were tested yet.

### Official test

- 5 voices that never appeared in training.
- One 8.5 h stream: real Portuguese speech (FLEURS + MLS) with 1,500 synthetic utterances inserted.
- `openwakeword.Model` fed in 80 ms blocks, like a phone.
- Threshold and patience chosen on validation only. In round 2 no point passed validation, so the test used the default (threshold 0.99, patience 4).

| Model | Recall | False alarms/h | Hard negatives that fire |
|---|---|---|---|
| **Round 1 (chosen)** | **70.5%** (600 utterances) | **0.38** (3: 1 in real speech, 2 in TTS sentences) | **1.7%** |
| Round 2 | 84.0% | 2.17 (17) | 19.8% |
| Round 3 | 71.7% | 1.92 (15: 9 in real speech, 6 in TTS sentences) | 1.2% |

These numbers were measured before one scoring fix: several triggers inside the same TTS sentence then counted as 1 alarm; `ww.py` now counts each one. The real false alarm rate can be a little higher than shown.

False alarms/h = alarms ÷ **listening** hours (7.83 h). Time inside the inserted word and hard-negative windows does not count. Dividing by the whole stream (8.5 h) would make the number ~8% better than it is.

### Round 2: a lesson about fair augmentation

**Round 2 changed three things against round 1:**
- the word may end up to 0.8 s before the end of the window (round 1: up to 0.3 s);
- pitch and speed vary ±15% (round 1: ±8%);
- 6 copies of each utterance (round 1: 4).

Only round 1 (default) and round 3 (`WW_END_JITTER=0.8`) can be rerun from this code.

**What happened:** it found more words, but fired on many more hard negatives. The cause was the setup, not the model: only the word got the 0.8 s delay, and the hard negatives stayed at 0.3 s. On validation, 96% of the hard-negative triggers came 0.52–0.78 s after the end of the word. That is exactly the range where the word became a positive and the hard negatives never appeared as negatives.

**Round 3 was the fair rerun:** the round 1 recipe with the same 0.8 s delay on both (`WW_END_JITTER=0.8`). The recall gain disappeared (71.7%) and false alarms went up (1.92/h). On validation it looked like round 1 (76.1% at 0.31/h). But 3.2 h of listening is not enough to measure false alarms: a single alarm is already 0.31/h.

**Lessons:**
- Augment positives and negatives the same way.
- Validate false alarms on many hours of audio.

### Round 1: recall per voice (test, batch scoring)

| Voice | Recall |
|---|---|
| kokoro:am_michael | 95.0% |
| kokoro:pm_santa (Brazilian) | 86.7% |
| kokoro:af_sarah | 85.8% |
| kokoro:bf_emma | 70.8% |
| **piper:jeff** (built from recordings of a Brazilian speaker) | **13.3%** |

On validation, a whispery voice (kokoro:af_nicole) reached 53.7%; the other two reached 91.0% and 81.3%.

Hard negatives that fired at the chosen point: 8 triggers in batch scoring, 10 in the official streaming test. The main one was a phrase that sounds almost the same as the word (4 of 11). The others were single cases.

### Why it did not reach the target

1. **New voices vary too much.** In leave-one-voice-out tests (script not included), recall per held-out voice went from 31% to 98%, for both Piper and Kokoro voices. With ~40 synthetic voices the head still does not generalize well to a new voice, and every real person is a new voice.
2. **High scores last only a few blocks, but that is not the bottleneck.** On validation, recall drops from 90.8% (1 block) to 75.4% (4 in a row). Nothing turned that into recall without bringing false alarms:
   - a "k of n blocks" rule reached 78.9% at ≤1 false alarm/h (script not included);
   - keeping the score high for longer (round 3) reached 71.7%.

### Next steps

1. **Real recordings.** About 5 minutes per person: the word ~20 times plus 1 minute of normal talk. Then run `python ww.py real <folder>`. This is the only way to know the real-world recall.
2. **More real timbres in training.** Use voice conversion toward real Brazilian voices, for example Common Voice pt (CC0). Check each model's licence first.
3. **Base model licence.** Commercial use of the openWakeWord `melspectrogram` and `embedding_model` is the owner's decision (2026-11-28), not an upstream licence. Next: check again if upstream changes its licence text. See [THIRD_PARTY.md](THIRD_PARTY.md#openwakeword-base-models).
