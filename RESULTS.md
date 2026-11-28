# Results (November 2026)

Two words were trained with this pipeline. The `jabuti` section is the official run of the example word in `words/jabuti.json`; the rest of the file is the first word.

## jabuti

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
