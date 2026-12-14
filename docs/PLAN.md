# Plan: ready to publish

Rules for every task: [AGENTS.md](../AGENTS.md). This plan was written on 2026-11-27 from the code at commit `89a97c0`.

## Definition of done

- **A1.** `.venv/bin/python -m pytest` is green, and the GitHub Actions test workflow is green on the last commit.
- **A2.** `colab/run_all.sh` ran from start to end on Colab with `words/jabuti.json` (`stage.txt` ends in `ALLDONE`). `RESULTS.md` has a "jabuti" section with the official result (recall, FA/h, hard negatives), whatever it is.
- **A3.** `export_tflite.py mel`, `head` and `check` ran on the jabuti model (Colab, CPU with AVX). The README gives the maximum difference measured and says whether the triggers match.
- **A4.** README and RESULTS claim nothing that did not run. The "not run" notes are up to date.
- **A5.** The leak sweep is clean. (2026-11-29: the repo is public now. A5 holds for `origin/main` (T13), but not yet for all that GitHub serves: it still serves by SHA the 20 commits from before D1, and their root `89a97c0` still has the footer that D1 removed. See T17 and open question 7.) (2026-11-29, later: GitHub Support closed the deletion request with no action, because the account is on GitHub Free. T18 makes the last line of the message of `89a97c0` an allowed case, so A5 holds for `origin/main` with one recorded residue in what GitHub serves by SHA. See T18.)

## Gates

| Gate | Meaning |
|---|---|
| none | Runs on the local machine or in CI: code, tests, docs, small scripts. |
| GPU | Needs a Colab runtime (GPU, or a CPU with AVX for TFLite). Never on the local machine. |
| DONO | Only the repo owner can do or decide it (history rewrite, missing facts). |

## Principles

1. Everything that will run on Colab is tested first, locally and in CI, with stubs or tiny synthetic data. A Colab run is expensive; a local test is cheap.
2. The Colab run uses a commit that already has green CI. Its SHA, date and machine are recorded by the run itself.
3. Code first, then GPU runs, then docs, then the leak sweep, then the final CI check.
4. The result is reported as it comes out. No re-tuning after seeing test numbers.
5. A failure on Colab becomes a fix task `F-xx`: a local test that reproduces it (red), the fix (green), then the GPU step runs again.

## Order and dependencies

```
D1 (DONO) ─────────────────────────────────────┐
T01 CI ────────────────────────────────────────┤
T02 stamp ─────────────────────────────────────┤
T03 run_all tested ─> T04 run record ─> T05 check audio + triggers ─┤
                                                                    v
                    T06 smoke (GPU) ─> T07 full run (GPU) ─┬─> T08 export (GPU) ─> T10 README export
                                                           └─> T09 RESULTS jabuti
                    T09 + T10 + T14 ─> T11 claims audit ─> T12 leak sweep ─> T15 base-model licence ─> T16 clean-up + CI ─> T13 final check ─> T17 public repo ─> T18 pre-D1 footer
T04 ─> T14 run-record hygiene ─> T11
```

| Step | Tasks | Can run in parallel |
|---|---|---|
| 1 | D1, T01, T02, T03 | yes (different files) |
| 2 | T04, then T05 | no (both edit `colab/run_all.sh`) |
| 3 | T06, then T07, then T08 | no (same runtime) |
| 4 | T09, T10 | yes (RESULTS.md vs README.md) |
| 5 | T11, T12 | no |
| 6 | T15, then T16 (T16 ends with T13) | no (T13's evidence must cover T15's edits) |
| 7 | T17 | no (after T13) |
| 8 | T18 | no (after T17) |
| any time before T11 | T14 | yes, but not at the same time as T10 (both edit `README.md`) |

| Id | Title | Gate | Depends on | Effort |
|---|---|---|---|---|
| D1 | Decide on the name footer in the history | DONO | — | owner decision |
| T01 | Light test workflow in CI | none | — | 1 h |
| T02 | Stamp check without a race | none | — | 1 h |
| T03 | `run_all.sh` under test, with a small mode | none | — | 2 h |
| T04 | Run record and saving outside the runtime | none | T03 | 2 h |
| T05 | Check audio, and `check` compares triggers | none | T04 | 2–3 h |
| T06 | Smoke run on Colab (`WW_SMALL=1`) + export | GPU | D1, T01–T05 | 1 h of work; run took ~15.7 min |
| T07 | Full jabuti run on Colab | GPU | T06 | 1 h of work; run took 3h42m53s |
| T08 | TFLite export and check on the jabuti model | GPU | T05, T07 | 1 h of work; export took 64 s |
| T09 | "jabuti" section in RESULTS.md | none | T07 | 1 h |
| T10 | Export numbers in the README | none | T08 | 1 h |
| T11 | Claims audit of README, RESULTS, THIRD_PARTY | none | T09, T10, T14 | 2 h |
| T12 | Leak sweep | none | D1, T11 | 1 h |
| T13 | Final check of A1–A5 | none | all | 0.5 h |
| T14 | Run-record hygiene | none | T04 | 1 h |
| T15 | Licence of the openWakeWord base models | none | T12 | 0.5 h |
| T16 | Clean-up: plan records, CI actions, then T13 | none | T15 | 1 h, plus waiting for CI |
| T17 | Public repo: fix the texts and the leak criterion | none | T16 | 1 h |
| T18 | Commits from before D1: accept the footer | none | T17 | 0.5 h |

Effort is implementation time. For GPU tasks it is the runner's work. The wall-clock time of `run_all.sh` was not measured when this plan was written; T06 and T07 have run it from start to end since, and their `stage.txt` gives the times.

---

## D1. Decide on the name footer in the history

- **Goal:** the owner decides if the history must change before anything is measured on top of it.
- **Facts:**
  - The message of the first commit (`89a97c0`) ends with a footer that has a person's name, a profile link and a tool name. AGENTS.md now forbids that.
  - The author name of every commit is the configured git identity. Agents must not touch `git config`.
- **Options:**
  1. Keep the history as it is.
  2. Reword the message and force-push `main`. This changes every SHA after it.
- **Decision:** option 2. The owner approved it on 2026-11-28. Only the trailing footer paragraph of the first commit is removed; its subject and the two body paragraphs above it are unchanged.
- **How:** the root commit was written again with `git hash-object -t commit -w`, keeping its tree, author, committer and both dates, and the 19 commits after it were replayed on the new parent the same way. Every tree, subject, author, committer and date is identical to the old history (`git log --format='%T %s'` and `--format='%an|%ae|%ad|%cn|%ce|%cd'` diff clean), and the tree of the last replayed commit (`8cc9a6b`, from root `273e8f4`) is unchanged relative to `fe832d2`. No `git config` was touched. The tree of every commit is the same, so the test suite does not change.
- **Why now:** a rewrite after T07 would break the SHA recorded in the jabuti results. So D1 comes before T06.
- **Files:** none, or the history if option 2 is chosen.
- **Acceptance:**
  - [x] The owner chose option 1 or 2, and the choice is written in the task report (option 2).
  - [x] If option 2: `git log origin/main --format=%B | grep -ci "committed by"` prints `0`, and every agent re-synced before pushing again. The force-push was done with `--force-with-lease=main:fe832d2` on 2026-11-28, so `origin/main` moved from `fe832d2` to `7d04900`; after `git fetch origin` the check prints `0` on `origin/main`. (2026-11-29: this check reads only `origin/main`. GitHub still serves the old root `89a97c0` by SHA, with the footer: see T17.)
- **Test command:** `git log origin/main --format=%B`
- **Gate:** DONO. A force-push is the owner's call, never an agent's.
- **Depends on:** —

## T01. Light test workflow in CI

- **Goal:** the tests run on every push to `main` and on every pull request (A1).
- **Files:**
  - `requirements-dev.txt` (new);
  - `.github/workflows/tests.yml` (new).
- **Acceptance:**
  - [x] `requirements-dev.txt` has only `numpy`, `scipy`, `soundfile` and `pytest`. No torch, onnx or tensorflow.
  - [x] The workflow runs `python -m pytest -q` on Python 3.11 and 3.13, on `push` to `main` and on `pull_request`.
  - [x] The workflow uses no secret, and no step downloads models or datasets.
  - [x] `.venv/bin/python -m pytest -q` is green locally.
  - [x] After the orchestrator's push, `gh run list --workflow tests.yml --branch main -L 1 --json headSha,conclusion` shows `success`, and `headSha` equals `git rev-parse origin/main`.
- **Test command:** `.venv/bin/python -m pytest -q`, then the `gh run list` above.
- **Gate:** none. The local token can already push workflow files (checked when this plan was written).
- **Depends on:** —

## T02. Stamp check without a race

- **Goal:** the 3 `gen --part` processes that `run_all.sh` starts at the same time never read a half-written `work/stamp.json`.
- **Why:** the `__main__` block of `ww.py` reads the stamp and then rewrites it on every call. `open(stamp, "w")` empties the file first. A process that reads it at that moment fails with a JSON error, and the run stops with `FAILED`.
- **Files:**
  - `ww.py` (the stamp logic moves into one small function);
  - `tests/test_stamp.py` (new).
- **Acceptance:**
  - [x] Missing stamp: it is written in one step (temp file + `os.replace`).
  - [x] Same word and same `--small`: the file is not written again. The test sets an old mtime with `os.utime` and checks that it did not change.
  - [x] Other word or other `--small`: the call exits with the current message, and the file does not change.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_stamp.py`
- **Gate:** none
- **Depends on:** —

## T03. `run_all.sh` under test, with a small mode

- **Goal:** the chain's control flow is proven locally before any Colab run. A cheap smoke run can use the exact same script.
- **Files:**
  - `colab/run_all.sh`;
  - `tests/test_run_all.py` (new);
  - `README.md` (Quick start: `WW_SMALL`).
- **Behavior to add:** `WW_SMALL=1` adds `--small` to every `ww.py` call.
- **How to test:** copy `run_all.sh` into a temp folder, with a stub `colab/setup.sh` and a stub `python` first on `PATH`. The stub records its arguments and fails on demand. No timing in the asserts.
- **Acceptance:**
  - [x] All stubs succeed: the last line of `stage.txt` ends with `ALLDONE`, and the exit code is 0.
  - [x] One `gen --part` stub fails: `stage.txt` has `FAILED`, the exit code is not 0, and `feats` is never called.
  - [x] A later step (for example `train`) fails: `FAILED`, exit code not 0, and `eval` is never called.
  - [x] With `WW_SMALL=1`, every recorded `ww.py` call has `--small`. Without it, none has.
  - [x] `bash -n colab/run_all.sh` passes, and `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_run_all.py`
- **Gate:** none
- **Depends on:** —

## T04. Run record and saving outside the runtime

- **Goal:**
  - every Colab run writes its own command, date and machine (rule: a number only goes with the run that made it);
  - logs and results survive when the runtime dies.
- **Files:**
  - `colab/run_all.sh`;
  - `tests/test_run_all.py`;
  - `README.md` (Quick start: `WW_SAVE`);
  - `.gitignore` (add `/run_info.txt`).
- **Behavior to add:**
  - After `setup`, write `run_info.txt` with:
    - UTC date and commit SHA (`git rev-parse HEAD`);
    - the command and `WW_SMALL`;
    - the GPU name (`nvidia-smi --query-gpu=name --format=csv,noheader`, or `none`);
    - the CPU model, `avx: yes|no` (from `/proc/cpuinfo`) and the RAM;
    - the Python version and the versions of torch, onnxruntime, openwakeword, kokoro and piper-tts.
  - At the end, append the disk use of `data voices models work out` (`du -sh`, relative paths).
  - `WW_SAVE=<folder>`: on `ALLDONE` and also on `FAILED`, copy into it:
    - `stage.txt`, `run_info.txt` and `*.log`;
    - the small files of `out/` (`report.json`, `val_pick.json`, `head.pt`, `<name>.onnx`, `check.wav` when present);
    - `models/melspectrogram.onnx` and `models/embedding_model.onnx` (`check` needs them, and only `ww.py data` downloads them).
- **Acceptance:**
  - [x] With the stubs from T03: `run_info.txt` exists and has the SHA line, `avx:` and the GPU line (`none` in CI).
  - [x] `run_info.txt` has no absolute path, no host name and no environment dump. The test greps for `$HOME`, `/home/`, `/Users/` and the output of `hostname`.
  - [x] With `WW_SAVE` set, the folder has `stage.txt`, `run_info.txt` and the logs, after success and after failure.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_run_all.py`
- **Gate:** none
- **Depends on:** T03

## T05. Check audio, and `check` compares triggers

T05 has two parts. **T05a** is the behavior. It is in the commits `f82883b`, `bca535a`, `bd5812b` and `edbbd05`, plus the `fix(export)` commit on top of them. Review round 3 found no functional bug in it. **T05b** cleaned those commits so they could be pushed. Both parts are done, and T06 waits for them.

### T05a. Behavior (done)

- **Goal:** A3 can say "the triggers match" honestly.
- **Why:**
  - Today `check` prints the blocks with score ≥ 0.95, not the triggers at the threshold and patience chosen on validation. If the model never reaches 0.95, both lists are empty and "they match" proves nothing.
  - `check` also needs a wav where the word is said, and the repo does not define one.
- **Files:**
  - `export_tflite.py`;
  - `colab/run_all.sh` (one step after `eval`);
  - `tests/test_export.py` (new);
  - `README.md` ("Checking your port" commands).
- **Behavior to add:**
  - `python export_tflite.py sample out/check.wav`: builds a 16 kHz int16 wav from `work/stream_test.npz` (test voices only, never trained on). It has:
    - ≥ 30 s of real speech without inserted events;
    - ≥ 5 positives and ≥ 5 hard negatives, each with ≥ 1 s before and ≥ 1.5 s after;
    - at most 3 min in total.
    It prints which events it used and their times. The wav stays in `out/` and is never committed.
  - `run_all.sh` runs `sample` after `eval` (stage `sample`), so the wav exists before the runtime can die, and `WW_SAVE` copies it.
  - `check` reads `threshold_from_val` and `patience_from_val` from `out/report.json` and runs `ww.triggers` on both score series. It prints:
    - the maximum difference after warm-up;
    - the trigger times of each side;
    - one line `disparos iguais: sim` or `disparos iguais: não`.
    The trigger comparison is a pure function.
- **Acceptance:**
  - [x] A test with a tiny synthetic `stream_test.npz` checks that the wav is written at 16 kHz, has at most 3 min, and contains ≥ 5 positive and ≥ 5 hard-negative spans with their margins.
  - [x] A test of the trigger comparison on plain numpy arrays: equal series → `sim`, a trigger missing on one side → `não`.
  - [x] `export_tflite.py` still imports without tensorflow, tflite or ai-edge-litert. The imports stay inside the functions.
  - [x] The T03 stub test sees `export_tflite.py sample` called after `eval` and before `ALLDONE`.
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** `.venv/bin/python -m pytest -q tests/test_export.py tests/test_run_all.py`
- **Gate:** none
- **Depends on:** T04

### T05b. Clean the T05 commits before the push (done)

- **Goal:** the unpushed T05 commits pass T12 checks 1 and 4, follow the language of the history, and leave nothing untracked, so the orchestrator can push them.
- **Why (review round 3):**
  1. The message of `750d373` ends with a `Co-authored-by` trailer that has a tool name and a bot e-mail. AGENTS.md forbids both, and T12 check 1 on the history (`%B`) finds it. The implementer's runtime added this trailer to new commits in T01–T05, even after a fix. The repo does not add it: the hooks folder has only samples, and there is no `core.hooksPath` or `trailer.*` setting.
  2. The subject and body of `750d373` are in Portuguese. Every other commit message is in English.
  3. The comment of `test_amostra_usa_vaos_de_2s5_sem_descartar_sobra` (`tests/test_export.py`) says the 0.42 s rest "entra no corpo". The warm-up loop of `build_sample` does something else: when the rest of a gap would be < 1 s, the warm-up takes the whole 2.5 s gap.
  4. The runtime left an untracked tool folder at the repo root. A `git add -A` would commit it.
- **Files:**
  - `tests/test_export.py` (that one comment; it stays in Portuguese, like the rest of the file);
  - the history of `origin/main..HEAD`. It is not on `origin`, so no force-push is needed.
- **Not in scope:**
  - any change to `export_tflite.py`, `colab/run_all.sh`, `README.md` or test logic;
  - a new SHA for `f82883b`, `bca535a`, `bd5812b` or `edbbd05`;
  - editing this plan (the evidence goes in the task report);
  - a `.gitignore` entry for the tool folder (it would put the tool name in a tracked file).
- **Steps** (no interactive rebase). Before step 1, `git rev-parse --short HEAD~1` must print `750d373`, and `HEAD` must be the `docs(plan): ... T05` commit that wrote this section. If not, stop and return BLOQUEIO.
  1. `git branch t05-backup HEAD`: a local safety net. Never push it; the orchestrator deletes it after the push.
  2. `git reset --soft HEAD~2`: back to `edbbd05`. The changes of `750d373` and of the plan commit stay staged.
  3. `git restore --staged docs/PLAN.md`.
  4. Fix the comment in `tests/test_export.py`, then `git add tests/test_export.py`.
  5. `git commit -F <message file outside the worktree>`: the same `fix(export)` change, with subject and body in English. No trailer, no name, no link, no e-mail. End the body with a plain sentence, not a `Word: text` line: git reads a last paragraph like `Tests: ...` as a trailer, and the trailer check fails. Only `export_tflite.py` and `tests/test_export.py` are staged.
  6. `git add docs/PLAN.md && git commit -C t05-backup`: the plan commit again, with the same message.
  7. Delete the untracked tool folder at the repo root (`git status --porcelain --untracked-files=all` names it).
  8. Run the test command below. Make no commit after it. If a trailer is back after step 5 or 6, do not loop on `--amend`: return BLOQUEIO with the output of the trailer check.
- **Acceptance** (all checked after the last commit):
  - [x] `git rev-list --count origin/main..HEAD` prints `6`, and `git merge-base --is-ancestor edbbd05 HEAD` exits 0.
  - [x] `git diff 750d373 HEAD -- export_tflite.py` and `git diff t05-backup HEAD -- docs/PLAN.md` print nothing.
  - [x] Only comment lines changed in `tests/test_export.py` since `750d373`, the phrase "a sobra entra no corpo" is gone, and the new comment says the warm-up takes the whole 2.5 s gap.
  - [x] No commit message in `origin/main..HEAD` has a trailer, an e-mail, a `Co-authored-by`, a `Signed-off-by` or a link. Every subject and body is in English; Portuguese appears only inside backticks, quoting program output such as `disparos iguais: sim|não`.
  - [x] `git status --porcelain --untracked-files=all` prints nothing.
  - [x] `.venv/bin/python -m pytest -q` exits 0.
- **Test command** (expected output after `#`). Before T05b, every check from `grep -c 'a sobra entra no corpo'` to `git status` fails because of findings 1–4, and the `t05-backup` line fails because step 1 has not run:
  ```
  R=origin/main..HEAD
  git rev-list --count $R                                        # 6
  git merge-base --is-ancestor edbbd05 HEAD && echo ok           # ok
  git diff 750d373 HEAD -- export_tflite.py                      # (nothing)
  git diff t05-backup HEAD -- docs/PLAN.md                       # (nothing)
  git diff -U0 750d373 HEAD -- tests/test_export.py | grep -E '^[+-][^+-]' | grep -vE '^[+-][[:space:]]*#'   # (nothing)
  grep -c 'a sobra entra no corpo' tests/test_export.py          # 0
  git log $R --format='%(trailers)' | grep -c .                  # 0
  git log $R -p --format='%H%n%B' | grep -cE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'   # 0
  git log $R --format=%B | grep -ciE 'co-authored-by|signed-off-by|https?://'   # 0
  git log $R --format=%s | grep -c '[áàâãéêíóôõúç]'              # 0
  git status --porcelain --untracked-files=all                   # (nothing)
  .venv/bin/python -m pytest -q                                  # exit 0
  ```
  The reviewer also reads every message body for the language rule.
- **Gate:** none. The push comes after the reviewer approves, and it is the orchestrator's call. It is a plain push.
- **Depends on:** T05a and the plan commit that wrote this section.
- **Effort:** 0.5 h.

## T06. Smoke run on Colab (`WW_SMALL=1`) + export (done)

- **Goal:** find what breaks on a cheap run before the long one, including the TFLite packages.
- **Files:** none in the repo. The run stays in `$WW_SAVE`, and the numbers below come from it. The downloaded copy is in `work/dl/smoke-2026-11-28/`, which git ignores.
- **Steps for the runner:**
  1. Locally: `git fetch origin`, check that CI is green on `origin/main`, then `git bundle create ww.bundle origin/main` and write down `git rev-parse origin/main`. Bundle `origin/main`, not the local `main`: a local `main` can be behind. A bundle needs no token. If code reaches Colab another way, no token may end up in a log, a cell output or `.git/config`.
  2. Start a Colab GPU runtime and upload `ww.bundle`. Then run `mkdir ww && cd ww && git init -q && git fetch -q ../ww.bundle refs/remotes/origin/main && git checkout -q FETCH_HEAD && git rev-parse HEAD`. It must print the SHA from step 1. A plain `git clone ww.bundle` does not work here: the bundle has no branch.
  3. Mount a folder that survives the runtime, and run `export WW_SAVE=<that folder>/smoke-<UTC date>`.
  4. Run `WW_SMALL=1 nohup bash colab/run_all.sh > run.log 2>&1 &`, then watch it with `tail -F stage.txt`.
  5. Run `pip install tflite ai-edge-litert tensorflow` and save the versions with `pip show tflite ai-edge-litert tensorflow > "$WW_SAVE/export_versions.txt"`.
  6. Run `python export_tflite.py mel`, then `head`, then `check out/check.wav --reference out/reference.json`, all into `export.log`, and copy `export.log` to `$WW_SAVE`.
- **Run record:** Colab T4 runtime, 2026-11-28 UTC, bundle of `origin/main` at `904bf4e` (`tests.yml` is green on that SHA), `WW_SMALL=1 bash colab/run_all.sh`. It passed on the first run, so no `F-xx` task was needed.
- **Pipeline:** `stage.txt` goes from `02:35:42 setup` to `02:51:26 ALLDONE`, about 15.7 min. `check.wav` is 70.1 s with 5 positives and 5 hard negatives, and 35.0 s of free speech in 9 pieces.
- **Machine (`run_info.txt`):** `gpu: Tesla T4`, `cpu: Intel(R) Xeon(R) CPU @ 2.00GHz`, `avx: yes`, 12.7 GiB of RAM. Python 3.13.16, torch 2.14.1+cu130, onnxruntime 1.32.0, openwakeword 0.6.0, kokoro 0.9.4, piper-tts 1.8.0.
- **Small mode (not the official jabuti result):**

  | Measure | Value |
  |---|---|
  | Threshold / patience chosen on validation | 0.95 / 4 |
  | Validation | recall 88.1% (42 positives), 0.00 FA/h in 0.27 h listening (0.32 h stream) |
  | Test, streaming official | recall 83.3% (60 positives), 7.54 FA/h in 0.53 h listening (0.60 h stream; 3 real speech, 1 TTS sentence), fires on 1.7% of hard negatives |
  | Best checkpoint | step 500 of 1500; `jabuti.onnx` is 856,923 bytes, `head.pt` is 858,773 bytes |

- **Export:** `mel_rc=0 head_rc=0 check_rc=0` in `export_rc.txt`, and `export.log` has `disparos iguais: sim`. Maximum difference TFLite vs ONNX: mel 1.53e-05, embedding 3.43e-05; on the same random head input, tflite 1.6547e-05 vs onnx 1.6481e-05 (difference 6.66e-08). Streaming against openwakeword after 26 warm-up blocks: 1.04e-05. At 0.95 and patience 4 both sides trigger at `[36.4, 48.0, 54.72, 61.52, 65.44]` s.
- **TFLite on Python 3.13:** it installs, so there is no BLOQUEIO. Versions: `tflite` 2.18.0, `ai-edge-litert` 2.4.1, `tensorflow` 2.21.0 (`export_versions.txt`).
- **Deviations:** step 3 mounted no Drive folder, because that needs an interactive sign-in. `$WW_SAVE` stayed on the runtime, was packed into a `.tgz` and downloaded, and the sha256 matched on both ends. Step 6 also wrote each command's exit code to `export_rc.txt`. The `.tflite` models in `models/` (from `export_tflite.py mel`) were not copied to `$WW_SAVE`, so they went away with the runtime; `jabuti_head.tflite` and `reference.json` were copied by hand. `setup.log` warns that `openwakeword 0.6.0` wants `tflite-runtime`, and `train.log` has one PyTorch deprecation warning; neither affected the run. In small mode, steps 750 and 1000 print `val: nenhum limiar passa`.
- **Time and cleanup:** `stage.txt` records the pipeline from `02:35:42 setup` to `02:51:26 ALLDONE`. The export files carry no timestamps of their own; `check` reads `out/report.json`, so the export ran after the eval stage that wrote it. `$WW_SAVE` kept no record of when the runtime was created or deleted, so no GPU-hour figure is reported. No token appears in `stage.txt`, `run_info.txt`, `export.log` or any other downloaded file; the only match for `TOKEN` is the HF Hub unauthenticated-request warning in the generation logs.
- **Kept for T07:** `work/ww.bundle` (sha256 `e2412091e77d0f5c7734938cc63e187170a45c27c57a96a28eeca491faf9a0dd`), plus `work/dl/smoke-2026-11-28/` with 25 files and `work/dl/smoke.tgz` (sha256 `2d7e418ed9a96274b80ee6dd0040684456925e49bf6d726aab91a98e7bc86cd8`), checked with `sha256sum` on 2026-11-28. `work/` is git-ignored.
- **Acceptance:**
  - [x] `tail -1 stage.txt` ends with `ALLDONE`.
  - [x] `$WW_SAVE` has `stage.txt`, `run_info.txt`, the logs, `report.json` and `check.wav`.
  - [x] In `run_info.txt`, the SHA equals `origin/main` from step 1, the GPU line is not `none`, and `avx: yes`.
  - [x] The three export commands exit 0, and `export.log` has the `disparos iguais:` line.
  - [x] If the TFLite packages do not install on the runtime's Python: BLOQUEIO to the orchestrator. Do not change the Python version silently.
  - [x] Every failure got an `F-xx` task (local test first), and the smoke ran again after the fix. (No failure occurred, so there was no `F-xx`.)
- **Test command:** `tail -1 stage.txt`, `ls "$WW_SAVE"`, `grep -E "^(commit|avx)" run_info.txt`
- **Gate:** GPU
- **Depends on:** D1, T01, T02, T03, T04, T05

## T07. Full jabuti run on Colab (done)

- **Goal:** the official jabuti result (A2).
- **Files:** none in the repo. The results go to `$WW_SAVE`; T09 commits the small text files.
- **Steps for the runner:**
  1. Use the same runtime as T06, or a new one with the same bundle.
  2. Run `rm -rf work out stage.txt *.log run_info.txt`. Keep `data/`, `voices/` and `models/`. The smoke stamp (`--small`) would stop the run anyway.
  3. Run `export WW_SAVE=<folder>/full-<UTC date>`.
  4. Run `nohup bash colab/run_all.sh > run.log 2>&1 &`, without `WW_SMALL`, with `WW_WORD` unset or `words/jabuti.json`.
  5. If the runtime dies, the disk is gone. Start again. `$WW_SAVE` shows where it stopped.
- **Run record:** Colab Tesla T4 runtime, 2026-11-28 from `02:58:08` to `06:41:01` UTC (`stage.txt`). Bundle `work/ww.bundle` (sha256 `e2412091…a0dd`) whose only head is `904bf4e96a6c2493863b5d2c447db76201ecf9eb`; the runtime checkout printed the same SHA (`run_info.txt`). CI `tests.yml` run `46098396078` concluded `success` on that SHA. `run_info.txt` records `command: bash colab/run_all.sh`, an empty `WW_SMALL`, and the date above; it has no `nproc` line, because T14 landed after this SHA. The runner's `rm -rf work out stage.txt *.log run_info.txt`, the `WW_SAVE` path and `WW_WORD` being unset come from the runner's report, not from a file: no artifact records them, and the download folder name is the only trace of `WW_SAVE`. `words/jabuti.json` is the default word (`ww.py:47`). It passed on the first run, so no `F-xx` task was needed.
- **Machine (`run_info.txt`):** `gpu: Tesla T4`, `cpu: Intel(R) Xeon(R) CPU @ 2.00GHz`, `avx: yes`, 12.7 GiB of RAM. Python 3.13.16, torch 2.14.1+cu130, onnxruntime 1.32.0, openwakeword 0.6.0, kokoro 0.9.4, piper-tts 1.8.0. Disk at the end, from `run_info.txt`: `data` 6.1G, `voices` 181M, `models` 2.4M, `work` 4.2G, `out` 3.9M.
- **Official numbers** (`report.json`, `test_streaming_official` and `val_at_pick`). FA/h divides by `listen_h`, the hours outside the inserted word and hard-negative windows; the stream hours (`hours`) are shown next to it with their own label:

  | Set | Recall | FA/h (listen h) | Stream | Hard negatives that fire |
  |---|---|---|---|---|
  | Test, streaming | **84.2%** (600 positives) | **1.41** (11 alarms in 7.83 h: 4 in real speech, 7 in TTS sentences) | 8.49 h | 0.5% |
  | Validation at pick | 93.5% (402 positives) | 0.31 (1 alarm in 3.23 h, a TTS sentence; 0 in real speech) | 3.71 h | 2.2% |

  Threshold 0.995 and patience 3 came from validation only (`threshold_from_val`, `patience_from_val`). The saved model is from step 18000 of 20000 (`train.log`), written at `05:50:23`, before `eval` started at `05:50:25`.
- **`check.wav`** (`sample.log`): 69.0 s; 16 kHz mono int16 and 68.98 s, both from the `check.wav` header (`sample.log` prints neither the rate, the channels nor the sample format); 5 positives, 5 hard negatives, and 35.0 s of free speech in 9 pieces.
- **Stage times** (`stage.txt`, consecutive timestamps; total 3h42m53s):

  | Stage | Duration | Notes |
  |---|---|---|
  | setup | 39 s | |
  | data | 8m43s | |
  | gen | 29m31s | 3 parts in parallel (`gen0.log`–`gen2.log`) |
  | feats | 2h00m42s | real speech alone took 5225 s (`feats.log:17`) |
  | train | 12m42s | |
  | eval | 50m33s | the streaming test alone took 1521 s (`eval.log:4`) |
  | sample | 3 s | |

- **Notes:** `data.log` shows the first two LibriSpeech mirrors failing (one `Network is unreachable`, one an SSL hostname mismatch on `us.openslr.org`) before `dados ok`; the stage still succeeded. `setup.log` warns that `openwakeword 0.6.0` wants `tflite-runtime`, which is not installed; the run was not affected. `run.log` is 0 bytes because every stage writes its own log. There is no `out/reference.json`: `WW_SAVE` does not copy it and it was not in `out/`, so T08 has to make it again together with the `.tflite` files. `$WW_SAVE` kept no record of when the runtime was created or deleted, so no GPU-hour figure is reported (same rule as T06).
- **Kept for T08:** `work/dl/full-2026-11-28/` (19 files: `jabuti.onnx`, `head.pt`, `melspectrogram.onnx`, `embedding_model.onnx`, `report.json`, `val_pick.json`, `check.wav`, `run_info.txt`, `stage.txt` and every `*.log`) and `work/dl/full.tgz` (sha256 `b22527ad9d4ac812ed481f226c32ec2fb1a3284729c7816f8fa018b40de3f6d7`), checked with `sha256sum` on 2026-11-28. `work/` is git-ignored. No token appears in any downloaded file; the only `TOKEN` match is the HF Hub unauthenticated-request warning in `gen*.log`.
- **Acceptance:**
  - [x] `tail -1 stage.txt` ends with `ALLDONE` (`06:41:01 ALLDONE`).
  - [x] `$WW_SAVE` has:
    - `report.json` with `test_streaming_official`;
    - `run_info.txt`, `stage.txt` and the logs;
    - `check.wav`, `head.pt` and `jabuti.onnx`.
  - [x] The SHA in `run_info.txt` is on `origin/main`, with green CI (`904bf4e` is an ancestor of `origin/main`; `tests.yml` run `46098396078` = `success`).
  - [x] `run_info.txt` shows `WW_SMALL` empty.
  - [x] Nothing was changed after seeing the test numbers: the model was saved at step 18000 during `train` (`05:50:23`), before `eval` wrote the test numbers, and the code is the bundle's `904bf4e` (per the runner's report; `run_info.txt` records HEAD only, with no `git status` or `git diff`).
- **Test command:** `tail -1 stage.txt`, `python -c "import json; print(json.load(open('out/report.json'))['test_streaming_official'])"`
- **Gate:** GPU
- **Depends on:** T06

## T08. TFLite export and check on the jabuti model (done)

- **Goal:** A3 on the real model.
- **Files:** none in the repo. `export.log` and the TFLite files stay in `$WW_SAVE`; T10 quotes the numbers.
- **Steps for the runner:**
  1. Use the same runtime as T07. Or use a new CPU runtime with AVX, with the T07 bundle checked out and `out/` and `models/` restored from `$WW_SAVE` (T04 saves the two `.onnx` base models; `export_tflite.py mel` downloads only the `.tflite` ones).
  2. Install the packages with the versions recorded in T06.
  3. Run `mel`, `head`, and `check out/check.wav --reference out/reference.json` into `export.log`. Copy `export.log` and `export_versions.txt` to `$WW_SAVE`. Also copy `models/melspectrogram_1760.tflite`, `models/embedding_model.tflite`, `out/jabuti_head.tflite` and `out/reference.json`: `run_all.sh` saves at `ALLDONE`, and these commands run by hand after that, so `save()` never sees them (T06 lost the two `.tflite` models this way).
  4. On the same runtime, save the output of `grep -c avx /proc/cpuinfo` and of `nproc` into `$WW_SAVE`, next to `export.log`. They describe the runtime where T08 ran. Only if that is T07's runtime is the `nproc` also T07's; T07's `run_info.txt` has no `nproc` (T14 adds it for later runs).
- **Run record:** Colab Tesla T4 runtime (`export.log:6`), 2026-11-28 UTC (the TensorFlow log on `export.log:3` carries epoch `1795848853`, i.e. `2026-11-28T06:54:13Z`, and `t08.out`'s `ls` shows `Nov 28`). The checkout is the T07 bundle `work/ww.bundle` (sha256 `e2412091…a0dd`, the same value as T06 and T07), so `t08.out:3` prints `904bf4e96a6c2493863b5d2c447db76201ecf9eb`, the run SHA. `ww.py` and `export_tflite.py` are identical between `904bf4e` and `aa884d8` (only docs, `.gitignore`, `run_all.sh` and a test changed there), and `git diff 904bf4e HEAD -- ww.py export_tflite.py` is empty, so the later docs commits did not touch them either. No downloaded file records whether this was T07's runtime or a new one; the files show what a fresh runtime does: a bundle and `full.tgz` were uploaded (`t08.out:1-2`), `colab/setup.sh` ran (`setup_rc=0`, `t08.out:16`), and `out/` and `models/` were restored from `full.tgz` (`t08.out:2`, sha256 `b22527ad…f6d7`, the T07 value). T08 step 1 allows a new CPU runtime with AVX and the T07 bundle, so this is within the task. `t08.stage`'s first timestamp is `06:53:27`, after T07's `06:41:01 ALLDONE`. It passed on the first run, so no `F-xx` task was needed.
- **Machine (`t08_machine.txt`, saved next to `export.log`):** `grep -c avx /proc/cpuinfo: 2` and `nproc: 2`. These describe the runtime where T08 ran. Python is 3.13 (`export_versions.txt:8` shows `/usr/local/lib/python3.13/dist-packages`); no T08 file records the patch version — the `3.13.16` in `run_info.txt` is T07's record, restored from `full.tgz`. Whether this is a different runtime from T07's cannot be settled from the files, so the `nproc` is T08's only.
- **Numbers (`export.log`):**

  | Measure | Value |
  |---|---|
  | mel, maximum difference | `1.5258789e-05` (`export.log:37`) |
  | embedding, maximum difference | `3.4332275e-05` (`export.log:38`) |
  | head on a fixed random input, raw score | tflite `0.9984748`, onnx `0.9984748` (`export.log:39`) |
  | streaming after 26 warm-up blocks, maximum difference | `1.1414289474487305e-05` (`export.log:40`) |
  | blocks with score ≥ 0.95 | the same list on both sides, 28 entries each (`export.log:41`) |
  | triggers at 0.995 and patience 3 | tflite `[53.76, 60.72, 64.16, 67.52]`, official `[53.76, 60.72, 64.16, 67.52]` (`export.log:43-44`) |

  The mel, embedding and streaming rows are maximum absolute differences between TFLite and ONNX on the same input. The head row is **not** a difference: `export.log:39` prints the raw output score of each model on one fixed random input (`np.random.default_rng(1)`, `export_tflite.py:290`), so the two numbers are the scores themselves. The threshold and patience come from `report.json` (`threshold_from_val` 0.995, `patience_from_val` 3), which `check` reads (`export_tflite.py:302`); `val_pick.json` says the same. `export.log:45` has `disparos iguais: sim`. The 28 is not printed by the log: `export.log:41` prints the two index lists, and 28 is the number of entries counted from them.
- **TFLite packages (`export_versions.txt`):** `tflite` 2.18.0, `ai-edge-litert` 2.4.1, `tensorflow` 2.21.0, the same versions as T06. They installed on Python 3.13 (`export_versions.txt:8`), so there is no BLOQUEIO.
- **Stage times (`t08.stage`):** `start` 06:53:27, `setup` 06:53:27, `pip` 06:54:05, `mel` 06:54:10, `head` 06:54:12, `check` 06:54:25, `DONE` 06:54:31, 64 s end to end. No downloaded file records when the runtime was created or deleted, so no GPU-hour figure is reported (same rule as T06 and T07).
- **Deviations:** no downloaded file records whether T08 used T07's runtime or a new one. The files show the fresh-runtime path: a bundle and `full.tgz` were uploaded (`t08.out:1-2`), `colab/setup.sh` ran (`setup_rc=0`, `t08.out:16`), and `out/` and `models/` were restored from `full.tgz` (`t08.out:2`, sha256 `b22527ad…f6d7`, the T07 value). `$WW_SAVE` was `/content/save/full-2026-11-28` (`t08.out:19`), on the runtime; no file records a Drive mount (T06 ran without one). The runner's script also wrote each command's exit code to `export_rc.txt`. `t08_setup.log` has the same openwakeword 0.6.0 / `tflite-runtime` warning as before; it did not affect the run. The runner reports that the files moved through the contents API with the runtime token in an HTTP header; no downloaded file contains it (a search of `work/dl/t08-dl/full-2026-11-28/` finds no `ya29.`, `Bearer`, `Authorization:`, GitHub token or `hf_` token, and the only `TOKEN` matches are the three HF Hub unauthenticated-request warnings in `gen0.log`–`gen2.log`).
- **Kept for T10:** `work/dl/t08-dl/full-2026-11-28/` (30 files: T07's 19 plus `melspectrogram_1760.tflite`, `embedding_model.tflite`, `jabuti_head.tflite`, `reference.json`, `export.log`, `export_versions.txt`, `export_rc.txt`, `t08_machine.txt`, `t08.out`, `t08.stage` and `t08_setup.log`) and `work/dl/t08.tgz` (sha256 `c49280a8a9d64f38f3ee99cc73dc209de54501287deab1dd1026a43fc18bf166`), checked with `sha256sum` on 2026-11-28; the runner reports the same value on the runtime, but no downloaded file proves that. The four export artifacts hash to `melspectrogram_1760.tflite` `e209d77c…2aee`, `embedding_model.tflite` `c0aea21e…59d8`, `jabuti_head.tflite` `905d5133…637e` and `reference.json` `8f9351d8…8d07`; `reference.json` holds 862 scores, one per block of `check.wav` (`frame` 1280, `warmup` 26). `work/` is git-ignored.
- **Acceptance:**
  - [x] The three commands exit 0: `export_rc.txt` has `mel_rc=0 head_rc=0 check_rc=0`.
  - [x] `out/jabuti_head.tflite` exists (861,880 bytes, `t08.out:61`).
  - [x] `$WW_SAVE` has `melspectrogram_1760.tflite`, `embedding_model.tflite`, `jabuti_head.tflite` and `reference.json` (`t08.out:19-48`).
  - [x] `export.log` has the maximum difference lines (mel, embedding, streaming after warm-up) and the `disparos iguais:` line. The head line is the raw-score line described above, not a difference, and is reported that way.
  - [x] The CPU has AVX: `grep -c avx /proc/cpuinfo` is `2` (> 0), saved in `t08_machine.txt` next to `export.log`, with `nproc: 2`.
  - [x] The result is recorded as it is, even if the triggers differ. In that case, add an `F-xx` task and rerun only T08. (The triggers match, so there was no `F-xx`.)
- **Test command:** `grep -E "dif máx|disparos iguais" export.log`
- **Gate:** GPU
- **Depends on:** T05, T07

## T09. "jabuti" section in RESULTS.md (done)

- **Goal:** the official jabuti result, with its run (A2).
- **Verification (2026-11-28, on top of `8546414`):** every acceptance command was rerun and passed.
  - `grep -nE '/home/|/Users/|/root/|[^[:space:]]@|@[^[:space:]]' results/jabuti/*` prints nothing (exit 1).
  - `sha256sum results/jabuti/run_info.txt` prints `7a4345fadbacd39cf0264e28af5846212c899ba27b908bd304a52fe3f69354f5`.
  - `.venv/bin/python -c "import json; r=json.load(open('results/jabuti/report.json'))['test_streaming_official']; print(r['recall'], r['fa_per_h'], r['hard_neg_fired'], r['n_pos'], r['listen_h'])"` prints `0.8416666666666667 1.4054490777547084 0.005 600 7.826679866319439`, which the section rounds to 84.2%, 1.41, 0.5%, 600 and 7.83 h.
  - `git check-ignore results/jabuti/stage.txt` prints nothing (exit 1), and `git ls-files results/jabuti` lists `report.json`, `run_info.txt` and `stage.txt`.
  - `.venv/bin/python -m pytest -q` prints `42 passed`.
- **Files:**
  - `RESULTS.md`;
  - `results/jabuti/report.json`, `results/jabuti/run_info.txt` and `results/jabuti/stage.txt` (small text files, copied verbatim from T07's `$WW_SAVE` and never edited, not even to pass a check: they are the run's own record). No model, audio or log goes into git;
  - `.gitignore`: anchor `stage.txt` to `/stage.txt`. Today the pattern also ignores `results/jabuti/stage.txt`.
- **Acceptance:**
  - [x] `RESULTS.md` has a `## jabuti` section with:
    - recall (with the number of positives);
    - FA/h (with the counts in real speech and in TTS sentences, and the listening hours);
    - hard negatives that fire (%);
    - threshold and patience, and whether they came from validation or from the default.
  - [x] The section gives the command, the UTC date, the machine (GPU, CPU, RAM) and the commit SHA, all taken from `run_info.txt`.
  - [x] Every number equals `results/jabuti/report.json`. Check with `.venv/bin/python -c "import json; r=json.load(open('results/jabuti/report.json'))['test_streaming_official']; print(r['recall'], r['fa_per_h'], r['hard_neg_fired'], r['n_pos'], r['listen_h'])"`.
  - [x] The hours shown next to FA/h are `listen_h` from `report.json`. Stream hours (`hours`) only appear with that label. Never copy the `h` from the `OFICIAL` line of `eval.log`: it prints `hours` (`ww.py:704`). No code fix for that print: it is inside `cmd_eval`, which needs torch, so there is no cheap local test.
  - [x] The section has a verdict line against the target (≥ 80% at ≤ 1 FA/h). The result is shown as it is.
  - [x] The first-word sections stay separate, and are labelled as the first word.
  - [x] `git check-ignore results/jabuti/stage.txt` prints nothing, and `git ls-files results/jabuti` lists the three files.
  - [x] The three committed files have no absolute path, host name or e-mail: `grep -nE '/home/|/Users/|/root/|[^[:space:]]@|@[^[:space:]]' results/jabuti/*` prints nothing. An `@` with a space on each side is allowed: `run_all.sh` copies the CPU model from `/proc/cpuinfo`, and Colab's reads `Intel(R) Xeon(R) CPU @ 2.00GHz`. Any `@` with a non-space on either side is flagged, so the pattern catches `user@host` and every e-mail of T12's check 1. (Decided 2026-11-28: the first pattern, with a bare `@`, failed on that CPU line; the second, which needed a non-space on both sides, also let `@handle` and `user@` pass.)
  - [x] `.venv/bin/python -m pytest -q` is green.
- **Test command:** the `.venv/bin/python -c` and `grep` lines above.
- **Gate:** none
- **Depends on:** T07

## T10. Export numbers in the README (done)

- **Goal:** A3 in the docs.
- **Files:** `README.md` ("Running on a phone" and "Checking your port").
- **Verification (2026-11-28, on top of `a6cd9d0`):** every number was checked against T08's `export.log` in `work/dl/t08-dl/full-2026-11-28/`. Every command below runs from the repo root and gives the file's full path, because this machine has no `python` on `PATH` (`command -v python` prints nothing), `.venv/` is at the root, and a bare `export.log` resolves only inside that data directory.
  - `grep -nE "dif máx|cabeça|disparos" work/dl/t08-dl/full-2026-11-28/export.log` prints `mel: dif máx 1.5258789e-05` (:37), `embedding: dif máx 3.4332275e-05` (:38), `cabeça: tflite [0.9984748] onnx [0.9984748]` (:39), `streaming … dif máx 1.1414289474487305e-05` (:40), `disparos no limiar 0.995 + paciência 3 (depois de 26 blocos de aquecimento):` (:42) and `disparos iguais: sim` (:45).
  - `.venv/bin/python -c "import json; r=json.load(open('work/dl/t08-dl/full-2026-11-28/report.json')); print(r['threshold_from_val'], r['patience_from_val'])"` prints `0.995 3`, which is the operating point the README names (README:98). That `report.json` is the one `check` read.
  - `cat work/dl/t08-dl/full-2026-11-28/t08_machine.txt` prints `grep -c avx /proc/cpuinfo: 2` and `nproc: 2`.
  - `grep -n "4e-6\|not run" README.md` prints only the `Still not run:` heading (line 59), so `4e-6` is gone and the export commands are out of that list.
  - `.venv/bin/python -m pytest -q` prints `42 passed`.
- **What changed:** a "Measured on jabuti" block after the "Running on a phone" intro, with the command, the UTC date, the machine and the three TFLite package versions; the four export numbers and the trigger line; the `4e-6` sentence removed from "Checking your port"; and `export_tflite.py head` and `check` dropped from the "not run yet" list.
- **Notes:** the head row is labelled as each model's raw score on one fixed random input, not a difference (the same correction as the T06 review finding and the T08 record). The `4e-6` sentence was removed, not relabelled: no file in the repo records that run, so AGENTS.md ("a number only with the run that produced it") does not allow keeping it. The remaining "not run yet" entries (the word JSON loader in a full training, the `jabuti` example, `colab/run_all.sh` end to end) are T11's, so they were left alone.
- **Acceptance:**
  - [x] The README gives the maximum differences measured on jabuti (mel, embedding, head, streaming after warm-up) and says if the triggers match at the validation point.
  - [x] It also gives the command, the date, the machine (CPU with AVX) and the TFLite package versions.
  - [x] The sentence about "an earlier version of this check measured 4e-6" is removed, or clearly labelled as the first word's earlier check.
  - [x] `export_tflite.py head` and `check` are no longer in the "not run yet" list.
  - [x] The numbers equal the lines in T08's `export.log`. The log itself is not committed (it prints absolute paths).
- **Test command:** `grep -n "4e-6\|not run" README.md`
- **Gate:** none
- **Depends on:** T08

## T11. Claims audit of README, RESULTS, THIRD_PARTY (done)

- **Goal:** the docs claim nothing that did not run (A4).
- **Files:** `README.md`, `RESULTS.md`, `THIRD_PARTY.md`.
- **Verification (2026-11-28, on top of `7b4ba2c`):**
  - `grep -n "not run" README.md` prints only the heading at line 59; the three items under it are real people with `ww.py real`, the leave-one-voice-out script on `jabuti` and `diag.py` on `jabuti`.
  - `grep -nE "GB|MB" README.md` prints nothing: the disk line now uses the literal `du -sh` units (`6.1G`, `181M`, …).
  - The numbers below were each checked against their file. `work/dl/t08-dl/full-2026-11-28/export.log` was read directly: `mel: dif máx 1.5258789e-05` (:37), `embedding: dif máx 3.4332275e-05` (:38), `cabeça: tflite [0.9984748] onnx [0.9984748]` (:39), `streaming … dif máx 1.1414289474487305e-05` (:40), `tflite [53.76, 60.72, 64.16, 67.52]` / `oficial` (the same) (:43-44), `disparos iguais: sim` (:45).
  - `bash colab/run_all.sh`'s clip count sums to 15,543: `grep -hoE '(train|val|test) (pos|neg|sent): [0-9]+ falas' gen0.log gen1.log gen2.log | awk '{s+=$3} END {print s}'`.
  - `.venv/bin/python -m pytest -q` prints `42 passed`.
- **Verification (review round 2, 2026-11-28, on top of the first version of `36d2cdd` (amended before the push; README.md and RESULTS.md are the same in both)):** each new row was checked by opening the file it cites.
  - `python3 -c "import json; r=json.load(open('results/jabuti/report.json')); print(r['test_streaming_official']['recall'])"` prints `0.8416666666666667` → `0.84167` at 5 dp (not `0.84166`).
  - `results/jabuti/report.json` `val_at_pick` holds `threshold 0.995`, `patience 3`, `recall` `0.93532`, `fa_per_h` `0.30914`, `listen_h` `3.23479`; it holds neither `84.2%` nor `1.41`, so `RESULTS:20` was removed from the `84.2%` row.
  - `1 - 7.826679866319439/8.493476041666666` = `0.0785…`, i.e. the `~8%` at `RESULTS.md:47`.
  - `ww.py:32,34` = `SR = 16000`, `FRAME = 1280`; `ww.py:334-335` = `uniform(0.92, 1.08)`; `ww.py:342,449` = `end_jitter=0.3` default and `WW_END_JITTER`; `ww.py:450` = `placed("pos", 4, …)`; `ww.py:669,686` = `PATIENCES = (1, 2, 3, 4)` and the `(0.99, max(PATIENCES))` fallback.
  - `ww.KOKORO["train"]` has 39 entries, 31 without a comma and 8 mixes; `ww.PIPER` has `faber` and `cadu` as train voices. `ww.URLS` keys are `voices, base, fleurs, mls, libri`, and `export_tflite.py:329` reuses `URLS["base"]`.
  - `export_tflite.py:30` = `WARM = 26`; `:28-29` = `FRAME + EXTRA`, `EXTRA = 480`; `:207,214` = the `[1, 1]` → `[1, n]` patch; `:258-264` = the streaming windows and `m / 10 + 2`; `:303` = the `0.95` print; `:33-37` = the `sample` constants.
  - No first-word run record exists: `grep -rIl "76\.1\|0\.52\|7\.83" work/dl/ docs/ README.md RESULTS.md` prints only `docs/PLAN.md` and `RESULTS.md` (the two documents that make the claims); nothing under `work/dl/` matches, and `work/` holds only `dl/` and `ww.bundle`.
- **Every number, with its source:**

| Number | Where | Source |
|---|---|---|
| 84.2%, 600 utterances, 1.41 FA/h | README:7, RESULTS:18 | `results/jabuti/report.json` → `test_streaming_official` (`recall` 0.84167, `n_pos` 600, `fa_per_h` 1.40545); `work/dl/full-2026-11-28/eval.log:74` |
| 5 unseen test voices | README:7, RESULTS:34 | `ww.py:55,66`: 4 `KOKORO.test` voices + `PIPER.jeff` |
| 80 ms per block, 1280 samples at 16 kHz | README:5,106, RESULTS:36 | `ww.py:32,34` (`SR = 16000`, `FRAME = 1280`) |
| ≥80% and ≤1 FA/h (target) | README:7, RESULTS:22 | the target stated in the plan and in `RESULTS.md`'s verdict line |
| 70.5%, 0.38 FA/h (first word) | README:7, RESULTS:30 | first-word section, synthetic voices, machine not recorded |
| ~214k parameters | README:12 | `build_head()` in `ww.py:608-612`; 16·96→128, 128→128, 128→1 with LayerNorm = 213,889 |
| 40+ voices | README:25, RESULTS:82 | `ww.py:55-64`: 39 `KOKORO.train` entries (31 single + 8 mixes) plus 2 `PIPER` train voices |
| 2 s window; 16 × 96 | README:26 | `ww.py:32-33` (`CLIP = 2 * SR`); head input at `ww.py:611` |
| 8.5 h stream, 1,500 utterances | README:28, RESULTS:35 | `work/dl/full-2026-11-28/eval.log:2` `stream test: 8.49 h, 1500 falas`; `report.json` `hours` 8.49348, `n_pos`+`n_hard_neg`+`n_sent` = 1,500 |
| 2026-11-28 UTC; Colab T4 | README:54 | `results/jabuti/run_info.txt:1` (`date_utc`), `:5` (`gpu: Tesla T4`) |
| 6.1G, 181M, 2.4M, 4.2G, 3.9M | README:55 | `results/jabuti/run_info.txt:15-19` (literal `du -sh` output) |
| 15,543 clips in 29m31s | README:56 | sum of `gen0.log`–`gen2.log`; `results/jabuti/stage.txt` `03:07:30 gen` → `03:37:01 feats` |
| 12m42s (whole `train` stage) | README:56 | `results/jabuti/stage.txt` `05:37:43 train` → `05:50:25 eval` |
| 3.71 h validation stream in 11m02s | README:56 | `train.log:1-2`: `05:37:44 == train`, `05:48:46 stream val: 3.71 h` |
| 20,000 steps + validation + export in 1m31s | README:56 | `train.log:3` `05:48:52 treino…` → `train.log:16` `05:50:23 salvo … passo 18000` |
| `WORKERS` = `min(os.cpu_count(), 6)` | README:57 | `ww.py:73` |
| `ncpu=os.cpu_count()` for noise/pos/neg | README:57 | `ww.py:430,438` |
| 2026-11-28 UTC, AVX `grep -c` = 2, `nproc` = 2 | README:89 | `work/dl/t08-dl/full-2026-11-28/export.log:3` (epoch `1795848853` = 2026-11-28T06:54:13Z) and `t08_machine.txt` |
| `tflite` 2.18.0, `ai-edge-litert` 2.4.1, `tensorflow` 2.21.0 | README:89 | `export_versions.txt` |
| `1.5258789e-05`, `3.4332275e-05`, `0.9984748`/`0.9984748`, `1.1414289474487305e-05` | README:93-96 | `export.log:37-40` |
| threshold 0.995, patience 3, triggers `[53.76, 60.72, 64.16, 67.52]` | README:98, RESULTS:20 | `results/jabuti/report.json` `threshold_from_val`/`patience_from_val`; `export.log:42-45` |
| 26 warm-up blocks | README:96,111,114 | `export.log:42`; `export_tflite.py:30` (`WARM = 26`) |
| 1760 samples, 480-sample mel margin, 8 × 32, 76 × 32 × 1, 96, 16 × 96 | README:102-104,107 | `export.log:1` (`entrada [1 1760]`), `:10` (input `(1, 16, 96)`); `export_tflite.py:28-29` (`FRAME + EXTRA`, `EXTRA = 480`) |
| `x / 10 + 2` on the mel frames, 76-frame window filled with 1, 16-row window filled with 0 | README:107-108 | `export_tflite.py:258-264` (`np.ones((76, 32))`, `np.zeros((16, 96))`, `m / 10 + 2`) |
| `[1, 1]` → `[1, 1760]`, arbitrary `0.95`, `patience`, 1 s deaf | README:111,115,118 | `export_tflite.py:207,214` (the patch), `:303` (`0.95`), `:308`; `ww.py:551-562` (`ww.triggers`: `patience` + `refractory=1.0`); `tests/test_scoring.py` pins the patience rule |
| 30 s of free speech, 5 positives, 5 hard negatives, 1 s / 1.5 s, 3 minutes | README:114 | `export_tflite.py:33-37`: `SAMPLE_N` 5, `SAMPLE_BEFORE` 1.0, `SAMPLE_AFTER` 1.5, `SAMPLE_SPEECH` 35.0 with the 30 s floor enforced at `:82`, `SAMPLE_MAX` 180.0 |
| 02:58:08 → 06:41:01 | RESULTS:10 | `results/jabuti/stage.txt` |
| Tesla T4, Xeon 2.00GHz, 12.7 GiB | RESULTS:11 | `results/jabuti/run_info.txt:5-8` |
| commit `904bf4e…` | RESULTS:12 | `results/jabuti/run_info.txt:2` |
| 11 alarms, 4 real + 7 TTS, 7.83 h, 8.49 h, 0.5% | RESULTS:18 | `report.json` `test_streaming_official`: `fa_real_speech` 4, `fa_tts_sentences` 7, `listen_h` 7.82668, `hours` 8.49348, `hard_neg_fired` 0.005 |
| recall 93.5%, 0.31 FA/h, 3.23 h, 1 alarm in a TTS sentence | RESULTS:20 | `report.json` `val_at_pick`: `recall` 0.93532, `fa_per_h` 0.30914, `listen_h` 3.23479, `fa_tts_sentences` 1, `fa_real_speech` 0 |
| "3-syllable" first word | RESULTS:28 | `RESULTS.md`'s own description; the first word's JSON is not published, as the same line says |
| first-word 70.5/0.38/1.7% (600 utterances, 3 alarms: 1 real speech + 2 TTS) | RESULTS:30,41 | first-word section, synthetic voices, machine not recorded; **no run record in the repo or `work/dl/`** |
| round 2 84.0/2.17/19.8% (17 alarms), round 3 71.7/1.92/1.2% (15 alarms: 9 real speech + 6 TTS) | RESULTS:42-43 | first-word section, synthetic voices, machine not recorded; **no run record in the repo or `work/dl/`** |
| default threshold 0.99, patience 4 (round 2 used it: no validation point passed) | RESULTS:37 | `ww.py:669` (`PATIENCES = (1, 2, 3, 4)`) and `ww.py:686` (`(0.99, max(PATIENCES))` fallback) |
| 7.83 h vs 8.5 h, and "~8% better" | RESULTS:47 | `report.json` `test_streaming_official`: `listen_h` 7.82668, `hours` 8.49348; `1 - 7.82668/8.49348` = 7.85%, rounded to ~8% in `RESULTS.md` |
| round 1 `0.3 s` vs round 2 `0.8 s` end delay (`WW_END_JITTER=0.8` reruns round 3) | RESULTS:52,56 | `ww.py:342` (`place(..., end_jitter=0.3)` default) and `ww.py:449` (`WW_END_JITTER` default `0.3`, comment: round 3 uses `0.8`) |
| round 1 `±8%` pitch/speed vs round 2 `±15%` | RESULTS:53 | `ww.py:334-335` (`rng.uniform(0.92, 1.08)` = ±8%; the comment records round 2's ±15% at 70%) |
| round 1 `4` copies vs round 2 `6` copies | RESULTS:54 | `ww.py:450` (`placed("pos", 4, …)` = round 1's 4 copies); the `6` is only in `RESULTS.md` and in the comment at `ww.py:447`; round 2 is not in the code (`RESULTS.md:56`) |
| 96% of hard-negative triggers at 0.52–0.78 s after the word, on validation (round 2) | RESULTS:58 | **no source in the repo or `work/dl/`**: no first-word run record exists, and the window is a measurement, not a constant in the code |
| round 3 validation 76.1% at 0.31 FA/h, 3.2 h listening | RESULTS:60 | **no source in the repo or `work/dl/`**: no first-word run record; `0.31` is `RESULTS.md:60`'s own arithmetic (1 alarm ÷ 3.2 h), and 3.2 h matches the size of the validation stream the pipeline builds (`jabuti`'s `val_at_pick` `listen_h` is 3.23479 h) |
| per-voice 95.0, 86.7, 85.8, 70.8, 13.3; val 53.7, 91.0, 81.3 | RESULTS:70-76 | first word, machine not recorded; **no run record in the repo or `work/dl/`** |
| 8 batch triggers, 10 streaming, 4 of 11 | RESULTS:78 | first word, machine not recorded; **no run record in the repo or `work/dl/`** |
| 31% → 98%, 90.8% → 75.4%, 78.9%, 71.7% | RESULTS:82-85 | first word, machine not recorded; the leave-one-voice-out and k-of-n scripts are not in the repo |
| "several triggers in one TTS sentence counted as 1 alarm before; `ww.py` now counts each one", so FA/h can be a little higher | RESULTS:45 | `ww.py:565-578` (`score_stream` counts every trigger inside a sentence: `fa_sent += int(m.sum())`) |
| "~20 times and 1 minute" per person, "about 5 minutes" per person | README:83, RESULTS:89 | a protocol instruction, not a measurement: no run produced it |
| `Kokoro-82M` | README:21 | the upstream model's name, not a measurement here: `THIRD_PARTY.md:14` (`huggingface.co/hexgrad/Kokoro-82M`) |
| "3 syllables or more is easier than 2" | README:76 | guidance, not a measurement: no run in the repo compares 2- vs 3-syllable words. The first word happened to be 3-syllable (`RESULTS.md:28`) |
| `2>&1`, `WW_SMALL=1`, `Apache 2.0` | README:40,44,135 | not figures: shell syntax and a licence name (`LICENSE`) |

- **What changed (this pass):** the memory line now says real speech *and* the common sentences run through up to `WORKERS` ONNX processes and that `noise`/`pos`/`neg` call `embed_clips(..., ncpu=os.cpu_count())`, instead of claiming "the rest" runs in one process; the leave-one-voice-out entry is qualified to the `jabuti` model; the speed line names `bash colab/run_all.sh` and the committed `results/jabuti/*` paths, says the `gen`/`train` logs stay outside git, and splits the 12m42s into the 11m02s validation-stream build and the 1m31s training loop; the disk line uses the literal `du -sh` units (renaming them to `GB`/`MB` was wrong); `mel` was added next to `head` and `check`; THIRD_PARTY.md now says `ww.py` (`data` and `gen`) and `export_tflite.py mel` do the downloading.
- **What changed (review pass, round 2):** the table now covers the numbers the reviewer found missing: `RESULTS.md:34-60` (voice count, 80 ms block, 8.5 h / 1,500, the round 1 vs 2 vs 3 recipe constants, the 96% and 76.1% validation measurements, `7.83` vs `8.5` h and the `~8%`) and `README.md:5,83,106-118` (`1280` samples at 16 kHz, `x / 10 + 2`, the `0.95` line, `[1, 1]` → `[1, 1760]`, the `sample` constants). Four citations were corrected: `RESULTS:20` moved off the `84.2%` row (it is `val_at_pick`, not the test row) and onto the threshold row; `test_streaming_official.recall` was rounded to `0.84167` (was `0.84166`); the warm-up constant is `export_tflite.py:30` (`WARM = 26`), not `ww.py`; the voice row says `31 single + 8 mixes` (only `pf_dora` and `pm_alex` are native pt-BR) and cites `ww.py:55-64`. Rows that cannot be traced to a file say so instead of inventing a source.
- **Notes:** at T11 time the openWakeWord base-model licence stayed ⚠️, with the verdict the owner's call rather than this task's; T15 recorded that decision (2026-11-28). Nothing in `work/` is committed, and the `gen`/`train`/`export` logs it cites stay outside git. The first-word numbers have no run record in the repo or in `work/dl/`: they stay as `RESULTS.md` wrote them, and the table marks them as untraceable rather than guessing a source (open question 4).
- **Acceptance:**
  - [x] The "not run yet" list matches reality:
    - removed, because they ran in T07 and T08: the word JSON loader in a full training, the `jabuti` example, `colab/run_all.sh` end to end, `export_tflite.py head` and `check`;
    - kept as "not run": everything that still did not run (for example real people with `ww.py real`, the leave-one-voice-out script, `diag.py` on jabuti if it did not run).
  - [x] Every disk, speed and memory number in the README has a source. It comes from the jabuti run (`du` in `run_info.txt`, step times in `stage.txt`) with date and machine, or it is labelled as the first word's, or it is removed. (README:55-57 is the disk/speed/memory block; every figure there is from the `jabuti` run, whose date and machine are on README:54 and in `run_info.txt`.)
  - [x] The "Honest status" box agrees with RESULTS.md and mentions or links the jabuti result. (Both give `84.2%` at `1.41` FA/h and `70.5%` at `0.38`; the box links `RESULTS.md`, which carries the `jabuti` result in its `## jabuti` section at `RESULTS.md:5`, with the table at `RESULTS.md:18`.)
  - [x] The first-word numbers in RESULTS.md say "machine not recorded", in English like the rest of the file. No command or date is added that is not already in the file. Nothing is guessed (open question 4). (The first-word section says it once, in the verdict line at `RESULTS.md:30`; `:41-43,58-60,70-76,78,82-85` inherit it. No command or date was added: `RESULTS.md:34-37` and `:51-56` repeat only what the code's own constants say, which the table cites.)
  - [x] THIRD_PARTY.md covers every URL that `ww.py` (`URLS`) and `export_tflite.py` download, and nothing new without a licence. (The five `URLS` keys — `voices`, `base`, `fleurs`, `mls`, `libri` — map to rows 8, 10-12 and 15-17 (`base` 8, `voices` 10-12, `fleurs` 15, `mls` 16, `libri` 17); row 14 (Kokoro) comes from `KPipeline` at `ww.py:270`; `export_tflite.py mel` reuses `URLS["base"]` at `:329`, covered by row 8.)
  - [x] The task report lists every number in README.md and RESULTS.md with its source. (The table above; the numbers that no file in the repo or `work/dl/` can back are marked **no source** instead of being given a made-up one.)
- **Test command:** `grep -nE "[0-9]" README.md RESULTS.md` (go through each hit), `grep -n "not run" README.md`
- **Gate:** none
- **Depends on:** T09, T10, T14

## T12. Leak sweep (done)

- **Goal:** nothing private in what would be published (A5).
- **Task report (2026-11-28, sweep of `origin/main` at `36d2cdd`, run by the reviewer on the local development VM without a GPU):** PASS in all 5 checks, 0 leaks.
  - **Scope:** `git fetch origin` ran first, and `git ls-remote origin` lists only `HEAD` and `refs/heads/main`, both at `36d2cddda0ac0aa52d4418cdef4e947aa6ba260e` (the same as the local `HEAD`). The sweep covers the 38 commits of `origin/main` (from root `273e8f4867e36d9e54155129520294b5169e0a43` through `36d2cddda0ac0aa52d4418cdef4e947aa6ba260e`, inclusive), the 22 tracked files at `HEAD`, and the history patches; the history has 0 binary files.
  - **Check 1, e-mails:** `git grep -nIE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' origin/main` → 0 hits; `git log origin/main -p --format='%H%n%B' | grep -nE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'` → 0 hits. The metadata check, `git log origin/main --format='%H %ae %ce'` piped to a `grep -vE` that keeps only lines whose two addresses are not both the configured noreply address, printed nothing (0 lines): the author and committer of all 38 commits use it, which the allowed list accepts.
  - **Check 2, machine paths:** `git grep -nIE '<the four path prefixes listed in check 2 below>' origin/main` → 6 hits; `git log origin/main -p --format='%H%n%B' | grep -nE '<the same four prefixes>'` → 20 hits, 0 of them in commit messages. Every hit is one of the search patterns that T04 and T09 wrote in this plan (`docs/PLAN.md:169,395,416`) or that this block defines, plus `tests/test_run_all.py:247-248`; the allowed list accepts the patterns themselves.
  - **Check 3, tokens and keys:** `git grep -nIE '<the token and key patterns listed in check 3 below>' origin/main` → 2 hits, both the pattern definition in this block; `git log origin/main -p --format='%H%n%B' | grep -nE '<the same patterns>'` → 3 hits, 0 in commit messages. All allowed, for the same reason.
  - **Check 4, profile links:** `git grep -nIE 'https?://|(github|gitlab|linkedin|twitter|x)\.com/|huggingface\.co/|openslr\.org/|pypi\.org/|fbaipublicfiles\.com/' origin/main` → 20 hits; `git log origin/main -p --format='%H%n%B' | grep -nE 'https?://|(github|gitlab|linkedin|twitter|x)\.com/|huggingface\.co/|openslr\.org/|pypi\.org/|fbaipublicfiles\.com/'` → 33 hits. All are the Apache 2.0 licence text (`LICENSE:3,195`), third-party sources (`README.md:5,18,19,21`, `THIRD_PARTY.md:7,8,10,14-17`, `ww.py:76-81`) and `docs/PLAN.md:512`. All 38 messages were read: 0 `Committed by` footers, 0 `Co-authored-by`/`Signed-off-by` trailers and 0 profile links.
  - **Check 5, private terms:** run by the reviewer with the list it receives from the orchestrator. The list stayed in a file outside git (`<list-file>`, made with `mktemp` and removed on exit) and never entered the repo, a commit, a commit message or this report. `git grep -nIFi -f <list-file> origin/main` → 5 hits; `git log origin/main -p --format='%H%n%B' | grep -nFi -f <list-file>` → 18 hits, 0 in commit messages; `git log origin/main --format='%H|%an|%ae|%cn|%ce' | grep -nFi -f <list-file>` → 0 hits in the author/committer metadata of any of the 38 commits. All 23 hits are the same path pattern that check 2 already covers; 0 hits for the other terms. Allowed.
  - **Tests:** `.venv/bin/python -m pytest -v` → `42 passed in 5.69s` (Python 3.12.3, pytest 9.2.0), exit 0.
  - **Fixes:** none. 0 FAILs, so no history rewrite was needed, and nothing under `work/` was touched.
- **Files:** none, unless a hit must be fixed (then the file with the hit). The private term list never enters the repo.
- **Scope:**
  - the tracked files of the last commit;
  - every commit message and patch reachable from `origin/main` (and from any other ref in `git ls-remote origin`). Since the repo became public (2026-11-29), also every commit that GitHub still serves by SHA after a force-push or a branch deletion; T17 has the command.
  - Local-only refs are out of scope.
- **Checks:**
  1. E-mail addresses: `[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`.
  2. Machine paths: `/home/`, `/Users/`, `C:\\Users`, `/root/`.
  3. Tokens and keys:
     - `gh[pousr]_[A-Za-z0-9]{20,}` and `github_pat_`;
     - `hf_[A-Za-z0-9]{30,}` (the Kokoro voice names such as `hf_alpha` are fine);
     - `AKIA[0-9A-Z]{16}`, `sk-[A-Za-z0-9]{20,}` and `-----BEGIN`.
  4. Links to a person's or an organization's profile. Only third-party source links (THIRD_PARTY.md, `ww.py` URLs) are allowed.
  5. Private terms: names of the owner, companies, products and clients, and the first word. Check 5 is run by the reviewer with the private term list it gets from the orchestrator; the list never goes into the repo. The list stays in a file outside git, the reviewer passes that file to `grep -f`, and the terms are never copied into a commit, a message or a report.
- **Commands:**
  - files: `git grep -nIE '<pattern>' HEAD`;
  - history: `git log origin/main -p --format='%H%n%B' | grep -nE '<pattern>'`.
- **Allowed:**
  - the noreply author e-mail in commit metadata (configured identity, not touched by agents);
  - the search patterns themselves, where this plan and the tests define them (T04, T09, T12). Since 2026-11-29 (T18), also the last line of the message of `89a97c0`, which GitHub still serves by SHA, and only that line.
- **Acceptance:**
  - [x] Checks 1–5 give 0 hits in the files, outside the allowed cases.
  - [x] Checks 1–5 give 0 hits in the history, outside the allowed cases and outside what D1 decided to keep.
  - [x] The task report has each command with its hit count. The hits themselves are not committed.
- **Test command:** the commands above.
- **Gate:** none. Check 5 does not wait for the owner: the reviewer runs it with the list from the orchestrator.
- **Depends on:** D1, T11

## T13. Final check of A1–A5

- **Goal:** one report with evidence for each item of the definition of done, on the last commit.
- **Files:** none. The evidence goes in the task report.
- **Acceptance:**
  - [x] A1: `.venv/bin/python -m pytest -q` is green, and `gh run list --workflow tests.yml --branch main -L 1 --json headSha,conclusion` shows `success` for `git rev-parse origin/main`. Output on 2026-11-29: `42 passed in 5.46s` (exit 0), and `[{"conclusion":"success","headSha":"a487097610ae210a4f7cd5d232452eedf04913c3"}]`, the same value `git rev-parse origin/main` prints (run `46204357702`).
  - [x] A2: `tail -1 results/jabuti/stage.txt` ends with `ALLDONE`, and `grep -n "^## jabuti" RESULTS.md` finds the section. Output: `06:41:01 ALLDONE` and `5:## jabuti`.
  - [x] A3: the README has the jabuti export numbers and the trigger answer (T10). Output: `sed -n '93,98p' README.md` prints the four measures (`1.5258789e-05`, `3.4332275e-05`, `0.9984748` on both sides, `1.1414289474487305e-05`) and, at threshold `0.995` and patience `3`, "both sides trigger at `[53.76, 60.72, 64.16, 67.52]` s: the triggers match".
  - [x] A4: T11's report is done, and nothing changed in README/RESULTS after it, except T12 fixes and T15's licence lines (`README.md:137`, `RESULTS.md:91`). T12 fixed nothing, and `36d2cdd` is the last commit before T15 that touches either file, so `git diff -U0 36d2cdd HEAD -- README.md RESULTS.md | grep -o '^@@ [^@]*@@'` prints only `@@ -137 +137 @@` and `@@ -91 +91 @@`. These two lines state the owner's licence decision of 2026-11-28 (T15, answers 1 and 2), not something that ran and not an upstream licence, so T11's claims audit does not cover them, and A4 does not ask for a run behind them. `sed -n 137p README.md | grep -c "the owner's decision (2026-11-28), not an upstream licence"` and the same `grep` on `sed -n 91p RESULTS.md` print `1` each. Output on 2026-11-29: the diff printed exactly those two hunks, and both `grep -c` lines printed `1`.
  - [x] A5: T12's report is all zeros, T16's rerun of checks 1–4 on `origin/main` finds nothing outside the allowed cases, and the reviewer ran check 5 again on the commits after `36d2cdd`. T12's five checks are all zeros; T16's rerun on `a487097` gave the counts in T16 step 4, with no hit outside the allowed cases. Check 5 is not run here: its private term list is the reviewer's and never enters the repo, so that part of A5 is the reviewer's report. (2026-11-29: this covers `origin/main` only. T17 sweeps the commits that GitHub still serves by SHA.)
- **Test command:** the commands above.
- **Who runs it:** T16, as its last step.
- **Gate:** none. The push before it is the orchestrator's call.
- **Depends on:** every other task, and T16 steps 1–4

## T14. Run-record hygiene (done)

- **Goal:** the run record of a future run never shows data from an older run, and it records the core count.
- **Why:**
  - `run_info.txt` is only emptied after `setup`. If `setup` fails, `on_err` calls `save()`, which copies the `run_info.txt` of an older run into `$WW_SAVE`.
  - `nproc` is not recorded, and feature extraction scales with `os.cpu_count()` (up to 6 workers in `parallel_windows`, `ncpu=os.cpu_count()` in `embed_clips`).
  - `test_run_info_tem_commit_avx_e_gpu` asserts `gpu: none` without its own `nvidia-smi` stub, so it depends on the host's `nvidia-smi` and would fail whenever `nvidia-smi` returns a GPU name (not run on a GPU machine).
- **Files:** `colab/run_all.sh`, `tests/test_run_all.py`, `README.md` (the `run_info.txt` bullet, line 46).
- **Behavior:**
  - Run `rm -f run_info.txt` before `st setup`.
  - Add the line `info "nproc: …"`, guarded so it cannot fail. With `set -e` and `trap on_err ERR`, any line that exits non-zero turns the run into `FAILED`.
- **Acceptance:**
  - [x] Red first: write an old `run_info.txt` with `commit: OLD`, make the setup stub fail, and set `WW_SAVE`. Then the exit code is not 0, `stage.txt` has `FAILED`, and no file in `$WW_SAVE` contains `OLD`. This test fails before changing `colab/run_all.sh` and passes after the fix.
  - [x] `run_info.txt` has `nproc: <integer>`. With a failing `nproc` stub first on `PATH`, it has `nproc: unknown` and the run still ends in `ALLDONE`.
  - [x] Every test that asserts `gpu: none` installs its own failing `nvidia-smi` stub (for example, by default in `montar()`).
  - [x] The README `run_info.txt` bullet lists `nproc`.
  - [x] `bash -n colab/run_all.sh` and `.venv/bin/python -m pytest -q` are green, and CI is green after the push. (Locally 42 passed; CI run `46103854986` for `4b08a5c` concluded `success`.)
- **Not in scope:** resetting `stage.txt` or old `*.log` files at start, `ww.py`, the `save()` list, the running T07.
- **Risk:** if T07 fails and a fix (`F-xx`) needs a new bundle after T14 lands, that bundle has `run_all.sh` changes the smoke run never saw. A rerun with no code fix keeps using the T06 bundle (`work/ww.bundle`, `904bf4e`).
- **Test command:** `bash -n colab/run_all.sh && .venv/bin/python -m pytest -q tests/test_run_all.py`
- **Gate:** none
- **Depends on:** T04 (done)

## T15. Licence of the openWakeWord base models (done)

- **Goal:** THIRD_PARTY.md says, in three labelled parts, what the upstream sources say about `melspectrogram` and `embedding_model`, what they do not say, and what the owner decided. Its line 3 says the same in short. README and RESULTS point to it.
- **Owner's answers (2026-11-28):**
  1. Question 2 (a verdict on this licence): "pode usar comercialmente".
  2. Open question 6, for `embedding_model`: "embedding ok". Before asking, the orchestrator showed the owner the "License" sentence of source 1 below (upstream `README.md:278`), said that this licence does not allow commercial use, and said that the text would record a decision of the owner on 2026-11-28, not an upstream licence. The question was: "o `embedding_model` do openWakeWord pode mesmo ter uso comercial?"
  3. `THIRD_PARTY.md` line 3 and the README ⚠️. The planner's report on `145d72c` warned that line 3 ("Only sources that allow commercial use go into training.") sits above row 8, whose upstream source says non-commercial, and that `README.md:137` keeps ⚠️ while row 8 has ✅. The orchestrator gave the owner two options and recommended the first: `segue` (fix line 3 in T15 and keep the ⚠️ in the README) and `segue · tira o ⚠️` (fix line 3 and remove the ⚠️ from the README). The owner answered: "faz o que for recomendado até ficar pronto ok". So the recommended option, `segue`, applies: T15 replaces line 3, and `README.md:137` keeps its ⚠️. The wording of the new line 3 is the planner's.
- **BLOQUEIO (planner, 2026-11-28), only for `embedding_model`** (`.onnx` and `.tflite`), **resolved by answer 2:** the upstream README's "License" section says "All of the included pre-trained models are licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license". `embedding_model` is a pre-trained model shipped in the same release (the README: it "gains its strong performance from extensive pre-training"), and no upstream source gives it a licence of its own. So answer 1 was first recorded only for `melspectrogram`, which is a fixed-parameter transform, not a pre-trained model at face value. Answer 2 was given with that sentence in view, so T15 now records commercial use for both files. For both, it is the owner's decision, not an upstream licence: the "What the sources say" and "What the sources do not say" parts are the same as before answer 2.
- **Sources** (read on 2026-11-28; upstream `main` at `368c03716d1e92591906a84949bc477f3a834455`):
  1. `README.md`, "License" (line 278): the sentence above, and "All of the code in this repository is licensed under the **Apache 2.0** license."
  2. `README.md`, "Model Architecture" (lines 154 and 156): "an ONNX implementation of Torch's melspectrogram function with fixed parameters is used"; the embedding model "is provided by Google as a TFHub module under an Apache-2.0 license. For openWakeWord, this model was manually re-implemented"; it "gains its strong performance from extensive pre-training on large amounts of data".
  3. `notebooks/converting_google_speech_embedding_model.ipynb`: `reimplemented_model.set_weights(embedding_model.get_weights())`, so the weights are Google's.
  4. Kaggle `google/speech-embedding` (the page the notebook links): the API `www.kaggle.com/api/v1/models/google/speech-embedding/get` gives `instances[0].licenseName` = `Apache 2.0` (framework `tensorFlow1`, version 1). The README's link `tfhub.dev/google/speech_embedding/1` returns 404.
  5. `openwakeword/__init__.py`: the two files are in `FEATURE_MODELS`, apart from the wake-word `MODELS`. The README's "Pre-Trained Models" table lists only wake-word models. `LICENSE` and `setup.py` say Apache 2.0, for the code.
  6. Release `v0.5.1`: the notes have no licence text.
  7. Issues #313, #338, #346, #348 and #357 ask this exact question. All five are open, with 0 comments from the owner, a member or a collaborator.
- **Text to paste, word for word** (without the two-space indent of this list). `THIRD_PARTY.md` line 3 is replaced by this one line (answer 3). It stays one line, so the `THIRD_PARTY.md` line numbers that T11 cites stay valid:
  ```markdown
  Only sources that allow commercial use go into training. The openWakeWord base models (`melspectrogram` and `embedding_model`) ship with your head. The upstream repo gives them no licence of their own, and its README puts all of its included pre-trained models under CC BY-NC-SA 4.0 (non-commercial). Their commercial use here is the owner's decision (2026-11-28), not an upstream licence: see [openWakeWord base models](#openwakeword-base-models). Checked in November 2026; check again before you ship.
  ```
  `THIRD_PARTY.md` line 8 is replaced by this one line. It also stays one line:
  ```markdown
  | `melspectrogram` + `embedding_model` (release v0.5.1: the `.onnx` files that `ww.py data` downloads and the `.tflite` files that `export_tflite.py mel` downloads) | shared base that ships with your head | none per file upstream; the upstream README puts all of its included pre-trained models under CC BY-NC-SA 4.0 (non-commercial): see [openWakeWord base models](#openwakeword-base-models) | ✅ **by the owner's decision (2026-11-28), not an upstream licence** | github.com/dscripka/openWakeWord/releases/tag/v0.5.1 |
  ```
  This section goes at the end of `THIRD_PARTY.md`, after line 22 and one blank line:
  ```markdown
  ## openWakeWord base models

  Read on 2026-11-28 from upstream `main` at commit `368c037` (github.com/dscripka/openWakeWord/tree/368c03716d1e92591906a84949bc477f3a834455). Quotes are as the README renders them.

  **What the sources say**

  - README, "License": "All of the code in this repository is licensed under the Apache 2.0 license. All of the included pre-trained models are licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license due to the inclusion of datasets with unknown or restrictive licensing as part of the training data."
  - README, "Model Architecture", on `melspectrogram`: "an ONNX implementation of Torch's melspectrogram function with fixed parameters is used".
  - The same section, on `embedding_model`: "This model is provided by Google as a TFHub module under an Apache-2.0 license. For openWakeWord, this model was manually re-implemented", and it "gains its strong performance from extensive pre-training on large amounts of data".
  - `notebooks/converting_google_speech_embedding_model.ipynb` copies the weights of Google's model into that re-implementation: `reimplemented_model.set_weights(embedding_model.get_weights())`.
  - Google's `speech_embedding` model on Kaggle (`google/speech-embedding`, TensorFlow1, version 1) lists its licence as Apache 2.0: www.kaggle.com/models/google/speech-embedding. The README's TF Hub link now returns 404.

  **What the sources do not say**

  - No upstream file gives `melspectrogram` or `embedding_model` a licence of its own. The "License" section names neither file. The "Pre-Trained Models" table lists only wake-word models, and the code keeps the two files apart from them (`FEATURE_MODELS`, not `MODELS`, in `openwakeword/__init__.py`), but no text says that the licence sentence leaves them out.
  - The Apache 2.0 above is the licence of Google's original model. It is not a licence that openWakeWord gives to its `embedding_model` files.
  - Issues #313, #338, #346, #348 and #357 (github.com/dscripka/openWakeWord/issues) ask this question. On 2026-11-28 all five are open, with no reply from the maintainer.

  **What the owner decided (2026-11-28)**

  - `melspectrogram` may be used commercially. The README describes it as a fixed-parameter transform, not as a trained model. This is the owner's decision, not an upstream licence.
  - `embedding_model` may be used commercially. The owner was shown the "License" sentence above, was told that CC BY-NC-SA 4.0 does not allow commercial use, and answered "embedding ok". This is the owner's decision, not an upstream licence, and it does not change what the sources say.
  - Check again if upstream answers one of those issues or changes its README.
  ```
  `README.md` line 137 is replaced by:
  ```markdown
  - ⚠️ openWakeWord base models: commercial use of `melspectrogram` and `embedding_model` is the owner's decision (2026-11-28), not an upstream licence; the upstream README puts all of its included pre-trained models under CC BY-NC-SA 4.0 (non-commercial). Sources and decision: [THIRD_PARTY.md](THIRD_PARTY.md#openwakeword-base-models).
  ```
  `RESULTS.md` line 91 is replaced by:
  ```markdown
  3. **Base model licence.** Commercial use of the openWakeWord `melspectrogram` and `embedding_model` is the owner's decision (2026-11-28), not an upstream licence. Next: check again if upstream changes its licence text. See [THIRD_PARTY.md](THIRD_PARTY.md#openwakeword-base-models).
  ```
- **Files:** `THIRD_PARTY.md`, `README.md`, `RESULTS.md`, and this plan (ticking the boxes, in a separate `docs(plan)` commit).
- **Verification (2026-11-28, on top of `f12d646` with `B=ab0e527`, local development VM):** every acceptance command was rerun and passed.
  - `gh api repos/dscripka/openWakeWord/commits/main -q .sha` prints `368c03716d1e92591906a84949bc477f3a834455`, so upstream `main` is still the commit the quotes were read from.
  - The source check below printed `1` six times, then `1`, `Apache 2.0`, `404` and `open 0` five times.
  - The three `git diff -U0` lines printed exactly the hunks named below. The pasted texts were diffed against lines 631, 635, 639–661, 665 and 669 of this plan, with the plan's two-space list indent removed, and every one was identical.
  - `grep -c "not an upstream licence"` printed `4`, `1`, `1`; the old-wording `grep -ciE` printed `0` three times; `THIRD_PARTY.md` line 8 has one ✅ and no ⚠️.
  - `git diff $B HEAD -- THIRD_PARTY.md README.md RESULTS.md | grep -nE '^\+.*@[A-Za-z0-9]'` printed nothing, and `git log $B..HEAD --format=%B | grep -cE '@[A-Za-z0-9]'` printed `0`. The diff is scoped to the three files T15 edits, because `B` is the T15 baseline and the same range also carries T16's plan prose, whose `actions/checkout` and `actions/setup-python` references at tag `v7` are not T15 content: the unscoped `git diff $B HEAD` prints those 3 lines.
  - `.venv/bin/python -m pytest -q` printed `42 passed`, and `git log $B..HEAD --format='%(trailers)' | grep -c .` printed `0`.
- **Acceptance** (`B` is the commit T15 starts from: `B=$(git rev-parse HEAD)` before the first edit):
  - [x] The upstream state has not changed: the source check below prints `1` six times, then `1`, `Apache 2.0`, `404`, and `open 0` five times. If any line differs, stop and return BLOQUEIO with the new upstream text.
  - [x] `THIRD_PARTY.md` lines 3 and 8 and the new section are the text above, word for word, and nothing else changed: `git diff -U0 $B -- THIRD_PARTY.md | grep -o '^@@ [^@]*@@'` prints only `@@ -3 +3 @@`, `@@ -8 +8 @@` and `@@ -22,0 +23,24 @@` (on 2026-11-28, on the local development VM, the planner pasted the three texts from this plan into a scratch copy of `THIRD_PARTY.md` and got these three lines).
  - [x] `README.md:137` and `RESULTS.md:91` are the lines above, word for word, and nothing else changed: `git diff -U0 $B -- README.md RESULTS.md | grep -o '^@@ [^@]*@@'` prints only `@@ -137 +137 @@` and `@@ -91 +91 @@`.
  - [x] Every commercial-use statement for the two files says it is the owner's decision, and no text says that upstream licenses either file for commercial use or that `embedding_model` is under Apache 2.0. `sed -n 8p THIRD_PARTY.md | grep -o '✅' | wc -l` prints `1` (one ✅ for both files, by the owner's decision) and `sed -n 8p THIRD_PARTY.md | grep -c '⚠️'` prints `0`. `for f in THIRD_PARTY.md README.md RESULTS.md; do grep -c "not an upstream licence" $f; done` prints `4`, `1`, `1` (in `THIRD_PARTY.md`: lines 3 and 8 and the two decision bullets). The old wording is gone: `for f in THIRD_PARTY.md README.md RESULTS.md; do grep -ciE 'unclear|before shipping|waiting for the owner' $f; done` prints `0` three times. The reviewer reads every hit of `grep -n 'embedding_model' THIRD_PARTY.md README.md RESULTS.md`.
  - [x] No GitHub login, issue author or product named in an issue enters the repo or a commit message: `git diff $B HEAD -- THIRD_PARTY.md README.md RESULTS.md | grep -nE '^\+.*@[A-Za-z0-9]'` prints nothing and `git log $B..HEAD --format=%B | grep -cE '@[A-Za-z0-9]'` prints `0`. The diff is scoped to the three files T15 edits, as in the verification header: `B` is the T15 baseline, and the unscoped `git diff $B HEAD` also carries T16's plan prose, whose `actions/checkout` and `actions/setup-python` references at tag `v7` would print 3 lines that are not T15 content.
  - [x] `.venv/bin/python -m pytest -q` exits 0 before each commit. Commit messages are in English, with no trailer (`git log $B..HEAD --format='%(trailers)' | grep -c .` prints `0`).
- **Test command** (the source check):
  ```
  U=$(gh api 'repos/dscripka/openWakeWord/contents/README.md?ref=main' -H 'Accept: application/vnd.github.raw')
  for q in "All of the included pre-trained models are licensed under the" \
           "license due to the inclusion of datasets with unknown or restrictive licensing as part of the training data." \
           "an ONNX implementation of Torch's melspectrogram function with fixed parameters is used" \
           "as a TFHub module under an" \
           "For openWakeWord, this model was manually re-implemented" \
           "gains its strong performance from extensive pre-training on large amounts of data"; do
    printf '%s\n' "$U" | grep -cF "$q"; done                                            # 1 (six times)
  gh api 'repos/dscripka/openWakeWord/contents/notebooks/converting_google_speech_embedding_model.ipynb?ref=main' \
    -H 'Accept: application/vnd.github.raw' | grep -cF 'reimplemented_model.set_weights(embedding_model.get_weights())'   # 1
  curl -s -A 'Mozilla/5.0' https://www.kaggle.com/api/v1/models/google/speech-embedding/get \
    | python3 -I -c "import json,sys; print(json.load(sys.stdin)['instances'][0]['licenseName'])"   # Apache 2.0
  curl -s -o /dev/null -w '%{http_code}\n' https://tfhub.dev/google/speech_embedding/1          # 404
  for n in 313 338 346 348 357; do gh api repos/dscripka/openWakeWord/issues/$n -q .state | tr '\n' ' '
    gh api "repos/dscripka/openWakeWord/issues/$n/comments?per_page=100" \
      -q '[.[] | select(.author_association=="OWNER" or .author_association=="MEMBER" or .author_association=="COLLABORATOR")] | length'; done   # open 0 (five times)
  ```
  The planner ran it on 2026-11-28 on the local development VM with `ref=368c03716d1e92591906a84949bc477f3a834455`, and it printed the expected lines. T15 ran it again with `ref=main` on 2026-11-28, when `main` was still `368c037`, and it printed the same lines.
- **Closing (planner, 2026-11-28, after review round 3).** Three implementer → reviewer rounds returned CHANGES, so the planner replans the close. Round 3 found no file to change. On 2026-11-28, before the reword, what was left was in the messages of two commits that existed only locally (`git branch -r --contains` printed nothing for either): `docs(plan): scope T15's leak grep to the files it edits` (`e818917` before the reword) and `docs(plan): fix the two stale records T15 left behind` (`bc6e70c` before the reword). Both get a new message on the same tree. This rewords commits that were never pushed, like the amend of `f0eccec` into `36d2cdd` before its push (T16 item 6), so the gate stays none: nothing is force-pushed and the published history does not change.
  - **In:**
    1. Round 3, finding 1 (the only blocker): before the reword, the message of `docs(plan): fix the two stale records T15 left behind` said that the 141-line T15 block moved the Kokoro link from line 512 to 515, but that block is below line 512. The 3 lines above it came from the same commit, `fb08c46`: a step-6 row in the step table and the T15 and T16 rows in the task table.
    2. Round 3, finding 2: the same old message said "T16 item 4" for T16 step 4, named item 6 (a stale SHA) as the precedent for stale line citations, and leaned on T11's row check, which covers T11's table, not T16's prose. The new message drops both of those sentences.
    3. Round 2, finding 3: before the reword, the message of `docs(plan): scope T15's leak grep to the files it edits` said "The box only returned 0 when it was in fact run at `af21fc3`". With `B=ab0e527` the old box printed 3 lines on `f12d646`, and with `B=af21fc3` it printed nothing. The new message gives only those measured outputs.
  - **Out:** the three observations of round 3 (see **Not in scope**).
  - **New messages, word for word.** Each block is a whole message, without the two-space indent of this list. The subjects stay the same. `reword-1` is for `docs(plan): scope T15's leak grep to the files it edits` and `reword-2` is for `docs(plan): fix the two stale records T15 left behind`.
  ```text reword-1
  docs(plan): scope T15's leak grep to the files it edits

  T15's leak box grepped the whole `git diff $B`. On `f12d646`, with
  `B=ab0e527`, it printed 3 lines, all in T16's CI-actions text (item 7,
  its acceptance box and its test command), which T15 did not write. With
  `B=af21fc3` it printed nothing.

  Scope the grep to THIRD_PARTY.md, README.md and RESULTS.md, the three
  files T15 edits. The verification header said "on top of `af21fc3`"; it
  now says "on top of `f12d646` with `B=ab0e527`". The other boxes that
  use `B` need no change: with `B=ab0e527` they print what they expect on
  `f12d646`.
  ```
  ```text reword-2
  docs(plan): fix the two stale records T15 left behind

  T16 step 4 pointed at `docs/PLAN.md:512` as "the same kind of hit T12
  allowed". The commit that wrote it, `fb08c46`, also added 3 lines above
  line 512: a step-6 row in the step table (line 50) and the T15 and T16
  rows in the task table (lines 70-71). So the Kokoro source link it
  means is now at line 515.

  T11's Notes still said in the present tense that the base-model licence
  "stays ⚠️", which no longer matches THIRD_PARTY.md row 8 (✅ by the
  owner's decision of 2026-11-28). The sentence is now in the past tense
  and points at T15.

  Both edits replace one line with one line, so no other line of
  docs/PLAN.md moves.
  ```
  - **Step 1, the reword.** Run it from the repo root, on a clean tree, with `HEAD` on the planner's commit `docs(plan): plan the T15 close as a reword of two local commits`. It reads the two blocks above from this file and rebuilds every commit after `f12d646` on the same tree, with the same author (name, e-mail, date) and committer (name, e-mail). Only the two commits above get a new message; the others keep theirs byte for byte. It stops if any of them is on a remote, moves the branch only if `HEAD` did not move meanwhile, and prints one `<old> <new>` line per commit. It changes no file, no index entry and no `git config`, and it does not push.
  ```
  (
  set -eu
  cd "$(git rev-parse --show-toplevel)"
  test -z "$(git status --porcelain)"
  test "$(git log -1 --format=%s)" = "docs(plan): plan the T15 close as a reword of two local commits"
  git fetch origin --quiet
  M=$(mktemp -d); trap 'rm -rf "$M"' EXIT
  msg() { awk -v k="$1" '$0 == "  ```text " k {f=1; next} f && $0 == "  ```" {exit} f {sub(/^  /, ""); print}' docs/PLAN.md; }
  msg reword-1 > "$M/1"; msg reword-2 > "$M/2"; test -s "$M/1"; test -s "$M/2"
  OLD=$(git rev-parse HEAD); NEW=$(git rev-parse f12d646)
  for c in $(git rev-list --reverse f12d646..HEAD); do
    test -z "$(git branch -r --contains "$c")"
    case "$(git log -1 --format=%s "$c")" in
      "docs(plan): scope T15's leak grep to the files it edits") cp "$M/1" "$M/m" ;;
      "docs(plan): fix the two stale records T15 left behind") cp "$M/2" "$M/m" ;;
      *) git cat-file commit "$c" | sed '1,/^$/d' > "$M/m" ;;
    esac
    NEW=$(GIT_AUTHOR_NAME="$(git log -1 --format=%an "$c")" GIT_AUTHOR_EMAIL="$(git log -1 --format=%ae "$c")" \
          GIT_AUTHOR_DATE="$(git log -1 --format=%ad --date=raw "$c")" \
          GIT_COMMITTER_NAME="$(git log -1 --format=%cn "$c")" GIT_COMMITTER_EMAIL="$(git log -1 --format=%ce "$c")" \
          git commit-tree "$c^{tree}" -p "$NEW" -F "$M/m")
    test "$(git rev-parse "$NEW^{tree}")" = "$(git rev-parse "$c^{tree}")"
    echo "$c $NEW"
  done
  git update-ref -m "T15 close: reword two local commits" HEAD "$NEW" "$OLD"
  )
  ```
  - **Step 2, commit C.** Only `docs/PLAN.md`, in three places: the T15 heading gets back ` (done)`, the box below goes from `- [ ]` to `- [x]`, and one line goes right under the box, indented four spaces, with the three lines that step 1 printed:
  ```text
  - **Run** (<date>, local development VM): step 1 printed `<old> <new>` as `<o1> <n1>`, `<o2> <n2>` and `<o3> <n3>` (old is before the reword), and the closing check printed every expected value.
  ```
  Run the closing check with that edit in the tree, then `.venv/bin/python -m pytest -q`, then commit with this message:
  ```text close-c
  docs(plan): close T15 after the reword of two local commits

  The two reworded messages now say only what the closing check
  reproduces, on the same trees as before. The closing box is ticked with
  the SHAs that the reword printed, and the T15 heading says "(done)"
  again.
  ```
  ```
  msg() { awk -v k="$1" '$0 == "  ```text " k {f=1; next} f && $0 == "  ```" {exit} f {sub(/^  /, ""); print}' docs/PLAN.md; }
  git add docs/PLAN.md && git commit -q -F <(msg close-c)
  ```
  - **Review scope of this round:** the two new messages, the planner's commit, commit C and the closing check. The files T15 edited and the text it prescribed passed round 3 and are not reviewed again: a new finding there is an observation, not CHANGES, unless it shows that something is false.
  - **Acceptance:**
    - [x] The closing check below prints every expected value: run by the implementer before commit C, with C's edit in the tree, and by the reviewer on the final `HEAD`.
    - **Run** (2026-11-28, local development VM): step 1 printed `<old> <new>` as `e818917a4fde80f32388a8c7ac25064a47d0ef72 483c89e40410e4c62b13c732a1b8436763590b9d`, `bc6e70c04af465e06ebb5b8c0b83e6587b347a2b 5c5edd6e7743dc8a923a0dda836ccd5c1f99f475` and `e2a629ab5eb5a45e72b4eaee059cf9b1cde7cb00 3c93bfab260bc0efca7fb24ad3bfe6fd4f60bf60` (old is before the reword), and the closing check printed every expected value.
  - **Closing check** (from the repo root; expected output after `#`):
  ```
  msg() { awk -v k="$1" '$0 == "  ```text " k {f=1; next} f && $0 == "  ```" {exit} f {sub(/^  /, ""); print}' docs/PLAN.md; }
  sha() { git log f12d646..HEAD --format='%H %s' | grep -F " $1" | cut -d' ' -f1; }
  N1=$(sha "docs(plan): scope T15's leak grep to the files it edits")
  N2=$(sha "docs(plan): fix the two stale records T15 left behind")
  P2=$(sha "docs(plan): plan the T15 close as a reword of two local commits")
  echo $N1 $N2 $P2 | wc -w                                                   # 3
  git log --reverse --format=%s f12d646..HEAD                                # the three subjects above in that order, then C's after commit C
  git rev-parse "$N1^{tree}" "$N2^{tree}"                                    # 57da17135defa6a0dde1786967b6f9871fcf7d0c, 3b667e4e30c5bb3c1a47800f701332187ed92701
  diff <(git cat-file commit "$N1" | sed '1,/^$/d') <(msg reword-1) && echo same   # same
  diff <(git cat-file commit "$N2" | sed '1,/^$/d') <(msg reword-2) && echo same   # same
  git fetch origin --quiet; git branch -r --contains "$N1" | wc -l           # 0
  git log ab0e527..HEAD --format='%ae%n%ce' | grep -vc 'users\.noreply\.github\.com$'   # 0
  git log ab0e527..HEAD --format=%B | grep -cE '@[A-Za-z0-9]'               # 0
  git log ab0e527..HEAD --format='%(trailers)' | grep -c .                  # 0
  git diff --numstat "$P2"                                                   # 3, 2, docs/PLAN.md (C's edit)
  # what the two new messages state
  git diff ab0e527 f12d646 | grep -cE '^\+.*@[A-Za-z0-9]'                    # 3
  git diff ab0e527 f12d646 | grep -E '^\+.*@[A-Za-z0-9]' | grep -cE 'CI actions|Item 7|uses: actions/'   # 3
  git diff af21fc3 f12d646 | grep -cE '^\+.*@[A-Za-z0-9]'                    # 0
  git diff "$N1~" "$N1" | grep -c '^-.*on top of `af21fc3`'                  # 1
  git diff "$N1~" "$N1" | grep -c '^+.*on top of `f12d646` with `B=ab0e527`' # 1
  git diff -U0 ab0e527 f12d646 -- THIRD_PARTY.md README.md RESULTS.md | grep -o '^@@ [^@]*@@' | paste -sd' ' # @@ -137 +137 @@ @@ -91 +91 @@ @@ -3 +3 @@ @@ -8 +8 @@ @@ -22,0 +23,24 @@
  git log ab0e527..f12d646 --format='%(trailers)' | grep -c .                # 0
  git diff -U0 ab0e527 fb08c46 -- docs/PLAN.md | grep -o '^@@ [^@]*@@' | head -3 | paste -sd' ' # @@ -39 +39 @@ @@ -49 +49,2 @@ @@ -68,0 +70,2 @@
  git show fb08c46:docs/PLAN.md | sed -n '50p;70p;71p' | cut -d'|' -f2 | tr -d ' '   # 6, T15, T16
  git show ab0e527:docs/PLAN.md | sed -n 512p | grep -c 'Kokoro-82M'         # 1
  git show fb08c46:docs/PLAN.md | sed -n 515p | grep -c 'Kokoro-82M'         # 1
  git log --reverse --format=%h -S'docs/PLAN.md:512`)' -- docs/PLAN.md | head -1   # fb08c46
  git diff -U0 "$N2~" "$N2" | grep -o '^@@ [^@]*@@' | paste -sd' '          # @@ -521 +521 @@ @@ -731 +731 @@
  sed -n 8p THIRD_PARTY.md | grep -c "✅ \*\*by the owner's decision (2026-11-28)"   # 1
  .venv/bin/python -m pytest -q                                              # exit 0
  ```
  On 2026-11-28, on the local development VM, the planner ran step 1, a stand-in for commit C and the closing check in a scratch clone, with this text committed on top of `bc6e70c`. Step 1 printed three `<old> <new>` lines, and the closing check printed every expected value.
- **Not in scope:**
  - writing that upstream licenses either file for commercial use: both are ✅ only by the owner's decision (answers 1 and 2);
  - removing the ⚠️ from `README.md:137`: the owner kept it (answer 3);
  - opening or commenting on upstream issues, or contacting anyone;
  - code, tests, downloads, and the other THIRD_PARTY rows;
  - round 3, observation 1, `THIRD_PARTY.md:32`: it quotes the upstream README under "What the sources say", and line 39 says that this Apache 2.0 is the licence of Google's original model, not one that openWakeWord gives its files;
  - round 3, observation 2, `THIRD_PARTY.md:3`: it is the wording of answer 3, and round 3 found no deviation from the task;
  - round 3, observation 3, "on top of `f12d646`" in the verification header: nothing in it is false, because only `docs/PLAN.md` changed between `51a9cc3` and `f12d646` (`git diff --stat 51a9cc3 f12d646`).
- **Gate:** none
- **Depends on:** T12

## T16. Clean-up: plan records, CI actions, then T13

- **Goal:** the plan's records say only what the files show, CI runs without the Node.js 20 warning, and T13 is ticked with evidence.
- **Checked by the planner (2026-11-28, on `ab0e527`, local development VM):** every point the final DoD reviewer left matched the repo, so none was discarded. Item 6 is the planner's own finding.
- **Items:**
  1. **T08, run record.** "The checkpoint is the T07 bundle": the bundle is what was checked out, not a model checkpoint. "(only docs, `run_all.sh` and a test changed there)": `git diff --stat 904bf4e aa884d8` also lists `.gitignore` (from `9200e21`). Fix: "The checkout is the T07 bundle" and "(only docs, `.gitignore`, `run_all.sh` and a test changed there)".
  2. **T09, verification header.** It says "on top of `3d881ed`", but the `grep` pattern and the `.venv/bin/python -c` command it lists were written later, by `f8ff42b` (`git show f8ff42b -- docs/PLAN.md`). Fix: run every listed command again, then write the SHA they ran on (`git rev-parse --short HEAD`) and their output. Do not only change the SHA.
  3. **T10, verification.** The `grep -nE "dif máx|cabeça|disparos" export.log` line leaves out `:42` (`disparos no limiar 0.995 + paciência 3 (depois de 26 blocos de aquecimento):`). The next line runs `python -c`, but this machine has no `python` (`command -v python` prints nothing). Fix: add `:42` to the list; use `.venv/bin/python -c`, run it in `work/dl/t08-dl/full-2026-11-28/`, and check that it still prints `0.995 3`.
  4. **T11, two citations.** The "4 vs 6 copies" row says "the `6` exists only in `RESULTS.md`", but the comment at `ww.py:447` has "6 cópias". The `URLS` acceptance line maps the five keys to "rows 8,10-12,14-17", but row 14 is Kokoro, which `ww.py:270` downloads with `KPipeline(..., repo_id="hexgrad/Kokoro-82M")`, not through `URLS`. Fix: "the `6` is only in `RESULTS.md` and in the comment at `ww.py:447`; round 2 is not in the code (`RESULTS.md:56`)", and "rows 8, 10-12 and 15-17 (`base` 8, `voices` 10-12, `fleurs` 15, `mls` 16, `libri` 17); row 14 (Kokoro) comes from `KPipeline` at `ww.py:270`".
  5. **Open questions 1 and 2.** Q1 says "pending orchestrator force-push", but D1 records the push. Q2 says the Revisor's checklist was not given, but T12 ran checks 1–5, and the reviewer ran check 5. Fix: mark both "(resolved 2026-11-28)", one line each, pointing at D1 and T12.
  6. **T11, review round 2 header (planner's finding).** It says "on top of `f0eccec`", but `git merge-base --is-ancestor f0eccec HEAD` fails. The reflog shows that `f0eccec` was amended into `36d2cdd`, and `git diff --stat f0eccec 36d2cdd` lists only `docs/PLAN.md`. Fix: "on top of the first version of `36d2cdd` (amended before the push; README.md and RESULTS.md are the same in both)".
  7. **CI actions.** CI run `46129712674` (on `ab0e527`) warns on both jobs: "Node.js 20 is deprecated. The following actions target Node.js 20 but are being forced to run on Node.js 24: actions/checkout@v4, actions/setup-python@v5." Fix: `actions/checkout@v7` and `actions/setup-python@v7` in `.github/workflows/tests.yml`. On 2026-11-28 these are the newest majors (releases `v7.0.1` and `v7.1.0`), and the planner checked that both `action.yml` files at tag `v7` say `using: node24` (`gh api 'repos/actions/<name>/contents/action.yml?ref=v7'`).
  8. **T13.** No box is ticked. Step 5 below ticks them.
- **Steps:**
  1. Commit 1 (`ci: ...`): item 7, only `.github/workflows/tests.yml`.
  2. Commit 2 (`docs(plan): ...`): items 1–6, only `docs/PLAN.md`.
  3. The orchestrator pushes. On the pushed SHA, CI must conclude `success` on 3.11 and 3.13, with no `Node.js 20` annotation (test command below).
  4. Run T12's checks 1–4 again with T12's commands on `origin/main`. Write each count in this task. Every hit must be an allowed case, a THIRD_PARTY.md source link that T15 added, or a third-party source link in T15's section of this plan (the same kind of hit T12 allowed at `docs/PLAN.md:515`). The planner's commit that wrote T15 adds 5 check-4 hits to `docs/PLAN.md`, all in T15: the release link of the row-8 text, the `tree` and `issues` links of the upstream repo, and the two `curl` URLs. The reviewer runs check 5 on the commits after `36d2cdd`.
  5. Run each command of T13 (A1–A5), write its output next to its box, tick it, and commit (`docs(plan): ...`). A1 names the CI run id and the SHA from step 3. The CI of that docs-only commit is checked by the orchestrator after its push, as for T14.
- **Report (2026-11-29, run by the implementation sub-agent on the local development VM, Python 3.12.3, pytest 9.2.0):**
  - **Step 3 (CI on the pushed SHA).** `git fetch origin` and `git ls-remote origin` list only `HEAD` and `refs/heads/main`, both at `a487097610ae210a4f7cd5d232452eedf04913c3`; `gh run view 46204357702 --json headSha,event,conclusion` gives the same SHA with event `push` and conclusion `success`. Both jobs are `success`: `141163487144` (`tests (3.13)`, `42 passed`) and `141163487373` (`tests (3.11)`, `42 passed`). For each job, `gh api repos/<owner>/<repo>/check-runs/<job>/annotations -q '.[].message'` printed nothing, so the `Node.js 20` count is `0`, and the same count over both jobs' annotations is `0`.
  - **Step 4 (T12 checks 1–4 on `origin/main`).** Every command ran after `git fetch origin`, on `a487097`; counts are matching lines, as in T12:
    - check 1, e-mails: files `0`, history `0`; `git log origin/main --format='%ae %ce'` has `0` lines whose two addresses are not both the configured noreply address (51 commits).
    - check 2, machine paths: files `6`, history `21` (T12 at `36d2cdd`: `6` and `20`). All six file hits are the search patterns in this plan and `tests/test_run_all.py:247-248`; the one new history line is the unchanged pattern at `docs/PLAN.md:398`, printed as context by a newer hunk rather than added as new content. Allowed.
    - check 3, tokens and keys: files `2`, history `3`, all the pattern definitions at `docs/PLAN.md:556,558`. Allowed.
    - check 4, links: files `27`, history `47` (T12: `20` and `33`). The 7 new file hits are `docs/PLAN.md:635` (the row-8 release link), `:641` (`tree`), `:655` (`issues`), `:698` and `:700` (the two `curl` URLs), and `THIRD_PARTY.md:26` (`tree`) and `:40` (`issues`); the T12 line moved from `docs/PLAN.md:512` to `:515`, and the row-8 text was rewritten with the same release link. The 14 new history lines are the same T15 third-party source links, some as the replaced version of a row or as hunk context. Every hit is a third-party source link or the allowed T12 line at `docs/PLAN.md:515`. Allowed.
    - the 51 messages carry `0` `Committed by` footers and `0` `Co-authored-by`/`Signed-off-by` trailers.
    - check 5: not run here. Its private term list is the reviewer's and never enters the repo; that part of A5 is the reviewer's report.
  - **Step 5.** T13's five boxes were run on `a487097` and are ticked with their output.
- **Acceptance:**
  - [x] Items 1–6 are fixed: the test command prints the expected values. The eleven-line command printed `0 1 0 0 1 0 1 0 0 0 0`; before T13 was ticked, the last value was `5`.
  - [x] Item 7: both `uses:` lines end in `@v7`, CI on the pushed SHA concluded `success` (run `46204357702`), and its annotations have no `Node.js 20` line (count `0`).
  - [x] Leak checks 1–4 are rerun, with every hit allowed and the counts written here. Check 5 is the reviewer's report.
  - [x] T13 has five ticked boxes, each with its command output.
  - [x] Only `docs/PLAN.md` and `.github/workflows/tests.yml` changed: `git diff --stat 8546414^..HEAD` lists exactly those two files, where `8546414` is the first T16 commit; this record's own commit adds only `docs/PLAN.md`.
  - [x] `.venv/bin/python -m pytest -q` exits 0 before every commit (`42 passed`). Messages are in English, with no trailer: `git log 8546414^..HEAD --format='%(trailers)' | grep -c .` printed `0` before this record, and this record's commit adds no trailer.
- **Test command** (expected output after `#`):
  ```
  sec() { sed -n "/^## $1\./,/^## /p" docs/PLAN.md; }
  sec T08 | grep -c 'The checkpoint is'                                  # 0
  sec T08 | grep -c 'only docs, `.gitignore`, `run_all.sh` and a test'   # 1
  sec T09 | grep -c '3d881ed'                                            # 0
  sec T10 | grep -c '`python -c'                                         # 0
  sec T10 | grep -c '(:42)'                                              # 1
  sec T11 | grep -c 'exists only in `RESULTS.md`'                        # 0
  sec T11 | grep -c 'ww.py:447'                                          # 1 or more
  sec T11 | grep -c '14-17'                                              # 0
  sec T11 | grep -c 'f0eccec'                                            # 0
  sed -n '/^## Open questions/,$p' docs/PLAN.md | grep -c 'pending orchestrator force-push'   # 0
  sec T13 | grep -c '\[ \]'                                              # 0
  grep -E 'uses: actions/' .github/workflows/tests.yml                   # checkout@v7, setup-python@v7
  R=$(gh repo view --json nameWithOwner -q .nameWithOwner)
  ID=$(gh run list --workflow tests.yml --branch main -L 1 --json databaseId -q '.[0].databaseId')
  for j in $(gh api repos/$R/actions/runs/$ID/jobs -q '.jobs[].id'); do
    gh api repos/$R/check-runs/$j/annotations -q '.[].message'; done | grep -c 'Node.js 20'   # 0
  .venv/bin/python -m pytest -q                                          # exit 0
  ```
  Before T16, the planner's run of the first eleven lines printed `1 0 1 1 0 1 0 1 1 1 5`, and the annotations line printed `2` (run `46129712674`).
- **Not in scope:**
  - the SHAs from before the D1 rewrite (`89a97c0`, `fe832d2`, the T05 commits, `750d373`): they record the history before the rewrite, which D1 explains;
  - changing T12's record of the `36d2cdd` sweep (the rerun goes here);
  - other workflow changes (Python versions, caching, pinning actions to a SHA).
- **Gate:** none. Both pushes are the orchestrator's call.
- **Depends on:** T15

## T17. Public repo: fix the texts and the leak criterion

- **Goal:** the texts say what is true now that the repo is public, and the leak criterion covers all that GitHub serves, not only `origin/main`. The owner's choice about the commits from before D1 is recorded as pending (open question 7); T17 does not wait for it.
- **Facts (2026-11-29):**
  - The owner made the repo public on 2026-11-29: the owner said so that day, and the API shows `updated_at` `2026-11-29T11:07:24Z`. The planner's `gh api repos/$R -q '[.visibility, .updated_at] | @tsv'` printed `public` and that value (local development VM).
  - Hugging Face: the owner accepted the recommendation to stay only on GitHub for now. No model is published.
  - The reviewer's public sweep (2026-11-29; reported by the reviewer, and the planner reran only what the next bullet lists). Verdict: a leak of low severity, left over from D1, with no private term.
    - `git ls-remote origin` lists only `HEAD` and `refs/heads/main`.
    - GitHub still serves by SHA, without login, the chain from before the D1 force-push: 20 commits, root `89a97c0`, tip `fe832d2`. The API, the `.patch` and HTML pages, and the raw-file and archive hosts answer HTTP 200 after any redirect (`curl -L`; the archive host answers `302` first, as the closing check below shows), and an anonymous `git fetch` of the whole chain works. `750d373` and `f0eccec` answer 404 or 422. The repo's activity shows the force-push at 2026-11-28T02:29:44Z (`fe832d2` → `7d04900`).
    - The last line of the message of `89a97c0` is the footer that D1 removed. It is public now. D1's check passes because it reads only `origin/main`.
    - Apart from that footer, the 20 commits are clean: no blob has a private term, author and committer are the noreply address, no other message has a footer or a trailer, and the trees are the same as those of the rewritten chain (`273e8f4` … `8cc9a6b`).
    - `origin/main` was swept again and is clean: 52 commits, all noreply, 0 footers, 0 trailers; its hits are the search patterns in this plan and in the tests.
    - Actions logs: 21 runs. Machine paths appear only as the runner's own home directory, and job logs need a login.
  - Checked by the planner (2026-11-29, local development VM, on `9e7b42c`): the activity API lists one `force_push` (2026-11-28T02:29:44Z, `fe832d2` → `7d04900`) and no `branch_deletion`. `git rev-list --count origin/main` prints `52`, and its 52 commits have `0` non-noreply addresses, `0` `committed by` lines and `0` trailers. With no git config at all, a fetch of that SHA into an empty scratch repo gets 20 commits with root `89a97c0`. `gh api -i repos/$R/commits/<sha>` answers `HTTP/2.0 200 OK` for `fe832d2` and `HTTP/2.0 422 Unprocessable Entity` for `f0eccec` and `750d373`. The same fetch fails with `not our ref` for `f0eccec800c8be97a4d62196d6c123f03dbcfa76`, and with `couldn't find remote ref` for the 7-character `f0eccec` (the closing check below).
- **Items** (line numbers of `9e7b42c`; the planner's commit adds two table rows above line 74, so match the old text, not the number):
  1. `AGENTS.md:3` says "Repo PRIVADO", which is false. Replace it with text (e). Text (e) also asks for T12's checks 1–4 on `HEAD` before every push, because T12's history command reads `origin/main`, which does not have the commits about to be pushed.
  2. `docs/PLAN.md:909`, in **Out of scope**, says "Making the repo public, releases and packages", which is false. Replace it with text (f).
  3. A5 (`docs/PLAN.md:11`), T12's scope (`:550`) and T13's A5 box (`:584`) look only at `origin/main`, which is not all that GitHub serves. Append the dated notes (a), (c) and (d). The records stay as they are.
  4. D1's check (`docs/PLAN.md:92`) reads only `origin/main`, so it prints `0` while the footer is public in `89a97c0`. Append the dated note (b).
  5. Sweep the commits that GitHub serves outside `origin/main` with T12's checks 1–4 (test command, part 2). The reviewer runs check 5 with `<list-file>`.
- **Text to paste, word for word** (without the two-space indent of this list). (a)–(d) go at the end of the named line, after one space; (e) and (f) replace the whole line. No line is added or removed, so the other line numbers of both files stay valid.
  (a) at the end of the line `- **A5.** The leak sweep is clean.`:
  ```markdown
  (2026-11-29: the repo is public now. A5 holds for `origin/main` (T13), but not yet for all that GitHub serves: it still serves by SHA the 20 commits from before D1, and their root `89a97c0` still has the footer that D1 removed. See T17 and open question 7.)
  ```
  (b) at the end of D1's line `  - [x] If option 2: ...`, which ends with "the check prints `0` on `origin/main`.":
  ```markdown
  (2026-11-29: this check reads only `origin/main`. GitHub still serves the old root `89a97c0` by SHA, with the footer: see T17.)
  ```
  (c) at the end of T12's scope line `  - every commit message and patch reachable from ...`:
  ```markdown
  Since the repo became public (2026-11-29), also every commit that GitHub still serves by SHA after a force-push or a branch deletion; T17 has the command.
  ```
  (d) at the end of T13's line `  - [x] A5: ...`:
  ```markdown
  (2026-11-29: this covers `origin/main` only. T17 sweeps the commits that GitHub still serves by SHA.)
  ```
  (e) replaces line 3 of `AGENTS.md`:
  ```markdown
  - Repo PÚBLICO (decisão do dono, 2026-11-29). Tudo que vai no push fica público: rode os checks 1–4 da T12 (docs/PLAN.md) em `HEAD` antes de todo push. Nunca mude a visibilidade, nunca publique release, pacote nem modelo (GitHub Releases, PyPI, Hugging Face).
  ```
  (f) replaces the **Out of scope** line `- Making the repo public, releases and packages.`:
  ```markdown
  - Releases, packages and model uploads (Hugging Face). The owner made the repo public on 2026-11-29, outside this plan.
  ```
- **Steps:**
  1. Commit 1 (`docs(agents): ...`): item 1, only `AGENTS.md`.
  2. Commit 2 (`docs(plan): ...`): items 2–4, only `docs/PLAN.md`.
  3. Run the test command. Part 2 runs in a scratch repo with no git config, so it sees what anyone without a login sees. The reviewer runs check 5 on the served set and on `9e7b42c..HEAD`.
  4. Commit 3 (`docs(plan): ...`): add a **Report** bullet to this task with each output and the state (A or B) of the served set, and tick the boxes. Only `docs/PLAN.md`.
  5. The orchestrator pushes and checks that CI on the pushed SHA concludes `success`, as for T14: `gh run list --workflow tests.yml --branch main -L 1 --json headSha,conclusion` shows `success` for `git rev-parse origin/main`.
   - Before every commit, `.venv/bin/python -m pytest -q` exits 0. Messages are in English, with no footer and no trailer.
- **Report (2026-11-29, run by the implementation sub-agent on the local development VM, Python 3.12.3, pytest 9.2.0).** The served set is in **state A**.
  - **Part 1 (texts), commit 1 in the tree:** `grep -c 'Repo PRIVADO' AGENTS.md` → `0`; the `sed -n 3p` check → `1`; `git diff --numstat 9e7b42c HEAD -- AGENTS.md` → `1 1 AGENTS.md`; the **Out of scope** hits → `0` and `1`; notes (a), (b), (c), (d) → `1` each. Every expected value. The last line of part 1 does not check the texts: `sed '/^## T17\./,/^## Out of scope/{/^## Out of scope/!d}' docs/PLAN.md | wc -l` deletes T17 and counts the lines outside it, so it prints `921` whatever T17 says. On `9e7b42c`, which has no T17, it prints `918`.
  - **Part 1 after commit 2:** `git diff --numstat 9e7b42c cab0e84 -- docs/PLAN.md` → `126 6 docs/PLAN.md`; the ten hunks are `@@ -11 +11 @@` (note a), `@@ -39 +39 @@` (the diagram), `@@ -50,0 +51 @@` and `@@ -71,0 +73 @@` (T17's two table rows), `@@ -92 +94 @@` (note b), `@@ -550 +552 @@` (note c), `@@ -584 +586 @@` (note d), `@@ -904,0 +907,117 @@` (the T17 section), `@@ -909 +1028 @@` (text f) and `@@ -918,0 +1038 @@` (open question 7). Six existing lines were replaced in place and the other four hunks only add lines, so only the named lines changed and nothing outside them. Commit 2 alone is the five item-edit hunks (`git diff --numstat 977eacb cab0e84 -- docs/PLAN.md` → `5 5 docs/PLAN.md`, since `977eacb` is commit 1, the parent of commit 2; scoping matters, because unscoped `git diff --numstat b990168 cab0e84` prints two lines, `1 1 AGENTS.md` and `5 5 docs/PLAN.md`, since commit 1 sits between `b990168` and `cab0e84`); the other five hunks, including all four that only add lines, are the planner commit `b990168` (`git diff --numstat 9e7b42c b990168 -- docs/PLAN.md` → `121 1 docs/PLAN.md`), which is where the earlier `121 1` and that five-hunk list came from. On the record commit `91ddcbb`, `git diff --numstat 9e7b42c 91ddcbb -- docs/PLAN.md` gives `132 6 docs/PLAN.md` and the same ten regions, but three headers move, because the lines it adds fall inside the T17 region: `@@ -904,0 +907,117 @@` becomes `@@ -904,0 +907,123 @@`, and the two following headers become `@@ -909 +1034 @@` and `@@ -918,0 +1044 @@`.
  - **Part 2 (served set).** `gh api repos/$R/activity` lists one `force_push` (`refs/heads/main`, 2026-11-28T02:29:44Z, `before` `fe832d2e1f19be83a9fd00d7e4a2b99f8b2854a3`), so `OLD` is `fe832d2`. `gh api -i repos/$R/commits/$OLD` → `HTTP/2.0 200 OK`, and the anonymous fetch of `$OLD` works (`not our ref` → `0`), so the state is **A**. `g rev-list $OLD --not main | wc -l` → `20`; the root is `89a97c0`; the metadata diff against the rewritten twin `8cc9a6b` → `same`. Checks 1–4 on `(served, twin, 89a97c0, 273e8f4)`: `0 0 0 0`, `11 11 0 0`, `2 2 0 0`, `20 19 1 0`. `grep -ci 'committed by'` → `1`, and `git log -i --grep` names only `89a97c0`. Trailers → `0`; non-noreply addresses → `0`. The one extra check-4 hit is the footer that D1 removed, the last line of the message of `89a97c0` and absent from `273e8f4`; it is a person's name with two profile links, so it is not quoted here.
  - **Part 3 (T17 adds no leak), after commit 2:** checks 1–4 on `(HEAD, 9e7b42c, patches 9e7b42c..HEAD)` → `0 0 0`, `6 6 0`, `2 2 0`, `27 27 0`; `git diff --name-only 9e7b42c HEAD` → `AGENTS.md docs/PLAN.md`; `committed by` → `0`; trailers → `0`; `.venv/bin/python -m pytest -q` → `42 passed in 5.36s`. Rerun after this correction (2026-11-29, on `HEAD` at that time; the SHA cannot be cited here, because this line is inside it) gives the same values: the four counts, the two files, `0` `committed by`, `0` trailers and `0` non-noreply addresses, and `.venv/bin/python -m pytest -q` → `42 passed in 5.33s`. A second rerun for the review correction (2026-11-29, again on the tree this line is in, so again no SHA) gives the same four counts, the same two files, `0` `committed by`, `0` trailers, `0` non-noreply addresses and `42 passed in 5.43s`; its only other effect is that part 1 now numbers the ten regions of `91ddcbb`, whose own numstat line it also reran.
  - **Check 5:** not run here. Its private term list is the reviewer's and never enters the repo; this sub-agent skipped it on the orchestrator's instruction. The reviewer ran it on the served set and on `9e7b42c..HEAD`, with the list in a temp file outside the repo (`mktemp`), removed afterwards; nothing entered the repo. Result: PASS. Part 2 (served set, state A) printed `9 9 0 0`, so first minus second is `0` and third minus fourth is `0`: every extra hit is shared with the twin chain and they are the plan and test patterns, not new leaks; the author/committer metadata printed `0`. Part 3 (`9e7b42c..HEAD`) printed `0`. This report has only the counts.
- **Two states of the served set.** The state comes from the server's answer, never from the lack of one: the fetch of `main` must work first.
  - **A** (today): `HTTP/2.0 200 OK` for the old tip, and the fetch of it works. The sweep runs, and its only hits outside T12's allowed cases are in the footer of `89a97c0`. A5 stays open (open question 7). (2026-11-29, later: T18 accepts that footer, so A5 no longer waits on it.)
  - **B** (after GitHub Support deletes the commits): `404` or `422` for the old tip, and the fetch of it fails with `not our ref`, as for `f0eccec800c8be97a4d62196d6c123f03dbcfa76` today. That message comes with the full SHA, as `$OLD` is; with the 7-character `f0eccec`, git prints `couldn't find remote ref` instead. Nothing is left to sweep. Not run: no commit has been deleted yet.
- **Acceptance:**
  - [x] Items 1 and 2: line 3 of `AGENTS.md` is text (e), and the **Out of scope** line is text (f) (part 1).
  - [x] Items 3 and 4: the four lines end with notes (a)–(d), and commit 2 replaces only five lines in place, those four plus item 2's line, adding and removing nothing else (part 1). The other five hunks, which change lines outside those five, are the planner commit `b990168`, and they touch outside the item lines on purpose (the diagram at line 39 and T17's two table rows); part 1 records them too.
  - [x] The served set is in state A or B, read from the server's answer (part 2).
  - [x] State A only: checks 1–3 count the same on the served set as on its rewritten twin `8cc9a6b`, check 4 counts one more, and that hit (in the message of `89a97c0`, not of `273e8f4`) and the only `committed by` line are in the footer (part 2).
  - [x] Check 5 (reviewer, `<list-file>`, parts 2 and 3): in state A, the served set minus the twin equals the message of `89a97c0` minus that of `273e8f4`, so every extra hit is in the footer, and the author/committer metadata gives `0`; on `9e7b42c..HEAD` it gives `0`. The report has only the counts. The reviewer's run printed `9 9 0 0` and `0` for the metadata (part 2) and `0` (part 3): PASS.
  - [x] T17 adds no leak: on `HEAD`, checks 1–4 count the same as on `9e7b42c`, and the patches of `9e7b42c..HEAD` give `0` for each (part 3).
  - [x] Only `AGENTS.md` and `docs/PLAN.md` changed, no message has a footer or a trailer, and `.venv/bin/python -m pytest -q` exits 0 (part 3).
- **Test command** (from the repo root; expected output after `#`). For checks 1–4, set `P` to each pattern of T12 in turn, as T16 step 4 did: check 2 joins its four prefixes with `|`, check 3 joins its six patterns with `|`, and check 4 is the pattern in T12's check-4 report line.
  ```
  # part 1: texts
  sec() { sed -n "/^## $1\./,/^## /p" docs/PLAN.md; }
  grep -c 'Repo PRIVADO' AGENTS.md                                                        # 0
  sed -n 3p AGENTS.md | grep -c '^- Repo PÚBLICO (decisão do dono, 2026-11-29)\. .*em `HEAD` antes de todo push\. .*Hugging Face)\.$'   # 1
  git diff --numstat 9e7b42c HEAD -- AGENTS.md                                            # 1, 1, AGENTS.md
  sed -n '/^## Out of scope/,$p' docs/PLAN.md | grep -c 'Making the repo public'           # 0
  sed -n '/^## Out of scope/,$p' docs/PLAN.md | grep -c '^- Releases, packages and model uploads (Hugging Face)\. The owner made the repo public on 2026-11-29, outside this plan\.$'   # 1
  grep -c '^- \*\*A5\.\*\* The leak sweep is clean\. (2026-11-29: .* See T17 and open question 7\.)$' docs/PLAN.md   # 1
  sec D1 | grep -c 'on `origin/main`\. (2026-11-29: this check reads only `origin/main`\. .*see T17\.)$'   # 1
  sec T12 | grep -c '`git ls-remote origin`)\. Since the repo became public (2026-11-29), .*T17 has the command\.$'   # 1
  sec T13 | grep -c '^  - \[x\] A5: .*(2026-11-29: this covers `origin/main` only\. T17 sweeps the commits that GitHub still serves by SHA\.)$'   # 1
  sed '/^## T17\./,/^## Out of scope/{/^## Out of scope/!d}' docs/PLAN.md | wc -l          # 921: the lines outside T17, not a check of its text
  # part 2: what GitHub serves outside origin/main
  R=$(gh repo view --json nameWithOwner -q .nameWithOwner); U="$(gh repo view --json url -q .url).git"
  OLD=$(gh api "repos/$R/activity?per_page=100" --paginate \
    -q '.[] | select(.activity_type=="force_push" or .activity_type=="branch_deletion") | .before' | sort -u)
  echo "$OLD" | cut -c1-7 | paste -sd' '                       # fe832d2 (any other answer: stop and replan)
  gh api -i "repos/$R/commits/$OLD" 2>&1 | head -1             # A: HTTP/2.0 200 OK; B: HTTP/2.0 404 or 422
  A=$(mktemp -d); g() { GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 git -C "$A" "$@"; }
  g init -q --bare && g fetch -q "$U" refs/heads/main:refs/heads/main && echo main ok   # main ok (else stop: no answer is not state B)
  g fetch -q "$U" $OLD 2>&1 | grep -c 'not our ref'            # A: 0; B: 1, and B stops here
  g rev-list $OLD --not main | wc -l                           # 20
  g rev-list --max-parents=0 $OLD | cut -c1-7                  # 89a97c0
  diff <(g log --format='%T %s %an %ae %ad %cn %ce %cd' $OLD) <(g log --format='%T %s %an %ae %ad %cn %ce %cd' 8cc9a6b) && echo same   # same
  echo $(g log $OLD --not main -p --format='%H%n%B' | grep -cE -e "$P") $(g log 8cc9a6b -p --format='%H%n%B' | grep -cE -e "$P") $(g log -1 --format=%B 89a97c0 | grep -cE -e "$P") $(g log -1 --format=%B 273e8f4 | grep -cE -e "$P")   # check 1: 0 0 0 0; 2: 11 11 0 0; 3: 2 2 0 0; 4: 20 19 1 0
  g log $OLD --not main --format=%B | grep -ci 'committed by'                     # 1
  g log -i --grep='committed by' --format=%h $OLD --not main                      # 89a97c0
  g log $OLD --not main --format='%(trailers)' | grep -c .                        # 0
  g log $OLD --not main --format='%ae%n%ce' | grep -vc 'users\.noreply\.github\.com$'   # 0
  echo $(g log $OLD --not main -p --format='%H%n%B' | grep -cFi -f <list-file>) $(g log 8cc9a6b -p --format='%H%n%B' | grep -cFi -f <list-file>) $(g log -1 --format=%B 89a97c0 | grep -cFi -f <list-file>) $(g log -1 --format=%B 273e8f4 | grep -cFi -f <list-file>)   # check 5, reviewer only: first minus second = third minus fourth
  g log $OLD --not main --format='%H|%an|%ae|%cn|%ce' | grep -cFi -f <list-file>   # check 5, reviewer only: 0
  rm -rf "$A"
  # part 3: T17 adds no leak and touches only two files
  echo $(git grep -nIE -e "$P" HEAD | wc -l) $(git grep -nIE -e "$P" 9e7b42c | wc -l) $(git log 9e7b42c..HEAD -p --format='%H%n%B' | grep -cE -e "$P")   # check 1: 0 0 0; 2: 6 6 0; 3: 2 2 0; 4: 27 27 0
  git log 9e7b42c..HEAD -p --format='%H%n%B' | grep -cFi -f <list-file>        # check 5, reviewer only: 0
  git diff --name-only 9e7b42c HEAD | paste -sd' '                                # AGENTS.md docs/PLAN.md
  git log 9e7b42c..HEAD --format=%B | grep -ci 'committed by'                     # 0
  git log 9e7b42c..HEAD --format='%(trailers)' | grep -c .                        # 0
  .venv/bin/python -m pytest -q                                                   # exit 0
  ```
  The planner ran this block on 2026-11-29 on the local development VM, in a scratch clone: the planner's commit on top of `9e7b42c`, then stand-ins for commits 1–3 made from texts (a)–(f), and it printed every expected value of state A. Check 5 ran only with a stand-in list of harmless words, to check the syntax: the real list was not run. Before commits 1–3, part 1 printed `1`, `0`, nothing, `1`, `0`, `0`, `0`, `0`, `0`, `921`, part 2 printed the same values, and part 3 printed the same counts and only `docs/PLAN.md`.
- **Closing (planner, 2026-11-29, after review round 3).** Three implementer → reviewer rounds returned CHANGES, so the planner replans the close, as for T15. The round-3 reviewer reported that the delivery is right (the texts match byte for byte, the arithmetic reproduces, the sweep is clean, check 5 passed and the tests pass). Every finding of the three rounds is in T17's own lines, none in the texts (a)–(f) that it pastes. Round 4 replaces five lines above this bullet, one for one, so lines 1–1018 keep their numbers, and it changes nothing outside T17.
  - **In:**
    1. Round 3, finding 1: line 989 is in part 1 (texts), and line 960 lists it among the checks of the texts. But its `!d` deletes T17 and counts the rest of the file, so it prints `921` whatever T17 says. Line 989 keeps its command and says what it counts. Line 960 quotes the command in full and gives its count on `9e7b42c`.
    2. Round 3, finding 2: lines 920 and 967 tie `not our ref` to `f0eccec`. For that 7-character SHA, git prints `couldn't find remote ref`; it prints `not our ref` for the full SHA, `f0eccec800c8be97a4d62196d6c123f03dbcfa76`. Both lines now use the full SHA and name the other message.
    3. Round 3, finding 3: line 915 says that the views answer HTTP 200, but the archive host answers `302` first and `200` only after the redirect. The line now says "after any redirect (`curl -L`)".
  - **Out:** the rest of T17, which passed rounds 1–3; `AGENTS.md`; everything outside T17.
  - **New lines, word for word.** Each block is one whole line of this file, without the two-space indent of this list. Block `fix-<n>` replaces line `<n>`. The new facts in them come from the closing check below, which the planner ran on 2026-11-29 on the local development VM.
  ```text fix-915
      - GitHub still serves by SHA, without login, the chain from before the D1 force-push: 20 commits, root `89a97c0`, tip `fe832d2`. The API, the `.patch` and HTML pages, and the raw-file and archive hosts answer HTTP 200 after any redirect (`curl -L`; the archive host answers `302` first, as the closing check below shows), and an anonymous `git fetch` of the whole chain works. `750d373` and `f0eccec` answer 404 or 422. The repo's activity shows the force-push at 2026-11-28T02:29:44Z (`fe832d2` → `7d04900`).
  ```
  ```text fix-920
    - Checked by the planner (2026-11-29, local development VM, on `9e7b42c`): the activity API lists one `force_push` (2026-11-28T02:29:44Z, `fe832d2` → `7d04900`) and no `branch_deletion`. `git rev-list --count origin/main` prints `52`, and its 52 commits have `0` non-noreply addresses, `0` `committed by` lines and `0` trailers. With no git config at all, a fetch of that SHA into an empty scratch repo gets 20 commits with root `89a97c0`. `gh api -i repos/$R/commits/<sha>` answers `HTTP/2.0 200 OK` for `fe832d2` and `HTTP/2.0 422 Unprocessable Entity` for `f0eccec` and `750d373`. The same fetch fails with `not our ref` for `f0eccec800c8be97a4d62196d6c123f03dbcfa76`, and with `couldn't find remote ref` for the 7-character `f0eccec` (the closing check below).
  ```
  ```text fix-960
    - **Part 1 (texts), commit 1 in the tree:** `grep -c 'Repo PRIVADO' AGENTS.md` → `0`; the `sed -n 3p` check → `1`; `git diff --numstat 9e7b42c HEAD -- AGENTS.md` → `1 1 AGENTS.md`; the **Out of scope** hits → `0` and `1`; notes (a), (b), (c), (d) → `1` each. Every expected value. The last line of part 1 does not check the texts: `sed '/^## T17\./,/^## Out of scope/{/^## Out of scope/!d}' docs/PLAN.md | wc -l` deletes T17 and counts the lines outside it, so it prints `921` whatever T17 says. On `9e7b42c`, which has no T17, it prints `918`.
  ```
  ```text fix-967
    - **B** (after GitHub Support deletes the commits): `404` or `422` for the old tip, and the fetch of it fails with `not our ref`, as for `f0eccec800c8be97a4d62196d6c123f03dbcfa76` today. That message comes with the full SHA, as `$OLD` is; with the 7-character `f0eccec`, git prints `couldn't find remote ref` instead. Nothing is left to sweep. Not run: no commit has been deleted yet.
  ```
  ```text fix-989
    sed '/^## T17\./,/^## Out of scope/{/^## Out of scope/!d}' docs/PLAN.md | wc -l          # 921: the lines outside T17, not a check of its text
  ```
  - **Step 1, the edit.** Run it from the repo root, on a clean tree, with `HEAD` on the planner's commit `docs(plan): replan T17's close after review round 3`. It stops if any of the five lines differs from the same line of `9bfdb13`, replaces only those five lines, and prints `5 5 docs/PLAN.md`. It does not commit.
  ```
  (
  set -eu
  cd "$(git rev-parse --show-toplevel)"
  test -z "$(git status --porcelain)"
  test "$(git log -1 --format=%s)" = "docs(plan): replan T17's close after review round 3"
  L='915p;920p;960p;967p;989p'
  cmp <(sed -n "$L" docs/PLAN.md) <(git show 9bfdb13:docs/PLAN.md | sed -n "$L")
  M=$(mktemp -d); trap 'rm -rf "$M"' EXIT
  msg() { awk -v k="$1" '$0 == "  ```text " k {f=1; next} f && $0 == "  ```" {exit} f {sub(/^  /, ""); print}' docs/PLAN.md; }
  for n in 915 920 960 967 989; do msg fix-$n > "$M/$n"; test "$(wc -l < "$M/$n")" -eq 1; done
  awk -v d="$M" '{ f = d "/" FNR; if ((getline l < f) > 0) print l; else print }' docs/PLAN.md > "$M/new"
  cp "$M/new" docs/PLAN.md
  git diff --numstat
  )
  ```
  - **Step 2, commit C.** Only `docs/PLAN.md`. Tick the box below (`- [ ]` → `- [x]`) and add one line right under it, indented four spaces, with the date of the run:
  ```text
  - **Run** (<date>, local development VM, on commit C): the closing check printed every expected value; check 5 is the reviewer's.
  ```
  Run `.venv/bin/python -m pytest -q` (exit 0), then commit with this message, which has no footer and no trailer:
  ```text close-t17
  docs(plan): fix T17's record after review round 3

  Line 989 and the part 1 report counted the lines outside T17 among the
  checks of T17's texts. Both now say what the count measures, and the
  report quotes the command in full.

  Lines 920 and 967 now tie `not our ref` to the full SHA of `f0eccec`.
  With the 7-character SHA, git prints `couldn't find remote ref`.

  Line 915 now says that the views answer 200 after any redirect, since
  the archive host answers 302 first.
  ```
  ```
  msg() { awk -v k="$1" '$0 == "  ```text " k {f=1; next} f && $0 == "  ```" {exit} f {sub(/^  /, ""); print}' docs/PLAN.md; }
  git add docs/PLAN.md && git commit -q -F <(msg close-t17)
  ```
  Then run the closing check on `HEAD`. If a line does not print its expected value because of commit C's own edit, fix that edit, `git add docs/PLAN.md`, run pytest again and `git commit --amend --no-edit` (commit C is local only). For any other cause, stop and return it to the orchestrator as a BLOQUEIO. Do not push.
  - **Review scope of round 4:** the planner's commit, commit C, their messages and the closing check. A finding is CHANGES only if it shows one of these: (1) a statement in those two commits is false; (2) a line of the closing check does not print its expected value on the final `HEAD`; (3) a box of T17 is not met; (4) a leak (checks 1–5). Anything else is an observation, not CHANGES: wording, style, or a true statement that could be more precise. The rest of T17 passed rounds 1–3 and is not reviewed again: a new finding there is an observation, not CHANGES, unless it shows that something is false.
  - **Acceptance:**
    - [x] The closing check below prints every expected value: run by the implementer on commit C, and by the reviewer on the final `HEAD`.
    - **Run** (2026-11-29, local development VM, on commit C): the closing check printed every expected value; check 5 is the reviewer's.
  - **Closing check** (from the repo root, on `HEAD` after commit C; expected output after `#`; the GitHub answers are those of state A):
  ```
  OUT='/^## T17\./,/^## Out of scope/{/^## Out of scope/!d}'
  msg() { awk -v k="$1" '$0 == "  ```text " k {f=1; next} f && $0 == "  ```" {exit} f {sub(/^  /, ""); print}' docs/PLAN.md; }
  PL=$(git rev-list --reverse 9bfdb13..HEAD | head -1)
  # round 4 changes only the five lines, the box and the Run line, all inside T17
  git log --reverse --format=%s 9bfdb13..HEAD | paste -sd'|'           # docs(plan): replan T17's close after review round 3|docs(plan): fix T17's record after review round 3
  git diff --name-only 9bfdb13 HEAD                                    # docs/PLAN.md
  diff <(git show 9bfdb13:docs/PLAN.md | sed "$OUT") <(sed "$OUT" docs/PLAN.md) && echo same   # same
  git diff --numstat "$PL" HEAD                                        # 7 6 docs/PLAN.md
  for n in 915 920 960 967 989; do sed -n "${n}p" docs/PLAN.md | cmp -s - <(msg fix-$n) && echo $n; done | paste -sd' '   # 915 920 960 967 989
  git log 9bfdb13..HEAD --format='%ae%n%ce' | grep -vc 'users\.noreply\.github\.com$'   # 0
  git log 9bfdb13..HEAD --format=%B | grep -ci 'committed by'          # 0
  git log 9bfdb13..HEAD --format='%(trailers)' | grep -c .             # 0
  # finding 1: the count of line 989 does not depend on T17
  sed "$OUT" docs/PLAN.md | wc -l                                      # 921
  sed '/^## T17\./a x' docs/PLAN.md | sed "$OUT" | wc -l               # 921
  git show 9e7b42c:docs/PLAN.md | grep -c '^## T17\.'                  # 0
  git show 9e7b42c:docs/PLAN.md | sed "$OUT" | wc -l                   # 918
  # findings 2 and 3: what GitHub answers
  R=$(gh repo view --json nameWithOwner -q .nameWithOwner); W=$(gh repo view --json url -q .url); U="$W.git"
  OLD=$(gh api "repos/$R/activity?per_page=100" --paginate \
    -q '.[] | select(.activity_type=="force_push" or .activity_type=="branch_deletion") | .before' | sort -u)
  echo "$OLD"                                                          # fe832d2e1f19be83a9fd00d7e4a2b99f8b2854a3
  gh api -i "repos/$R/commits/$OLD" 2>&1 | head -1                     # HTTP/2.0 200 OK
  for u in "$W/commit/$OLD" "$W/commit/$OLD.patch" "$(echo "$W" | sed 's/github/raw.githubusercontent/')/$OLD/README.md" "$W/archive/$OLD.tar.gz"; do
    curl -sL -o /dev/null -w '%{http_code}\n' "$u"; done | paste -sd' '   # 200 200 200 200
  curl -s -o /dev/null -w '%{http_code}\n' "$W/archive/$OLD.tar.gz"   # 302
  A=$(mktemp -d); g() { GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 git -C "$A" "$@"; }
  g init -q --bare && g fetch -q "$U" refs/heads/main:refs/heads/main && echo main ok   # main ok
  g fetch -q "$U" f0eccec800c8be97a4d62196d6c123f03dbcfa76 2>&1 | grep -c 'not our ref'   # 1
  g fetch -q "$U" f0eccec 2>&1 | grep -c "couldn't find remote ref"                       # 1
  rm -rf "$A"
  # no leak, and the tests: part 3 of the test command above (lines 1011–1016, with `P` set as line 976 says) prints its expected values; then
  git log 9e7b42c..HEAD -p --format='%H%n%B' | grep -cFi -f <list-file>   # check 5, reviewer only: 0
  .venv/bin/python -m pytest -q                                        # exit 0
  ```
  On 2026-11-29, on the local development VM, the planner ran this in a scratch clone, with this text committed on top of `9bfdb13`: step 1 printed `5 5 docs/PLAN.md`, a stand-in for commit C made as step 2 says gave `7 6 docs/PLAN.md` and `42 passed`, and then the closing check and parts 1 and 3 of the test command printed every expected value. Check 5 ran only with a stand-in list of harmless words, to check the syntax: the real list was not run. With one of the five lines changed, step 1 stopped at its `cmp` and left the tree clean.
- **Not in scope:**
  - deleting the 20 commits: asking GitHub Support, accepting the footer, or deleting and re-creating the repo are the owner's call (open question 7). Re-creating the repo also loses the CI run ids that this plan cites;
  - publishing a model, a release or a package (Hugging Face, PyPI, GitHub Releases);
  - removing the SHAs from before D1 from this plan (lines 3, 81, 87, 92 and 899 of `docs/PLAN.md` at `9e7b42c`): they stay in the history of `origin/main`, so removing them hides nothing, and D1 and T16 keep them on purpose;
  - `README.md:37` (`git clone <this repo>`): the real URL has the owner's handle, which AGENTS.md line 4 and T12 check 4 forbid;
  - `RESULTS.md:28` ("The word itself is not published"): still true;
  - line 1 of `docs/PLAN.md` ("ready to publish") and T12's goal (line 537 at `9e7b42c`, "what would be published"): dated, not false;
  - rerunning T13 or unticking its boxes: note (d) says what changed.
- **Gate:** none. The push is the orchestrator's call. The owner's choice (open question 7) does not block T17.
- **Depends on:** T16

## T18. Commits from before D1: accept the footer

- **Goal:** close open question 7 with what GitHub offers this account, and record how A5 stands.
- **Facts (2026-11-29):**
  - Reported by the orchestrator, not checked by the planner (the ticket is in the owner's support account, and `gh api user -q .plan.name` printed nothing): the owner opened a GitHub Support ticket asking to delete the unreachable commits and their cached views, which is the Support option of open question 7. Support answered at 22:16 UTC the same day: dedicated support exists only on paid plans, the account is on GitHub Free, and the ticket was closed with no action.
  - Also reported by the orchestrator: the owner's words for this question on 2026-11-29 were "só faz o recomendado" (apply the recommended option, without choosing). They authorize whatever option is recommended; the owner did not pick option 1.
  - Official GitHub Docs pages, read by the planner on 2026-11-29. They are named here, not linked, so that T18 adds no check-4 hit:
    1. "Removing sensitive data from a repository": after a rewrite and a force-push, old commits stay reachable "Directly via their SHA-1 hashes in cached views on GitHub". To remove cached views and garbage-collect them, the page says "Contact us through the GitHub Support portal", and it says "GitHub Support won't remove non-sensitive data". It names no self-service way.
    2. "About GitHub Support": "If your account uses GitHub Free, you can speak to GitHub users and staff on the GitHub Community discussions for most issues, and you can contact GitHub Support to report account, security, and abuse issues."
    3. "GitHub Private Information Removal Policy": it covers content that "should have been kept confidential" and "whose public availability poses a specific or targeted security risk". The footer is neither: its name and handle are already public in every commit (next bullet).
    4. "GitHub General Privacy Statement": a deletion request goes by e-mail, with no plan limit. The planner's read of the page found no mention of commits, commit messages or cached views.
    None of the four pages names a free way to delete commits that GitHub serves by SHA.
  - What the footer adds (planner, 2026-11-29, local development VM, commands below). It is the last line of the message of `89a97c0`: a name, one link to a GitHub profile, and a tool name with one link to the tool. (T17's report calls both links profile links; one of them is the tool's.) Once accents are removed, the footer contains the author name of all 60 commits of `efcef82`, which share one identity. The profile link has the handle of the noreply address of those commits, which the repo URL also shows. The tool's host is in no file and no message of `efcef82`. So the footer adds only the accented spelling of a public name and the tool name. Commands, from the repo root; they print counts only, never the footer, the name, the handle or the host; expected output after `#`:
  ```
  R=$(gh repo view --json nameWithOwner -q .nameWithOwner); U="$(gh repo view --json url -q .url).git"
  A=$(mktemp -d); g() { GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 git -C "$A" "$@"; }
  g init -q --bare && g fetch -q "$U" refs/heads/main:refs/heads/main && g fetch -q "$U" fe832d2e1f19be83a9fd00d7e4a2b99f8b2854a3 && echo fetched   # fetched
  F=$(g log -1 --format=%B 89a97c0 | grep -i 'committed by')
  N=$(git log -1 --format=%an efcef82); H=$(git log -1 --format=%ae efcef82 | sed 's/^[0-9]*+//; s/[@].*//')
  t() { iconv -f utf-8 -t ascii//TRANSLIT; }
  T=$(printf '%s\n' "$F" | grep -oE '[a-z]+://[^ )]+' | grep -v 'github\.com' | cut -d/ -f3)
  g log -1 --format=%B 89a97c0 | sed '/^$/d' | tail -1 | grep -ci 'committed by'   # 1: the footer is the last line
  printf '%s\n' "$F" | grep -oE '[a-z]+://' | wc -l                                  # 2: two links
  git rev-list --count efcef82                                                        # 60
  git log efcef82 --format='%an|%ae|%cn|%ce' | sort -u | wc -l                        # 1: one identity
  printf '%s\n' "$F" | grep -cF -- "$N"                                               # 0: not byte for byte
  printf '%s\n' "$F" | t | grep -ciF -- "$(printf '%s' "$N" | t)"                     # 1: the same name once accents are removed
  printf '%s\n' "$F" | grep -cF -- "$H"                                               # 1: the handle
  gh repo view --json url -q .url | grep -cF -- "$H"                                  # 1
  git grep -IF -- "$T" efcef82 | wc -l                                                # 0
  git log efcef82 -p --format=%B | grep -cF -- "$T"                                   # 0
  rm -rf "$A"
  ```
  - State A still holds: on 2026-11-29 (planner, local development VM) `gh api -i repos/$R/commits/fe832d2e1f19be83a9fd00d7e4a2b99f8b2854a3` printed `HTTP/2.0 200 OK`, and `gh api repos/$R -q .forks_count` printed `0`.
- **Options** (planner, 2026-11-29):
  1. **Accept the footer.** Risk: low, for the reason in the bullet above. Cost: none. Loss: none.
  2. **Pay for a plan, then a new ticket.** Risk: Support may still refuse, since it "won't remove non-sensitive data". Cost: a paid plan. Loss: none. Only the owner can pay and open the ticket.
  3. **Delete and re-create the repo.** Risk: destructive and cannot be undone, and the four pages do not say that it removes the cached views. Cost: a new push and new CI runs. Loss: the CI run ids that this plan cites as evidence (T13, T14, T16), the activity log and the repo settings. Only the owner can delete the repo.
  4. **Another free way:** none in the four pages above.
- **Decision:** option 1, the planner's recommendation, applied under the owner's authorization of 2026-11-29 to apply the recommended option. It allows one line only: the last line of the message of `89a97c0`, which holds check 4's one extra hit and the one `committed by` line of the served set (T17, part 2). Any other hit in the served set is still a leak.
- **How A5 stands:** A5 holds for `origin/main` (T13), and the served set has one recorded, accepted residue: that line. A5 is not "clean" there. If GitHub ever deletes the 20 commits (state B), nothing is left to sweep.
- **Items** (match the old text, not the line number: T18's two table rows moved every later line down by two):
  1. The A5 line of **Definition of done**: append note (g).
  2. T12's last **Allowed** bullet, `  - the search patterns themselves, ...`: append text (h).
  3. Open question 7: in its bold title, the words `open, owner, 2026-11-29` become `resolved 2026-11-29, T18`. Append note (i) at the end of the line.
  4. T17's state-A bullet, `  - **A** (today): ...`: append note (j).
- **Text to paste, word for word** (without the two-space indent of this list). Each goes at the end of the named line, after one space. No line is added or removed.
  (g)
  ```markdown
  (2026-11-29, later: GitHub Support closed the deletion request with no action, because the account is on GitHub Free. T18 makes the last line of the message of `89a97c0` an allowed case, so A5 holds for `origin/main` with one recorded residue in what GitHub serves by SHA. See T18.)
  ```
  (h)
  ```markdown
  Since 2026-11-29 (T18), also the last line of the message of `89a97c0`, which GitHub still serves by SHA, and only that line.
  ```
  (i)
  ```markdown
  (2026-11-29, later: Support closed the deletion request with no action, because the account is on GitHub Free. T18 accepts the footer: that is the planner's recommendation, applied under the owner's authorization to apply the recommended option. Part 2 of T17's test command keeps showing state A, and the footer is an allowed case.)
  ```
  (j)
  ```markdown
  (2026-11-29, later: T18 accepts that footer, so A5 no longer waits on it.)
  ```
- **Steps:**
  1. Edit the four lines of items 1–4. Only `docs/PLAN.md`.
  2. Run the test command.
  3. Add a **Report** bullet to T18 with each output and the state (A or B) of the served set, and tick the boxes. Run `.venv/bin/python -m pytest -q` (exit 0), then make one commit (`docs(plan): ...`), only `docs/PLAN.md`, in English, with no footer and no trailer.
  4. The orchestrator pushes and checks that CI on the pushed SHA concludes `success`, as for T14.
- **Report (2026-11-29, run by the implementation sub-agent on the local development VM, Python 3.12.3, pytest 9.2.0).** The served set is in **state A**. c1–c4 print `ok`, and no open question has `open, owner` (`0`). c5: outside T18 the diff against the planner's commit prints `4` and `8`, the four item lines replaced in place. c6: part 2 of T17's test command printed `fe832d2`, `HTTP/2.0 200 OK`, `main ok`, `0` for `not our ref`, `20` commits, root `89a97c0`, `same`, checks 1–4 `0 0 0 0`, `11 11 0 0`, `2 2 0 0` and `20 19 1 0`, `1` for `committed by` with only `89a97c0`, `0` trailers and `0` non-noreply addresses. c7: on `HEAD`, checks 1–4 count `0 0 0`, `6 6 0`, `2 2 0` and `27 27 0`, the patches of `efcef82..HEAD` give `0`, `git diff --name-only efcef82 HEAD` prints `docs/PLAN.md`, `committed by` `0`, trailers `0` and non-noreply `0`, and `.venv/bin/python -m pytest -q` → `42 passed in 7.41s`, exit 0. Check 5 (reviewer, `<list-file>`) was not run here: this sub-agent skipped it on the orchestrator's instruction. This report has only the counts.
- **Acceptance** (each box names the lines of the test command that check it):
  - [x] c1. The A5 line ends with note (g).
  - [x] c2. T12's last **Allowed** bullet ends with text (h).
  - [x] c3. Open question 7 has the new title words and ends with note (i), and no open question has the words `open, owner`.
  - [x] c4. T17's state-A bullet ends with note (j).
  - [x] c5. Outside T18, the only change since the planner's commit is the four item lines, each replaced in place.
  - [x] c6. The served set is in state A and part 2 of T17's test command prints every state-A value, or it is in state B.
  - [x] c7. T18 adds no leak: on `HEAD`, checks 1–4 count the same as on `efcef82`, the patches of `efcef82..HEAD` give `0` for each, and the reviewer's check 5 gives `0`. Only `docs/PLAN.md` changed, no message has a footer, a trailer or a non-noreply address, and `.venv/bin/python -m pytest -q` exits 0.
- **Test command** (from the repo root, on `HEAD` after step 3; expected output after `#`). For c7, set `P` to each pattern of T12 in turn, as T17's test command says.
  ```
  sec() { sed -n "/^## $1\./,/^## /p"; }
  OUT='/^## T18\./,/^## Out of scope/{/^## Out of scope/!d}'
  PL=$(git rev-list --reverse efcef82..HEAD | head -1)
  git log -1 --format=%s "$PL"                                   # docs(plan): plan T18, accepting the pre-D1 footer
  OF=$(mktemp); git show "$PL":docs/PLAN.md > "$OF"
  blk() { awk -v k="  ($1)" '$0 == k {f=1; next} f && $0 == "  ```markdown" {next} f && $0 == "  ```" {exit} f {sub(/^  /, ""); print}' "$OF"; }
  line() { case $1 in
    a5) grep '^- \*\*A5\.\*\* ' "$2" ;;
    t12) sec T12 < "$2" | grep '^  - the search patterns themselves, ' ;;
    oq7) sed -n '/^## Open questions/,$p' "$2" | grep '^7\. ' ;;
    t17) sec T17 < "$2" | grep '^  - \*\*A\*\* (today): ' ;;
  esac; }
  # the new line must be the old line of the planner's commit, then one space, then the pasted text
  chk() { o=$(line $1 "$OF"); test "$(line $1 docs/PLAN.md)" = "${o/open, owner, 2026-11-29/resolved 2026-11-29, T18} $(blk $2)" && echo ok || echo FAIL; }
  chk a5 g                                                       # c1: ok
  chk t12 h                                                      # c2: ok
  chk oq7 i                                                      # c3: ok
  sed -n '/^## Open questions/,$p' docs/PLAN.md | grep -c 'open, owner'   # c3: 0
  chk t17 j                                                      # c4: ok
  diff <(sed "$OUT" "$OF") <(sed "$OUT" docs/PLAN.md) | grep -c '^[0-9]*c[0-9]*$'   # c5: 4
  diff <(sed "$OUT" "$OF") <(sed "$OUT" docs/PLAN.md) | grep -c '^[<>]'             # c5: 8
  rm -f "$OF"
  # c6: part 2 of T17's test command, from its `R=` line to its `rm -rf` line   # state A: every state-A value; state B: the `not our ref` line prints 1
  # c7
  echo $(git grep -nIE -e "$P" HEAD | wc -l) $(git grep -nIE -e "$P" efcef82 | wc -l) $(git log efcef82..HEAD -p --format='%H%n%B' | grep -cE -e "$P")   # check 1: 0 0 0; 2: 6 6 0; 3: 2 2 0; 4: 27 27 0
  git log efcef82..HEAD -p --format='%H%n%B' | grep -cFi -f <list-file>   # check 5, reviewer only: 0
  git diff --name-only efcef82 HEAD                              # docs/PLAN.md
  git log efcef82..HEAD --format=%B | grep -ci 'committed by'    # 0
  git log efcef82..HEAD --format='%(trailers)' | grep -c .       # 0
  git log efcef82..HEAD --format='%ae%n%ce' | grep -vc 'users\.noreply\.github\.com$'   # 0
  .venv/bin/python -m pytest -q                                  # exit 0
  ```
  The planner ran this block on 2026-11-29 on the local development VM, in a scratch clone: the planner's commit on top of `efcef82`, then a stand-in for steps 1 and 3 made from texts (g)–(j), and it printed every expected value. On the planner's commit alone, `chk` printed `FAIL` four times, the `open, owner` count printed `1`, and c5 printed `0` and `0`. c6 ran from the repo root, since its `gh` lines need the GitHub remote, and printed every state-A value. Check 5 ran only with a stand-in list of harmless words, to check the syntax: the real list was not run. In the same clone, T17's count of the lines outside T17 printed `923` before and after the stand-in, and T17's grep for note (a) printed `1` before it and `0` after it.
- **Not in scope:**
  - deleting the 20 commits by any route: options 2 and 3 need the owner, and option 1 is applied;
  - rerunning T17's checks on later commits: they describe `efcef82` and earlier. Already on the planner's commit, T18's two table rows move every later line down by two, and `sed '/^## T17\./,/^## Out of scope/{/^## Out of scope/!d}' docs/PLAN.md | wc -l` prints `923`, not `921`: the two rows count, and T18 does not, since it sits inside the range that command deletes. After step 1, T17's grep for note (a) prints `0` too, because the A5 line no longer ends with note (a);
  - changing T17's records, including "two profile links";
  - rerunning T13 or unticking its boxes: note (g) says what changed.
- **Gate:** none. The push is the orchestrator's call.
- **Depends on:** T17

## Out of scope

- Improving recall or false alarms: no re-tuning, new augmentation, voice conversion or k-of-n rule. (2026-12-01: this bounds the plan above. Wake word v2, below, takes up recall and false alarms, with voice cloning in T26, under the protocol that T19 froze.)
- Real recordings of people. No real person's audio enters the repo.
- Releases, packages and model uploads (Hugging Face). The owner made the repo public on 2026-11-29, outside this plan.

## Open questions for the orchestrator

1. **D1 (resolved 2026-11-28):** option 2 — root message rewritten and force-pushed; see D1.
2. **"Revisor" (resolved 2026-11-28):** T12 ran checks 1–5, and the reviewer ran check 5; its report is in T12.
3. **Colab access:** who runs T06–T08, and how the code gets in. The default here is a `git bundle` upload, with no token. With a token, it must never reach a log, a cell output or `.git/config`.
4. **First-word provenance (resolved 2026-11-28):** the numbers in RESULTS.md stay "machine not recorded". T11 adds no command or date that is not already in the file.
5. **Private term list for T12 (resolved 2026-11-28):** the orchestrator already has it and gives it only to the reviewer, who runs check 5. It never goes into the repo, and T12 does not wait for the owner.
6. **`embedding_model` licence (resolved 2026-11-28):** the orchestrator showed the owner the upstream sentence (`README.md:278` at `368c037`: "All of the included pre-trained models are licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license..."), said that this licence does not allow commercial use, and said that the text would record a decision of the owner, not an upstream licence. Then it asked: "o `embedding_model` do openWakeWord pode mesmo ter uso comercial?" The owner answered "embedding ok". T15 records commercial use of `embedding_model` as the owner's decision, next to the upstream quotes, which stay as they are.
7. **Commits from before D1 that GitHub still serves (resolved 2026-11-29, T18):** GitHub still serves by SHA, without login, the 20 commits of the old chain (root `89a97c0`, tip `fe832d2`), and the last line of the root's message is the footer that D1 removed. A force-push cannot remove them. The owner chooses: (a) ask GitHub Support to delete the unreachable commits and their cached views, or (b) accept the footer. Deleting and re-creating the repo also removes them, but it loses the CI run ids that this plan cites. After (a), part 2 of T17's test command shows state B, and A5 can close. After (b), it keeps showing state A, and the footer becomes an allowed case by the owner's decision. T17 does not wait for this answer. (2026-11-29, later: Support closed the deletion request with no action, because the account is on GitHub Free. T18 accepts the footer: that is the planner's recommendation, applied under the owner's authorization to apply the recommended option. Part 2 of T17's test command keeps showing state A, and the footer is an allowed case.)

---

# Plan v2: wake word v2

Rules for every task: [AGENTS.md](../AGENTS.md). This part was written on 2026-12-01 from the code at commit `480d65c`, before any v2 run (T19). The plan above is v1; its tasks and records stay as they are. v2 numbers its tasks from T19 and its decisions from D2, after the plan above. R0–R3 are the names of the v2 runs.

## v2 definition of done

- **W1.** T19 is committed before the first commit that records a v2 run. Any later change to the targets or to the protocol is a dated note that names the runs it touches.
- **W2.** The test ran twice and only twice: in T24 (R0, the v1 recipe) and in T27 (the final recipe). R1–R3 ran with `WW_DEV_ONLY=1`, no smoke and no dev-only run generated, restored or read an official test artifact (protocol; T22), and every choice between recipes cites dev base numbers only.
- **W3.** The target table below is filled for T27, whatever comes out: pass, goal or fail on each row that has a tier, and the real-voice row filled from O2 or `not run`.
- **W4.** RESULTS.md and the README have the v2 numbers, each with its command, date and machine, and the "not run" list is up to date.
- **W5.** `.venv/bin/python -m pytest -q` is green, CI is green on the pushed tip, checks 1–4 of T12 ran on `HEAD` before every push, and no model, clone or dataset is published.

## v2 targets

**References.** The planner read these on the web on 2026-12-01. They were not read again for this commit.
- openWakeWord README, upstream `main` at commit `368c037`:
  - `:121`: one Raspberry Pi 3 core runs 15–20 models in real time;
  - `:123` and `:146`: "a false-accept rate of <0.5 per hour and a false-reject rate of <5% is often reasonable in practice". That is the target of its English models;
  - `:176`: positives over noise at 5–10 dB SNR, with room impulse responses;
  - `:178`: false accepts measured on DiPCo, about 5.5 h;
  - `:236`: its models were trained on about 30,000 h of negative data. This repo has about 40 h, so that bar is a stretch for v2, not a promise.
- Picovoice `wake-word-benchmark` (its GitHub repository): it reports the "miss rate … at 1 false alarm per 10 hours".
- microWakeWord (Apache 2.0):
  - the current `.tflite` models are 52–60 KB (`okay_nabu` is 60,264 bytes in the file tree of `esphome/micro-wake-word-models`);
  - an older README (commit `577e5d4c`, 2024-02-17, removed since) gave `okay_nabu` a "false rejection rate of 2% and 0.122 false accepts per hour" on the Picovoice set, and 0.187/h on DiPCo, with positives generated by Piper. Those rates belong to the old models, not to today's file sizes.
- v1's own target: ≥ 80% recall at ≤ 1 FA/h (`RESULTS.md:22`).

**Targets.** Frozen here, before the first v2 run. Every row is reported, whichever tier it reaches.

| Metric | Pass (must) | Goal | Reference only |
|---|---|---|---|
| FA/h on the test base stream (FLEURS pt_br, MLS pt and MUSAN; see the protocol) | point ≤ 1.0 **and** 95% upper bound ≤ 1.5, on ≥ 24 listening hours | point ≤ 0.5 and upper bound ≤ 1.0 | openWakeWord < 0.5/h |
| Recall (1 − FRR) on v1's five held-out test voices in the test base stream, at the dev operating point | ≥ 85% (v1: 84.2%) | ≥ 90% | openWakeWord FRR < 5% |
| Worst of those five test voices | reported | ≥ 70% (first word: 13.3%, `RESULTS.md:74`) | — |
| Hard negatives that fire, in the test base stream | ≤ 5% | ≤ 2% | — |
| Size | head ≤ 250k parameters and ≤ 1.0 MB ONNX; the two feature models reported apart | — | microWakeWord about 60 KB in all |
| CPU latency, 1 thread, whole chain (mel + embedding + head) per 80 ms block | p50, p95 and RTF reported | both RTF ≤ 0.1 (mean ≤ 8 ms per block) **and** p95 ≤ 8 ms; each of the two gets its own mark | 15–20 models on one RPi 3 core (README `:121`) |
| Real voice (O2, outside every repo) | no tier: recall over the attempt files with a Wilson 95% interval, and FA/h of the talk files, counts only; `not run` while O2 is pending | — | no target: n is small |

- v1 for scale: the head has 213,889 parameters (counted by the planner on 2026-12-01 from the layer sizes in `build_head()`, `ww.py:608-612`), and `jabuti.onnx` was 856,923 bytes in the smoke run (T06).
- **Why 24 h.** Exact Poisson 95% intervals, computed on 2026-12-01 on the local development VM (Python 3.12.3, scipy 1.18.1, `scipy.stats.chi2`), and computed again there on 2026-12-02 with the same values:
  - over 24 h, 0.5/h (12 alarms) gives 0.26–0.87/h, and 1.0/h (24 alarms) gives 0.64–1.49/h. They overlap between 0.64 and 0.87/h, so 24 h does not separate the two rates;
  - over 8 h the intervals are wider: 0.14–1.28 against 0.43–1.97;
  - what 24 h buys is narrower intervals, narrow enough for the upper-bound part of the targets: at 24 h a point of 1.0/h keeps its upper bound (1.49) under the pass limit of 1.5, and a point of 0.5/h keeps its own (0.87) under the goal limit of 1.0; at 8 h neither does (1.97 and 1.28);
  - 0 alarms in 24 h gives an upper bound of 0.15/h;
  - v1 for comparison: 11 alarms in 7.83 h (test) give 0.70–2.51/h, and 1 alarm in 3.23 h (validation) gives 0.01–1.72/h. So v1 cannot tell 1/h from 2.5/h, and its own ≤ 1/h target sits inside the interval.
- The latency goal is the planner's inference from the RPi 3 line, not a published per-block number. A Colab CPU is not a phone, so latency is reported, not gated.

## v2 protocol

Frozen here, before any run. A run that cannot follow a rule stops with BLOQUEIO; the rule is not bent.

- **Splits.** Speakers and audio are disjoint across train, dev and test wherever the source names its speakers: the TTS voices by name, MLS by reader id, Common Voice by speaker id. Dev is the code's `val` split. Iterate on dev only. **The test runs twice:** once in T24 (R0, the v1 recipe under this protocol) and once in T27 (the final recipe). No decision is ever taken from a test number.
- **FLEURS.** Its paper guarantees only this (arXiv 2205.12446, §2.1, read by the planner on the web on 2026-12-02): "We then split the collected data into train, development (dev) and test sets with disjoint speakers between train/dev and test, with a target ratio of 7:1:2." Train and dev may share speakers. So FLEURS train stays in training and FLEURS test in the test, as in v1, and FLEURS dev audio is used nowhere in v2; only its transcripts are, as text for the dev TTS sentences (`sentences()`, `ww.py:181-185`). With no FLEURS dev audio, the split rule needs no exception. T21 reports whether the FLEURS files carry speaker ids, for the speaker counts; the answer changes no set.
- **Official test artifacts:** the test TTS clips (`work/clips_*_test*.npz`), the test base stream (`work/stream_test_*.npz`), the supplementary test streams (T26), and every score, curve or report key computed from them. Only the full runs of T24 (R0) and T27 generate, restore or read them. Every smoke (`WW_SMALL=1`) runs the final evaluation path on its own fixture in the test's place, and R1–R3 (`WW_DEV_ONLY=1`) run no test path at all (T22). The split of the MLS readers reads the durations of every reader's files, test readers included; that is not a test artifact, because it scores no model.
- **Base sets.** The dev base stream (the dev sources below, with the three dev voices' positives, hard negatives and TTS sentences) is built once, in R0, and R1–R3 and T27 restore it unchanged from the cache (T22). It alone picks the checkpoint (`cmd_train`, `ww.py:620`), the operating point and the winner. The test base stream (the test sources below, with the five test voices) is built once, in R0, and T27 restores it unchanged (T22's test cache). Every target row reads it alone: FA/h, recall, worst voice and hard negatives. `report.json` records the sha256 of each base shard (`shards_sha256`); every later run must show R0's values, or it stops with BLOQUEIO. Clones and Common Voice are measured in supplementary streams, built apart with their own seeds (`work/stream_<split>_extra_<i>.npz`), so they change neither the base streams nor their order, backgrounds or placement; they are reported as their own rows.
- **Positives (FRR).**
  - The test voices are v1's five held-out voices: Kokoro `pm_santa`, `af_sarah`, `am_michael` and `bf_emma`, and Piper `jeff` (`ww.py:55-66`), with 120 utterances each (`COUNTS`, `ww.py:69`). Today `synth_all` cuts one shuffled list of the split's clips to the count (`ww.py:221`), which does not fix the count per voice; T20 makes `gen` give each voice its exact share. The dev voices are v1's three: `af_nicole`, `bm_daniel` and `hf_beta`.
  - Clips are placed as v1's `place()` places them (`ww.py:342-354`; backgrounds from `Backgrounds.get`, `ww.py:320-330`): 20% quiet hiss, 35% coloured noise at 0–20 dB SNR, 45% other real speech at 3–20 dB SNR, and reverb on 40% of the clips (`augment`, `ww.py:333-339`). openWakeWord suggests 5–10 dB with room responses (README `:176`); v2 keeps v1's mix, so R0 stays comparable with v1.
  - Recall is reported overall and per voice, each with a Wilson 95% interval.
  - Cloned voices (T26, if it runs) are held out by speaker too, and they are measured in supplementary streams, as their own rows. The recall target reads the five v1 test voices in the test base stream only, so test #1 and test #2 measure the same set (`shards_sha256`).
  - Licences: the Kokoro-82M voices are Apache 2.0; Piper `jeff` is a CC0 dataset on a CC0 base (`THIRD_PARTY.md:12,14`). Cloned voices carry the licence of the cloning model (MIT) and of the references (CC0); see D3.
- **Negatives (FA/h).** The base sets are CC BY 4.0 and need no new account.
  - **Dev, ≥ 12 listening hours,** so one alarm moves FA/h by 0.08 instead of v1's 0.31: all of MLS pt dev (3.64 h) + the MUSAN dev slice (≥ 2.0 h) + held-out MLS-train readers, as many as the floor needs (below). No FLEURS dev (above).
  - **Test, ≥ 24 listening hours:** FLEURS pt_br test + MLS pt test (3.74 h) + the MUSAN test slice (≥ 2.0 h) + other held-out MLS-train readers, as many as the floor needs.
  - **Floors, checked before `gen`.** A split's base negative hours are the hours of its FLEURS, MLS and MUSAN files and of its held-out readers' files, counted from the file durations after every filter (the word, the MUSAN licence rule) and without any TTS audio. Dev needs ≥ 12.0 of them and test ≥ 24.0. That is enough for the listening hours: `build_stream` adds each positive or hard negative as the clip, 0.6 s of background and a 1.2 s tail (`ww.py:476-479`), and `score_stream` takes out of the listening time only 1.1 × the clip + 1.0 s (`ww.py:477,581`), which is less while the clip is shorter than 8 s; the TTS sentences only add listening time. `data` writes the split and its hours (`work/split.json`) and stops with BLOQUEIO if a floor is not met, so nothing is generated or trained on a short split.
  - **Held-out readers.** v1 draws its 9000 training files from all MLS-train readers (`speech_files`, `ww.py:164-178`), so holding readers out also changes the training pool: R0 is the v1 recipe minus the held-out readers. The rule: sort the MLS-train reader ids as integers and shuffle them with `np.random.default_rng(1201)`. In that order, give each reader to dev while dev's base negative hours are below 12.0, then to test while test's are below 24.0. A reader gives at most 4.0 h to a set (its files in sorted order, cut at 4.0 h; the rest of that reader's files are used nowhere). Every other reader is train. The run writes the reader ids and hours (T21); this plan does not. If the readers run out before both floors are met: BLOQUEIO.
  - **MUSAN** keeps the music files that pass the licence rule (T21) and all the noise files. It is split by file: sort the kept files by path, shuffle them with `np.random.default_rng(1202)`, and give files in that order to dev until its slice has ≥ 2.0 h, then to test until its slice has ≥ 2.0 h; the rest is the train slice. If the music is dropped, the same rule runs on the noise files alone (6 h in all, per the source below), and the readers fill what the floors still need. The train slice enters training only in R1 (T25).
  - **The word.** An utterance whose transcript contains the word is dropped from every negative set, as `sentences()` already does for the TTS sentences (`ww.py:181-185`).
  - **What counts,** as in v1 (`score_stream`, `ww.py:565-585`): every trigger outside a positive or hard-negative window is a false alarm, and each trigger inside a TTS sentence is one too. FA/h divides by the listening hours. Each FA/h comes with its exact Poisson 95% interval, and with the alarm count and listening hours per source: FLEURS, MLS, MUSAN, TTS sentences, and Common Voice once O1 is done.
  - **Speakers.** The speaker count of each negative set is reported next to its hours (MLS by reader id; a source without speaker ids says so). `report.json` holds counts and synthetic labels only (T28 checks it); the reader ids and the Common Voice ids stay in the run's own files (`work/split.json`, `$WW_SAVE`), outside git.
  - **Common Voice pt** (CC0) dev and test clips are measured only after O1, in supplementary streams, as their own source rows (base sets, above). The pass and goal rows read the base streams only.
  - **RAM.** Each stream is stored as shards of ≤ 8.5 h, the size that ran on the 12.7 GiB runtime in T07, and scored as one stream: the score series of the shards are joined in time order, and `triggers()` and `score_stream()` run once on the joined series. T21 fixes the job grids and the boundary rules. `ww.py` already records the ONNX memory growth on long input (`ww.py:501-503`).
  - **Sources** (the planner's web read of 2026-12-01; not read again for this commit):
    - MLS pt has 160.96 / 3.64 / 3.74 h of train / dev / test (arXiv 2012.03411, Table 2), under CC BY 4.0 (OpenSLR resource 94). `ww.py data` already downloads the whole archive; v1 trained on about 37 h of it.
    - Few speakers: MLS pt train has only 42 readers (26 male, 16 female), and dev and test have 10 each. The splits share no speaker (same paper: "there is no speaker overlap between the training, development and test sets"). So the held-out hours come from a handful of readers (at most 4.0 h each) of audiobook speech, which is thin for false alarms. That is why Common Voice (3,860 speakers) is worth O1 even without T26.
    - MUSAN is CC BY 4.0 (OpenSLR resource 17), with 42.5 h of music "used for commercial purposes" and 6 h of noise (arXiv 1510.08484). The licence of each music file is not confirmed; T21 checks it.
- **Operating point.** Chosen on the dev base stream only: the highest recall with FA/h ≤ 0.5 and hard negatives ≤ 10%, over the thresholds `THRS` (`ww.py:588`) and the patiences 1–4 (`ww.py:669`), as `pick()` does (`ww.py:615-617`). If no point passes, threshold 0.99 and patience 4, as now (`ww.py:686`). It is applied unchanged to the test. Also reported: the recall at FA/h ≤ 0.5 and at ≤ 1.0, and the DET curve (FRR against FA/h), which is every point of `val_curves` and `test_curves_batch` in `report.json`.
- **Latency and size.** Stream 600 s of the first test base shard (300 s of the fixture in a smoke, T23) through `openwakeword.Model` on one CPU thread of the Colab runtime, timing each 80 ms block: p50, p95 and RTF (mean ÷ 80 ms), each reported on its own. Record the file sizes of the head and of the two feature models (ONNX and TFLite), and the head's parameter count. `run_info.txt` already records the CPU, `nproc` and AVX (T14).
- **Real voice** (O2, outside every repo): `python ww.py real <folder>`, which prints the triggers per file (`cmd_real`). Each attempt at the word is its own file (O2's text: files `a`, `b` and `c`), and a file with at least one trigger is a hit; further triggers in it are not counted. Recall = hits ÷ attempt files, with a Wilson 95% interval over the files. The talk files without the word (`d` and `e`) give FA/h (their triggers ÷ their hours). Only the counts and the conditions enter the docs; while O2 is pending, the row reads `not run`.
- **One variable per run,** on the frozen word `jabuti` (D2). This is the lesson of round 2 (`RESULTS.md:49-64`). R1's one variable is the training negative pool (more MLS hours plus the MUSAN train slice). Dated note (2026-12-05, W1; runs touched: T25's smoke and R1): under R0's split the training readers have 46 MLS files (T24, F-a), so "every MLS file of the training readers" adds none; R1's variable is the MUSAN train slice alone, still part of the training negative pool (T25).
- **Choosing between runs.** A run whose dev base curve has a point that passes the operating-point rule beats a run without one (the fallback point has no FA/h limit). Between two runs that both pass, the higher dev base recall at the operating point wins; on a tie, the earlier run stays. A run's change is kept only if the run beats the best run so far. The choice and its dev numbers are written in the run's task before the next run starts. Dated note (2026-12-05, W1; runs touched: R1 and R2): when the next run follows in the same runtime, the operator writes the choice and its dev numbers in its log before the next run starts, and the task copies them after the delete.

## v2 order and dependencies

```
T19 freeze (done) ─> T20 metrics ─> T21 dev/test negatives ─> T22 cache + dev-only ─> T23 bench + manifest
  ─> T24 smoke, then R0 = test #1 ─> T25 smoke, then R1, then R2 (dev only)      [block 1: approved, D4]
  ─> the owner, with the dev numbers of R0–R2                                    [block 2: D4]
  ─> T26 smoke, then R3 (dev only; only with D3 + O1) ─> T27 final = test #2 ─> T28 docs + leak checks
T29 clean feature chain: step 1 (local) any time; step 2 (CPU runtime) after R0's work.tar is on the Drive and before T27 (the owner approved its CPU runtime on 2026-12-04);
  if it passes, T27 runs its official pass on the clean files (T27, step 1b)
```

| Step | Tasks | Can run in parallel |
|---|---|---|
| 1 | T20, T21, T22, T23 | no (all edit `ww.py`; T22 and T23 also edit `colab/run_all.sh`) |
| 2 | T24 | no (needs T20–T23 on `origin/main` with green CI) |
| 3 | T25 | no (R2 mines with the head that won between R0 and R1) |
| 4 | T26 (only with D3, O1 and block 2), then T27 (block 2) | no |
| 5 | T28 | no |
| any time | T29, step 1 | yes (it adds two new files and edits no file that T20–T28 edit) |
| after R0, before T27 | T29, step 2 | yes, on its own CPU runtime (approved 2026-12-04) |

**Smokes.** One `WW_SMALL=1` run before each new code path reaches a full run: in T24 (the code of T20–T23), in T25 (R1, R2 and the cache restore) and in T26 (cloning). Each runs the final evaluation path on its fixture, never on the test (protocol). Each is about 0.3 h ‡ (T06's smoke took 15.7 min †, but on none of the v2 paths), except T24's S2, about 0.7–0.8 h ‡, because it also restores the downloaded data from the Drive (T24). Each smoke checks that it touched its new paths; a smoke that skips them counts as failed. `WW_TEST_CACHE` (T22) needs R0's test cache, which no smoke makes, so it first runs in T27, and so does `WW_HEAD`, which only T27 uses; T22's stub tests cover both, and their two hash checks (T22) run first in T27, before it scores anything; the `WW_CACHE` check runs from T25's smoke on.

**Not run.** At this commit no v2 code exists and no v2 path has run: every v2 number below is a plan, and every v2 path stays `not run` until its task records the run.

| Id | Title | Gate | Depends on | Local | Colab T4 |
|---|---|---|---|---|---|
| D2 | Word for v2: keep `jabuti` | DONO | — | — | — |
| D3 | Voice cloning (T26) and Common Voice in the FA sets | DONO | — | — | — |
| D4 | Colab spend in two blocks | DONO | — | — | — |
| O1 | Owner action: Common Voice access | DONO | — | — | — |
| O2 | Owner action: own voice, outside every repo | DONO | — | — | — |
| T19 | Freeze the v2 targets and protocol | none | — | 2 h | — |
| T20 | Intervals and per-voice recall in `report.json` | none | T19 | 3 h | — |
| T21 | Dev and test negative streams | none | T20 | 5 h | — |
| T22 | `work/` caches, dev-only runs, smoke fixture, chosen head | none | T21 | 4 h | — |
| T23 | `ww.py bench` and `out/wake.json` | none | T22 | 3 h | — |
| T24 | R0: v1 recipe under the v2 protocol, test #1 | GPU | T20–T23 | 1 h + 3.5 h prep ‡ (F-02, F-03, F-T25a, P-01) | 8.23 h of T4 [run] (S1 1.52 h; S2 0.63 h; S3 and R0 in one runtime, 6.08 h from boot), + about 2.23 h of CPU runtime counted apart (block D, from boot; 2.07 h from found) (T24) |
| T25 | R1 more negatives, then R2 hard-negative mining | GPU | T24 | 3 h | 1.01 h of T4 [run] (the smoke, R1 and R2 in one runtime, from boot; 0.71 h from found; the estimate was ≈ 1.2 h ‡) (T25) |
| T26 | R3: more timbres by voice cloning | GPU, DONO | T25, D3, O1, D4 block 2 | 4 h | `0.48 h` smoke `[run]` (`28m 44s`; stopped at smoke `3.175 s/clip > 3.0`, R3 skipped; shared the `3.43 h` T26+T27 T4 runtime) |
| T27 | Final: best dev recipe, test #2, export, bench | GPU, DONO | T25, T26 (done or skipped), D4 block 2 | 1.5 h ‡ | `1.97 h` run (`1h 58m 25s`), within **`3.43 h` total T4** from boot to unmount for T26 smoke + T27 + step 3 export + 2nd bench + Drive sync (`12.67 h` v2 T4 total) |
| T28 | RESULTS, README, claims audit, leak checks | none | T27 | 3.5 h ‡ | done (`2026-12-14`, `372 passed`, `0` binary/leak hits) |
| T29 | Clean feature chain: build, check, and use in T27 | DONO | step 1: none; step 2: T24 | 6 h ‡ | 0 h of T4; 3.04 h of CPU runtime from boot [run] (2.22 h from found) in step 2 + 0.352 h from boot [run] in step 4 = 3.39 h of CPU runtime, counted apart (T29, final Fail) |

- Colab is a T4 GPU runtime, the type every v1 run used. Its bottleneck is the CPU: `feats` took 2h00m42s in T07.
- † = derived from a rate that v1 measured; each task shows how. ‡ = an assumption: a Colab one is replaced by the task's first smoke or run that measures it; the local hours are all the planner's assumptions (‡).
- Totals: local ≈ 33.5 h ‡ (30 h plus 3.5 h of T24 prep ‡; +6 h ‡ for T29, which had 3 h ‡ before the dated note of 2026-12-04; T27 and T28 gained 0.5 h ‡ each for the clean chain). Colab ≈ 23.3–24.6 h of T4 = T24 8.9–10.2 (S1's 1.52 h and S2's 0.63 h [run] included, after F-04, T24) + T25 5.8 + T26 6.0 + T27 2.6 (its 2.1 h plus 0.5 h ‡ of test clones, if R3 won); ≈ 16.8–18.1 h without T26 (8.9–10.2 + 5.8 + 2.1); +0.1 h ‡ for T27's gate if T29 passed (block 2). T29's own ≈ 1.2–1.6 h ‡ is a CPU runtime, counted apart as block D's is, and it is not in the T4 totals. T24 also uses ≈ 2.2–2.6 h ‡ of CPU runtime (block D), counted apart from the T4 hours. Block 1 (T24 + T25) ≈ 14.7–16.0 h ‡ against the 16 h approved in D4 (dated note of 2026-12-04; ≈ 13 h before it), with R1's 4 h ‡ provisional: T25 re-estimates it before R1 (step 3), and over the approved hours R1 waits for the owner. Before F-01 the ‡ parts added up to ≈ 14.2 h (T24 1.2, T25 5.8, T26 6.0, T27 1.2), and the "every ‡ doubles" estimate of about 35 h came from that sum; it was not redone for the new T24 rows (not run). The Common Voice supplementary streams (T26) are not in these totals: they cost about 3 min † per dev stream hour and 6 min † per test stream hour (T24's rates), and T26 sets their hours. Dated note (2026-12-05, after R0): T24 used 8.23 h of T4 [run] and block D about 2.23 h of CPU runtime from boot [run]. T25 is re-estimated at ≈ 1.2 h ‡ (T25), T27 at ≈ 2.2 h (its `Model` pass is 1.35 h, from R0's 4,849 s on the same 28.09 h [run]), and T29's CPU runtime at ≈ 1.6–2.0 h ‡ from boot (T29). Colab ≈ 18.1 h of T4 with T26 (8.23 + 1.2 + 6.0 + 2.7) and ≈ 11.6 h without it (8.23 + 1.2 + 2.2), +0.1 h ‡ for T27's gate if T29 passed. Block 1 ≈ 9.4 h ‡ of 16 h. Dated note (2026-12-05, after T25): T25 used 1.01 h of T4 [run], so block 1 used 9.24 h of its 16 h, and Colab ≈ 17.9 h of T4 with T26 (8.23 + 1.01 + 6.0 + 2.7) and ≈ 11.4 h without it (8.23 + 1.01 + 2.2), +0.1 h ‡ for T27's gate if T29 passed. **Dated note (2026-12-14, after T26 smoke & T27):** T26 smoke + T27 final + step 3 export + 2nd bench + Drive sync ran in one `3.43 h` T4 runtime (`09:15:51Z → 12:41:30Z`), so block 2 used **`3.43 h`** and total v2 Colab T4 spend was **`12.67 h`** (`8.23 + 1.01 + 3.43`), plus `5.62 h` of CPU runtime counted apart (block D `2.23 h` + T29 step 2 `3.04 h` + T29 step 4 `0.352 h`).
- Local hours count the runner's work only, not the wait for Colab or reviews.

---

## D2. Word for v2: keep `jabuti` (recommended option applied)

- **Goal:** fix the word before any v2 run.
- **Options:**
  1. Keep `jabuti`.
  2. Train a new word.
- **Recommendation (planner, 2026-12-01):** option 1. v1 is the baseline, and v2 changes one variable at a time.
- **Decision:** option 1, the planner's recommendation, applied under the owner's authorization of 2026-11-29 to apply the recommended option. The owner's words: "o que preciso decidir? só faz o recomendado aí". The owner did not pick an option.
- **Gate:** DONO. The recommended option is applied under the owner's authorization.

## D3. Voice cloning (T26) and Common Voice in the FA sets (recommended option applied; O1 done and block 2 approved on 2026-12-14)

- **Goal:** decide whether v2 adds timbres by voice cloning, and Common Voice speakers to the FA sets.
- **Why:** the spread of recall per voice is v1's main weakness. On the first word it went from 13.3% to 95.0% (`RESULTS.md:70-74`).
- **Facts** (the planner's web read of 2026-12-01; not read again for this commit):
  - Chatterbox Multilingual: code and weights under MIT, Portuguese supported, cloning from one reference clip. Its GitHub README (August 2026) says it is "retired research and is no longer maintained". Every output carries a Perth watermark.
  - Common Voice Portuguese, release 27.0: CC0, 188.84 validated hours, 3,860 speakers. The download needs an account and the terms accepted in a browser (O1). The terms ban re-hosting the data and ban trying to identify speakers.
- **Options:**
  1. Yes, only after a smoke.
  2. No.
- **Recommendation (planner, 2026-12-01):** option 1. T26 runs only after its `WW_SMALL` smoke works, with Chatterbox Multilingual on Common Voice pt references, with speakers split across train, dev and test. If the smoke fails, the cloning is skipped (about −6.2 h ‡ of Colab: R3's 5.7 h ‡ and T27's 0.5 h ‡ of test clones; the smoke's 0.3 h ‡ is already spent), and the reason is written in T26.
- **Decision:** option 1, the planner's recommendation, applied under the owner's authorization of 2026-11-29 to apply the recommended option ("o que preciso decidir? só faz o recomendado aí"). The owner did not pick an option.
- **Still open:** everything from Common Voice needs O1 first (an account that only the owner can make), and T26 is in block 2, which goes back to the owner (D4). **Dated note (2026-12-14):** both resolved — O1 is done (`data-cv26-ptbr.tar.gz`, `cmruxo9ew00d3md07veethj6k`, 202 speakers) and block 2 is approved (D4).
- **Risks:** an unmaintained model can stop installing; the watermark is in every clone; no reference clip, clone or speaker id may enter the repo or leave the run's `$WW_SAVE`.
- **Gate:** DONO. The recommended option is applied under the owner's authorization.

## D4. Colab spend in two blocks (block 1 approved; block 2 goes back to the owner)

- **Goal:** cap the Colab spend of v2: about 21 h of T4, or about 14.7 h without T26 (the totals above).
- **Recommendation (planner, 2026-12-01):** approve in two blocks.
  - Block 1: T24 and T25, which are R0, R1 and R2 with their smokes. About 13 h.
  - Block 2: T26 and T27, decided later from the dev numbers of R0–R2.
  - This stops the spend if R0 already shows that the protocol costs too much.
- **Decision (2026-12-01):** to the question "Começo a wake word v2 agora?", the owner answered "Sim, local + Colab bloco 1". The local tasks and block 1 (≈ 13 h of T4) are approved.
- **Dated note (2026-12-04):** block 1 (T24 + T25) may use up to 16 h of T4. The owner's own decision, in the owner's words: "16h sim". It replaces the ≈ 13 h above.
- **Block 2** (T26 and T27, the final run) goes back to the owner before it runs, with the dev numbers of R0–R2. T29's CPU runtime (≈ 1.2–1.6 h ‡, at most 2 h) is in neither block, so it also needs the owner's approval. That approval was given on 2026-12-04 (T29's dated note). Dated note (2026-12-05): the owner raised it to 3 h for step 2, in the owner's words "ready 3h" (T29's dated note). Dated note (2026-12-05): the owner approved T29's step 4 (≈ 0.4–1.0 h of CPU runtime), in the owner's words "passo 4 sim" (T29's step 4). **Dated note (2026-12-14):** on `2026-12-14`, the owner approved block 2 (`T26` R3 + `T27` final, ≈ 8.2 h of T4; owner's words: "ok, vamos opcao recomendada" and "sim, só segue fazendo o recomendado"). Block 2 finished in **`3.43 h` of T4** (T26 smoke `0.48 h` + T27 final `1.97 h` + export/bench/Drive in one runtime; R3 skipped under D3 fallback). Total v2 T4 spend: **`12.67 h`** (`9.24 + 3.43`), plus `5.62 h` of CPU runtime counted apart (block D + T29).
- **Gate:** DONO (block 1 decided, and done after T25 at 9.24 h of its 16 h; block 2 approved on 2026-12-14 and done at `3.43 h`, with R0 as the best dev recipe of R0–R2: T25's record).

## O1 and O2. Owner actions (O1 done 2026-12-14; O2 not run)

The text is ready to send as it is.

- **O1. Common Voice access** (done 2026-12-14). Common Voice 27.0 Portuguese returned `403`/`404` on the public Mozilla Data Collective API and release 28.0 is not yet published. Instead, on `2026-12-14`, the owner downloaded the active CC0-1.0 Brazilian Portuguese release (`Common Voice Scripted Speech 26.0 - Brazilian Portuguese`, dataset id `cmruxo9ew00d3md07veethj6k`, `128,110,866 B`, sha256 `4665cae7b4b48349b39d2ee4b403ad774022e2437ca27f492833fade994495cd`) via Colab secret `MDC_API_KEY` into `MyDrive/ww-v2/data/data-cv26-ptbr.tar.gz`. Aggregate audit (`cv26_stats.txt` on the T29 step 4 runtime, `2026-12-14`): `5,051` `.mp3` clips (`133,502,189 B` uncompressed, mean `26,430.8 B`/clip) across `pt-BR/train.tsv` (`3,762` rows, `36` speakers), `pt-BR/dev.tsv` (`862` rows, `42` speakers) and `pt-BR/test.tsv` (`427` rows, `124` speakers); union of `202` distinct speakers with zero overlap (`train&dev=0`, `train&test=0`, `dev&test=0`), and no `clip_durations.tsv`.
  > To use Common Voice Portuguese (references for voice cloning, and more voices in the false-alarm sets): 1) create an account at mozilladatacollective.com; 2) open the Common Voice Portuguese dataset and accept its terms in the browser; 3) create an API key and save it as a Colab secret named `MDC_API_KEY`. Do not paste the key in a chat. The limit is 7 downloads per day.
- **O2. Own voice, outside every repo.** Pending (`not run`; on `2026-12-14` the owner chose to follow the recommended option and proceed without own-voice recordings).
  > Record on your phone, into a folder outside any repo, one file per attempt, each file named by its letter and number (`a01` to `a20`, and so on; `d` and `e` for the talk): (a) "Jabuti" once per file, 20 files close to the phone, in silence; (b) 20 such files with the TV or music on; (c) 20 such files from 2–3 m away; (d) one file of 2 min of normal talk without the word; (e) if you can, one file of 30 min of TV or talk at home without the word. Then run `python ww.py real <folder>` on Colab, or pass the folder on for that run. Only the counts go into the docs, never the audio.

---

## T19. Freeze the v2 targets and protocol (done)

- **Goal:** the v2 targets, protocol, decisions and tasks are in git before any v2 run, so no number can move them.
- **Files:** `docs/PLAN.md` only: this part, and one dated note at the end of the v1 **Out of scope** line about recall and false alarms.
- **Acceptance:**
  - [x] The target table, the protocol (dev and test sources, hours, licences and speakers; the operating-point rule; "the test runs twice"), D2–D4, O1–O2 and T20–T29 are in this part.
  - [x] No earlier commit records a v2 run: v2 had not started at `480d65c`.
  - [x] Whoever pushes has pushed it, and CI is green on the pushed SHA. (2026-12-02: the reviewer approved `5fb2577` after three correction rounds, and whoever pushes pushed it that day; `tests.yml` run `46788097665` concluded `success` on that SHA.)
- **Report (run by the planner on the local development VM, Python 3.12.3, pytest 9.2.0; first on 2026-12-01, then on 2026-12-02 after each of three review rounds, on the corrected text, whose SHA cannot be cited here because this line is inside it):** `.venv/bin/python -m pytest -q` → `42 passed in 4.83s` (2026-12-02, after the third round). Checks 1–4 of T12, as T18's c7 counts them (the tree with this part, `480d65c`, and the lines this part adds), gave the same values every time: `0 0 0`, `6 6 0`, `2 2 0` and `27 27 0`. Check 5 is the reviewer's, with its list outside git; it was not run here.
- **Test command:** `.venv/bin/python -m pytest -q`, then checks 1–4 as T18's c7 runs them, against `480d65c`.
- **Gate:** none. Whoever pushes decides when (AGENTS.md).
- **Depends on:** —

## T20. Intervals and per-voice recall in `report.json`

- **Goal:** every v2 number carries its uncertainty, and recall is visible per voice.
- **Files:**
  - `ww.py`: `synth_all` (`:193-222`), `build_stream` (`:456-482`), `score_stream` (`:565-585`), `cmd_eval` (`:677-707`);
  - `tests/test_scoring.py`.
- **Behavior:**
  - `synth_all` gives each of the k speakers of a split `n // k` or `n // k + 1` clips (the first `n % k` in list order get one more), with no cut of a joint list; with `gen --part i/n`, each part makes its own speakers' full shares. The test positives are then 120 for each of the five voices (600 ÷ 5). The share rule is a pure function, so the light CI can test it.
  - `fa_ci(alarms, hours)`: the exact Poisson 95% interval per hour (`scipy.stats.chi2`; scipy is already in `requirements-dev.txt` and on Colab).
  - `wilson(hits, n)`: the Wilson 95% interval.
  - `build_stream` keeps the speaker of each inserted clip (`load_clips` already returns it, `ww.py:239-248`), so each event is `(kind, start, end, voice)`.
  - `score_stream` adds `fa_per_h_lo`, `fa_per_h_hi`, `recall_lo`, `recall_hi`, `recall_by_voice` (`{voice: {n, hits, recall, lo, hi}}`) and `worst_voice`.
  - `report.json` adds `recall_at_fa`: for dev and for the test curves, the best point with FA/h ≤ 0.5 and the best with FA/h ≤ 1.0. The DET curve stays `val_curves` and `test_curves_batch`, which already hold every point.
- **Acceptance:**
  - [x] `fa_ci(11, 7.83)` rounds to `(0.70, 2.51)`, and `fa_ci(0, 24)` to `(0.0, 0.15)` (the values of "Why 24 h").
  - [x] `wilson(505, 600)` rounds to `(0.8103, 0.8687)` (v1's 84.2%). Reference: `scipy.stats.binomtest(505, 600).proportion_ci(method="wilson")` gives 0.810295 and 0.868691 (planner, 2026-12-02, local development VM, Python 3.12.3, scipy 1.18.1; the closed form with z = 1.959964 gives the same).
  - [x] The share rule gives 120 to each of the five test voices for n = 600, also when the parts `0/3`, `1/3` and `2/3` are joined, and 134, 133 and 133 for n = 400 over the three dev voices.
  - [x] On a synthetic score series with two voices, `recall_by_voice` gives each voice its own hits, and `worst_voice` names the lower one.
  - [x] On a fixed synthetic curve, `recall_at_fa` picks the highest recall at FA/h ≤ 0.5 and at ≤ 1.0.
  - [x] The existing scoring tests pass, changed only where an event gains its voice.
  - [x] `.venv/bin/python -m pytest -q` is green, and CI is green after the push. (2026-12-02: the reviewer approved `817948d` after three correction rounds, and whoever pushes pushed it that day; `tests.yml` run `46797801797` concluded `success` on that SHA.)
- **Not in scope:** new data; the per-source counts (T21).
- **Test command:** `.venv/bin/python -m pytest -q tests/test_scoring.py`
- **Gate:** none
- **Depends on:** T19

## T21. Dev and test negative streams

- **Goal:** dev ≥ 12 and test ≥ 24 listening hours of held-out Portuguese negatives, disjoint from training by speaker, built in shards that fit the runtime.
- **Files:**
  - `ww.py`: `cmd_data` (`:136-161`), `speech_files` (`:164-178`), `_windows_job` and `parallel_windows` (`:376-406`), `cmd_feats` (`:409-452`), `build_stream`, `stream_embeddings` (`:493-510`), `model_scores_par` (`:541-548`), `streams` (`:591-605`), `score_stream`, `cmd_eval`;
  - `export_tflite.py`: `sample` reads `work/stream_test.npz` (`:181-183`);
  - `tests/test_negatives.py` (new);
  - `THIRD_PARTY.md`: a MUSAN row.
- **Behavior:**
  - `data` also keeps each split's `transcripts.txt` from the MLS archive (today the filter keeps only `.opus`, `ww.py:152-153`). It downloads MUSAN (OpenSLR resource 17) and keeps only the music and the noise.
  - The held-out readers and the MUSAN slices follow the protocol's rules (seeds 1201 and 1202; the floors of 12.0 and 24.0 base negative hours). `data` computes them from the file durations, writes `work/split.json` (reader ids, hours and speaker count per source, and the count of the training readers' MLS files) and checks the floors before `gen`. `speech_files("train")` takes its 9000 files only from the training readers.
  - `feats` logs the MLS part of the training speech pass apart, so R0 measures it (T25, step 3). Today `feats.log` has one time for FLEURS train, MLS and LibriSpeech together (`speech_files`, `ww.py:164-178`; `cmd_feats`, `ww.py:419-424`). Each job times each of its files, and `feats` logs, per source (FLEURS train, MLS, LibriSpeech), the file count and the source's part of the pass's wall time: the wall time × the source's share of the summed file seconds, since the jobs of different sources run at the same time. `feat_speech.npy` does not change.
  - Dev = all of MLS dev + the dev readers + the MUSAN dev slice, with no FLEURS dev audio (protocol). Test = FLEURS test + MLS test + the test readers + the MUSAN test slice. v1's cap of 300 MLS dev files (`ww.py:175`) goes.
  - A FLEURS or MLS file whose transcript contains the word is dropped from every set.
  - Each stream is built as one sequence and stored as shards of ≤ 8.5 h (`work/stream_<split>_<generation>_<i>.npz`, published by the manifest `work/stream_<split>.json`, which is written last), and it is scored as one stream:
    - grids: shards are storage only, and both passes run the jobs of the whole pass, in whole-stream samples. The embedding pass skips the stream's first 160 samples once (`phase`), then cuts 120 s chunks, each read with the 4 s before it (`stream_embeddings`, `ww.py:493-510`); the `Model` pass cuts 1,800 s jobs from sample 0, each read with the 12 s before it (`model_scores_par`, `ww.py:541-548`). A job reads its span from the shards that hold it, in time order, keeping from the shard before only what a pending job still needs, and it keeps the frames or blocks that the whole pass keeps from it. So each score comes from the same job and the same audio as in the whole pass; no shard stores a prefix, and events keep their whole-stream times;
    - continuity: the score series of the shards are joined in time order, and `triggers()` and `score_stream()` run once on the joined series, so a patience run and the 1 s refractory period carry across a boundary.
  - `export_tflite.py sample` reads shard 0 (of the test, or of the fixture in a smoke, T22).
  - The stream records which source each stretch of audio came from. `score_stream` adds `fa_by_source` (`{source: {alarms, listen_h, fa_per_h, lo, hi}}`), with the TTS sentences as their own source.
  - `report.json` adds, per split, the listening hours and the speaker count of each source (MLS by reader id; `null` for a source without speaker ids), and `shards_sha256`, the sha256 of each base shard file (protocol; the fixture's too, in a smoke). No reader id goes into `report.json`.
  - MUSAN music: the licence of each file is read from the archive's own licence notes, and only files under CC0, public domain, CC BY or CC BY-SA are kept. If the per-file licence cannot be read, the music is dropped and only the noise is used. The rule and the count kept go into the MUSAN row of `THIRD_PARTY.md`.
  - With `--small`, the new paths still run, only smaller, so the smoke touches them: `data` also downloads MLS and MUSAN (today `--small` skips MLS, `ww.py:152`); FLEURS test, MLS dev, MLS test and each MUSAN slice are capped at 0.1 h, and each held-out reader gives at most 0.1 h, each cap in whole files (sorted order, while the total stays ≤ 0.1 h), so a capped part can hold less than 0.1 h; the floors are 0.4 h for dev and 0.8 h for test, and the shard size is 0.1 h. The readers fill the floors by the protocol's rule, so dev takes at least 2 readers and test at least 5, more when the capped parts fall short, and the small dev stream has at least 2 shards. The 40-file cap of small mode (`ww.py:176-177`) then applies to the training files only. The small test readers are chosen but built into no stream: the smoke builds its fixture instead (T22).
- **Acceptance** (tests on tiny synthetic files, with no download):
  - [x] No MLS reader is in two of train, dev and test, the split is the same on every call, and `split.json` has the count of the training readers' MLS files.
  - [x] The floor rule, on a synthetic tree with fake durations: readers go to dev until its base negative hours, counted after the word and licence filters, reach 12.0, then to test until 24.0, at most 4.0 h each; with the music dropped, the same floors are met by the readers that follow; if the readers run out, `data` stops with BLOQUEIO before any `gen` call.
  - [x] An MLS or FLEURS file whose transcript has the word is in no negative set, and no FLEURS dev file is in any stream or training list.
  - [x] A positive or hard-negative clip of 8 s or more stops the stream build with its name (the premise of the floors, protocol).
  - [x] No shard is longer than 8.5 h (0.1 h in small mode).
  - [x] Boundary cases, on synthetic score series cut into shards, each with the same triggers, alarms and listening hours as the whole series: two blocks above the threshold with patience 2, one on each side of a boundary (one trigger, which separate scoring of the shards would miss); a trigger in the last second of a shard and a block above the threshold in the first second of the next (no second trigger: the refractory second carries over); a patience-4 run that ends one block after a boundary.
  - [x] Equality with the whole pass: with a fake embedder and a fake `Model` whose outputs depend on where their job starts, a synthetic stream of more than 1,800 s cut into 360 s shards (small mode) gives the same embeddings, `Model` scores and times, frame for frame and block for block, as `stream_embeddings` and `model_scores_par` on the joined audio. The compared frames and blocks include those next to each internal job start (every 120 s chunk start, and the `Model` job start at 1,800 s) and to each shard boundary, so a pass that cut a job anywhere else, or restarted at a shard, fails.
  - [x] `fa_by_source` sums to the total alarms and listening hours.
  - [x] On synthetic file seconds, sources and a wall time, the per-source split of the speech pass gives each source's file count and part, and the parts add up to the wall time.
  - [x] In small mode, on a synthetic tree whose file durations leave every capped part under 0.1 h, dev reaches ≥ 0.4 h and test ≥ 0.8 h of base negative hours by taking more than 2 and more than 5 readers, and the dev stream has at least 2 shards.
  - [x] `export_tflite.py sample` still finds shard 0 of its stream (the export tests are green).
  - [x] `THIRD_PARTY.md` has the MUSAN row, with the music rule above or "music dropped".
  - [x] `.venv/bin/python -m pytest -q` is green, and CI is green after the push. (2026-12-02: the reviewer approved `4298207` after three correction rounds by the implementer and three more corrected by the planner; the local series was rewritten twice before the push, only to change the wording of test comments in earlier patches, with the final tree unchanged; whoever pushes pushed it that day, and `tests.yml` run `46914808295` concluded `success` on that SHA.)
  - At run time (T24), not here: the listening hours reach the targets, and the speaker counts are written. If they fall short: BLOQUEIO. The target is not lowered.
- **Not in scope:** Common Voice (T26, after O1); DiPCo; the MUSAN train slice in training (T25).
- **Test command:** `.venv/bin/python -m pytest -q tests/test_negatives.py tests/test_scoring.py tests/test_export.py`
- **Gate:** none
- **Depends on:** T20

## T22. `work/` caches, dev-only runs, smoke fixture, chosen head

- **Goal:** R1–R3 reuse what earlier runs built only where its recipe still holds; no smoke and no dev-only run sees the test; T27 scores the chosen head on R0's test set.
- **Files:**
  - `colab/run_all.sh`;
  - `ww.py`: `__main__` (`:747-768`), `cmd_gen`, `cmd_eval`, and a provenance record next to `check_stamp` (`:726-744`);
  - `export_tflite.py`: `sample` (fixture shard 0 in a smoke);
  - `tests/test_run_all.py` and `tests/test_cache.py` (new);
  - `tests/test_negatives.py`: the helper of its `cmd_eval` tests writes the `head.pt` and the ONNX that `eval` now hashes, and those tests call `cmd_eval(False)`, the full path, because `True` now means the smoke;
  - `README.md`: the run bullets (`:44-47`) and the `sample` bullet.
- **Behavior:**
  - **Caches.** With `WW_SAVE` set, `work/` is packed after `feats` and again right after `eval` (the closing pack, below) into `$WW_SAVE/work.tar`, with its sha256 next to it, so every run keeps its own cache and never overwrites the one it restored: `WW_SAVE` equal to the folder of `WW_CACHE`, `WW_TEST_CACHE` or `WW_HEAD`, by the same path or through a link, ends the run in `FAILED` before anything is written; so does a run folder that is one of those three folders or inside one, or that is `WW_SAVE` itself. The `FAILED` line, with the reason, goes to stderr in every one of these refusals, and also to the stage file unless the run folder is protected (the stage file and record of a protected folder are not this run's). This check is the first thing after the `cd`, before any write or removal. `WW_SAVE` holds only what the script registered as written by this run: the log of each stage that started, the `out/` files of each stage that ended well (train: `head.pt`, `val_pick.json` and the ONNX; eval: `report.json`; bench: `wake.json` and `bench.json`, T23; sample: `check.wav`), the stage file and the record, whatever the dates of the files; a file left in `out/` by an earlier run is never published. The folder is new for each run, as the run tasks below already say (`r0-<UTC date>`, `smoke-<UTC date>`): a `WW_SAVE` that already holds the output of an earlier publication (`stage.txt`, `run_info.txt`, `work.tar` or `test.tar`), or that exists and is not a folder the run can read, write and enter (a file, a link to nothing), ends the run in `FAILED` before anything is written. A user file in it changes only if this run writes a file of the same name there: it is replaced (a log, `report.json`, `val_pick.json`, `head.pt`, `<name>.onnx`, `wake.json`, `bench.json`, `check.wav`, a base `models/*.onnx`, `work.tar.sha256`, `test.tar.sha256`; a link of yours with such a name stays a link and the file it points to is overwritten; a link to nothing stays as it is, and that file is not published, except `work.tar.sha256` and `test.tar.sha256`, which the script creates through the link), and a user `work.tar.tmp` or `test.tar.tmp` is overwritten by the pack, then renamed to the tar or removed. A name this run did not write stays as it is (after an `eval` failure, a user `report.json` stays next to the new `head.pt`), and so does every other name, such as `gen007.log` or `notes.tmp`. (Corrected in T22 round 4, 2026-12-03, by the planner, recommended and applied under the owner's authorization: the round-3 text said that the script never removes anything from the folder and that every user file stays, but `save()` replaces a user file with a published name and the pack overwrites a user `.tmp`.) (Changed in T22 round 3, 2026-12-02, by the implementer, not by the owner: the first rule removed at the start the names the script writes, one by one, and each review round found one more name that escaped that guess or collided with a user file; refusing the reuse replaces the guess.) (Updated in T23, 2026-12-03, by the implementer, from the final review notes of T22: the list of replaced names now has `val_pick.json`, `check.wav` and `test.tar.sha256`, and the text says that a link of yours with such a name stays a link and the file it points to is overwritten, because `cp -f` writes through a link; the review of T23 added that a link to nothing stays as it is and that file is not published, because `cp` does not write through it and `save()` hides the error.) (Extended in T23, 2026-12-03, by the implementer: a probe of that sentence found two names where it was false, `work.tar.sha256` and `test.tar.sha256`. The script writes them with `sha256sum ... > file`, and the shell creates the file that a link to nothing points to, so the sentence now names them as the exception. The script is unchanged.) A `tar` that fails after writing some bytes removes its `.tmp`. The script also keeps what it says on stderr (the refusal reason, the tar or `ww.py cache` error) in `run_all.log`, and publishes it with the other logs, so the diagnostics of a run started with `nohup ... > run.log` survive the runtime; the ONNX name it reads from the word JSON must be text of `a-z`, `0-9`, `_` and `-`, as `load_word` requires. The official test artifacts (protocol) never go into `work.tar`: a run without `WW_DEV_ONLY` and without `WW_SMALL` packs them apart into `$WW_SAVE/test.tar`, with its sha256.
    - The closing pack runs right after `eval`, before `sample`, so a failed `sample` still leaves the streams in the cache.
    - A base stream goes into its tar as its manifest `work/stream_<split>.json` and exactly the shard files the manifest lists (`stream_<split>_<generation>_<i>.npz`); the glob of the shards does not cover the manifest, so it is named here. Unreferenced generations, `.emb.npz` files and publication temporaries go into neither tar. The single-file v1 cache (`stream_<split>.npz`) goes in only when it is the only published cache of its split. The official test artifacts of the protocol include the test manifest `stream_test.json` and the v1 file `stream_test.npz`, not only `stream_test_*.npz`; one predicate (`is_test_artifact` in `ww.py`) serves the packing, the member check of the restore and the provenance drop. A manifest publishes only shards of its own split (`stream_<split>_<generation>_<i>.npz`, or the numbered `stream_<split>_<i>.npz` of the round before), so a dev manifest that lists a test shard publishes nothing.
    - The v1 file and the manifest are two cases, and both stay as regression tests (`test_cache_v1_de_arquivo_unico_vale_so_quando_e_o_unico_publicado`, `test_cache_v1_de_arquivo_unico_vai_para_o_tar_certo`): a v1 file alone is packed, and beside a published manifest it is left out. A v1 file cannot be checked by hash: `shards_sha256` lists an empty object for it, and a split with an empty list counts as a split the report does not list. `WW_CACHE` and `WW_TEST_CACHE` therefore refuse a v1 cache for a split the run needs, before anything is unpacked (R0 is a v2 run, T24); a v1 cache already in place in `work/` still runs through `eval`.
  - `WW_CACHE=<save folder of an earlier run>`: at the start, before `data`, the members of its `work.tar` are read first, by type and by name; if a member is an official test artifact, or anything but a regular file with a flat name (a link, a `..` or absolute path, a folder), the run ends in `FAILED` before anything is extracted, in every mode. Then the content of the tar is checked against the `report.json` of the same folder, still inside the tar: for every split the run needs (`val`, plus `fixture` in the smoke) the report must list the shards, and the tar must hold the manifest and exactly those shards, in the report's order, each with the listed sha256, and no other base file of that split (a shard of another generation, an `.emb.npz`, the v1 file beside a manifest). A tar missing a shard, a manifest in another order or a report with no `val` list ends the run in `FAILED` before `data`, even when `work/` already has the shard. `WW_TEST_CACHE=<R0's save folder>`: its `test.tar` is checked the same way for `test` and unpacked too; with `WW_DEV_ONLY=1` or `WW_SMALL=1`, the run ends in `FAILED` before any unpack instead. Both tars are checked (members, content, sha256) before the first one is unpacked, so a refused run leaves `work/` as it was. The same comparison runs again on `work/` right before `eval`, because `data`, `drop` and `gen` run in between. `run_info.txt` gets `cache: none` or `cache: restored <sha256>`, and `test_cache: none` or `test_cache: restored <sha256>`.
  - **Provenance.** Each stage that writes a file in `work/` records in `work/provenance.json` the values the file was built from (table below) and its sha256. After the unpack, a file whose record differs from this run's values, a file with no record, and every file built from a dropped file are deleted before `gen`, and `run_info.txt` gets `cache_drop: <names>` (empty when nothing is dropped). `gen` and `feats` already skip the files that exist (`ww.py:283-285` and `:417`), so they rebuild only what was dropped. This replaces a hand-written drop list. The test cache is checked by its sha256, which must be R0's, not by these records. A restored v1 file (`stream_<split>.npz`) has no row in this table, so it has no record and `drop` would delete it: the gate refuses a v1 dev cache before the unpack (above), instead of letting `drop` remove it and `eval` score another stream.

    | Files in `work/` | Built from (a change drops them) |
    |---|---|
    | all | the word and `--small` (`stamp.json`, as today) |
    | `clips_<kind>_<split>*.npz` | the split's voice list and clip count |
    | `feat_speech.npy` | the training reader list and `WW_MLS_TRAIN_FILES` |
    | `feat_pos.npy`, `feat_neg.npy` | their clip files, `WW_END_JITTER`, and the training reader list (the backgrounds; T25 keeps them on R0's list) |
    | `feat_sent.npy` | its clip file |
    | `feat_musan.npy` | the MUSAN split and `WW_MUSAN_TRAIN` |
    | `feat_mined.npy` | the sha256 of `WW_MINE_HEAD` and the feature files it scored, each recorded with its sha256: one that is missing or has another sha256 drops it |
    | `stream_val_*` (dev base) and `stream_fixture_*` | the dev sources and the dev TTS clip files `clips_<kind>_val.npz`, never a `_clone` file; no v2 run changes them, so R1–R3 and T27 reuse R0's (protocol) |
    | `stream_<split>_extra_*` | the split's clone clip files `clips_<kind>_<split>_clone*.npz` and its Common Voice clips (T26) |
  - **Dev-only.** `WW_DEV_ONLY=1` passes `--dev-only` to every `ww.py` call: `gen` makes no test clip, `eval` builds and reads no test stream and writes no test key in `report.json`, `sample` is skipped, and `bench` reads dev shard 0. With `WW_SMALL=1` as well, small mode decides what takes the test's place: `sample` runs and, like `bench`, reads fixture shard 0, and `eval` runs the fixture path (below). `run_info.txt` records `WW_DEV_ONLY`.
  - **Smoke fixture.** With `--small`, a fixture takes the test's place: a stream built like the dev base stream, from the same dev sources and dev clips, with its own seed (17) and files (`work/stream_fixture_<i>.npz`). `gen` makes no test clip; `eval` runs the whole final path on the fixture (the batch curves, the `openwakeword.Model` pass and the official score) under `fixture_*` keys, with no `test` key; `sample` and `bench` read fixture shard 0. Its numbers are no result and go into no doc.
  - **Chosen head.** `WW_HEAD=<save folder of the chosen run>`: before `mine` (T25) and `train`, its `head.pt` and `<name>.onnx` are copied into `out/`, `mine` and `train` are skipped, and `run_info.txt` gets `head: <sha256>` and `onnx: <sha256>`. In every run, `eval` writes into `report.json` the sha256 of the `head.pt` it loaded and of the ONNX it streamed (`head_sha256`, `onnx_sha256`), next to `shards_sha256`, as the record.
  - **Hash checks, before `eval` scores anything.** Each check belongs to the flag that restored its artifact, and runs only when that flag is set:
    - `WW_CACHE`: the shards that the dev and fixture manifests of `work/` publish must be exactly the list that `shards_sha256` has in the `report.json` of the `WW_CACHE` folder, in order, each with the sha256 listed there; a missing manifest, a missing shard or a truncated list fails;
    - `WW_TEST_CACHE`: the same for the test manifest and the `report.json` of the `WW_TEST_CACHE` folder, and that report must list the test shards;
    - `WW_HEAD`: `out/head.pt` and the ONNX must have the `head_sha256` and `onnx_sha256` of the `report.json` of the `WW_HEAD` folder.

    Any difference ends the run in `FAILED`.
- **Acceptance** (stub tests with `montar()`, `tests/test_run_all.py:48-57`, and pure functions in `tests/test_cache.py`; the light CI has no torch, so `eval`'s new keys first run in T24's smoke):
  - [x] With `WW_CACHE`, `work/` holds the cached files before the first `gen` call; the restored `work/stamp.json` is the cached one, byte for byte, so `check_stamp` (tested in `tests/test_stamp.py`) still refuses another word; and the pack goes to the run's own `$WW_SAVE`, never to the folder it restored from.
  - [x] Provenance, on fake records and files: with the same values every file is kept, and `gen` and `feats` build nothing (reuse); a changed `WW_MLS_TRAIN_FILES` drops `feat_speech.npy` only; a changed training reader list drops `feat_speech.npy`, `feat_pos.npy` and `feat_neg.npy`; a changed `WW_MINE_HEAD` sha256, or a dropped feature file that it scored, drops `feat_mined.npy`; a file with no record is dropped; `cache_drop:` lists exactly the dropped names.
  - [x] Test absence in the whole stub flow, with fake `work/` files that include test names: a run with `WW_DEV_ONLY=1`, one with `WW_SMALL=1` and one with both pass their flags to every `ww.py` call, write no `test.tar`, and leave no `clips_*_test*` or `stream_test_*` in `work.tar` or in `$WW_SAVE`; `WW_TEST_CACHE` with either flag ends in `FAILED` before any unpack. With `--dev-only`, `--small` or both, the pure function that lists the splits for `gen` and `eval` has no `test`.
  - [x] A `work.tar` that holds a test name, restored with `WW_DEV_ONLY=1`, `WW_SMALL=1`, both or neither, ends the run in `FAILED` before anything is extracted, and after the failure path (`on_err` and its `save()`), `work/` and `$WW_SAVE` hold no official test artifact.
  - [x] Without either flag, `test.tar` holds exactly the official test artifacts of `work/`, and `work.tar` none of them; with `WW_TEST_CACHE`, those files are in `work/` before `eval`.
  - [x] With `WW_SMALL=1`, alone or with `WW_DEV_ONLY=1`, `sample` and `bench` get fixture shard 0.
  - Dated note (2026-12-04, F-04 in T24): with `--small`, `sample` now reads the whole fixture, not fixture shard 0; `bench` still reads fixture shard 0. This also holds for the T21 and T22 lines above that say "fixture shard 0" for `sample`.
  - [x] With `WW_HEAD`, `train` is not called, `out/head.pt` and the ONNX are byte-equal to the source files, and `run_info.txt` has their sha256.
  - [x] Hash checks, with fake `report.json` files in the source folders, one case per flag: a dev or fixture shard against the `WW_CACHE` folder, a test shard against the `WW_TEST_CACHE` folder, and `out/head.pt` or the ONNX against the `WW_HEAD` folder. A sha256 that differs from its flag's `report.json` ends the run in `FAILED` before `eval` is called; with equal values, `eval` is called.
  - [x] Without `WW_CACHE`, `WW_TEST_CACHE` and `WW_HEAD`, the stage calls and `run_info.txt` are as today, plus the `cache: none` and `test_cache: none` lines.
  - [x] A failed pack or unpack ends in `FAILED`, never in a silent run without the cache.
  - [x] `bash -n colab/run_all.sh` and `.venv/bin/python -m pytest -q` are green, and CI is green after the push. (2026-12-03: the re-check of round 4 approved `d6393cd`, with 237 passed in both orders at each commit; it was pushed that day, and `tests.yml` run `47033685222` concluded `success` on that SHA. The requirement changes the plan took in `18c099d` (round 3) and in `e872d63` (round 4) were recommended and applied under the owner's authorization.)
- **Not in scope:** caching `data/` (it downloads again in about 9 min, T07).
- **Risk:** a cache lives as long as its folder. On the runtime's own disk it dies with the runtime; only a mounted drive keeps it. `test.tar` must live until T27: if it is lost, T27 stops with BLOQUEIO, because a rebuilt test set cannot be shown to be R0's.
- **Test command:** `bash -n colab/run_all.sh && .venv/bin/python -m pytest -q tests/test_run_all.py tests/test_cache.py`
- **Gate:** none
- **Depends on:** T21

## T23. `ww.py bench` and `out/wake.json`

- **Goal:** latency, size and the operating point come out of every run as files, so no number is typed by hand.
- **Files:**
  - `ww.py`: a new `cmd_bench`, and the `__main__` choices;
  - `colab/run_all.sh`: a `bench` stage after `eval`, and two names in `save()` (`:14-27`);
  - `tests/test_bench.py` (new);
  - `README.md`: the outputs list (`:49-52`).
- **Behavior:**
  - `ww.py bench` streams 600 s of shard 0 of the test base stream (dev shard 0 in a dev-only run) through `openwakeword.Model` as `model_scores()` builds it (`ww.py:524-533`), on one CPU thread (`ncpu=1`; check the 0.6.0 signature first), and times each 80 ms `predict` with `time.perf_counter`. With `--small` it streams 300 s of fixture shard 0, because a small shard is 360 s (T21). A shard shorter than the asked length stops with an error, never a shorter bench. The first 26 blocks stay out of the stats (`WARM`, `export_tflite.py:30`).
  - It writes `out/bench.json`: `blocks`, `p50_ms`, `p95_ms`, `mean_ms`, `rtf` (mean ÷ 80 ms), `threads`, `head_params`, and the bytes of each file that exists among the head ONNX, the two feature ONNX files and the TFLite files. T27 runs it again after the export, for the TFLite sizes.
  - After `eval`, the run writes `out/wake.json`, a manifest that any openWakeWord-style runtime can load. The values below are v1's, for illustration:
    ```json
    {
      "format": "openwakeword-onnx/1",
      "sample_rate": 16000,
      "block_samples": 1280,
      "head": "jabuti.onnx",
      "melspec": "melspectrogram.onnx",
      "embedding": "embedding_model.onnx",
      "threshold": 0.995,
      "patience": 3,
      "warmup_blocks": 26,
      "phrase": "Jabuti",
      "sha256": {"jabuti.onnx": "…", "melspectrogram.onnx": "…", "embedding_model.onnx": "…"}
    }
    ```
  - `threshold` and `patience` come from `report.json` (`threshold_from_val`, `patience_from_val`); `warmup_blocks` is `WARM` (`export_tflite.py:30`); `phrase` is the first positive of the word file. The file names are bare, because `save()` copies all four files flat into `$WW_SAVE`.
- **Acceptance:**
  - [x] The manifest test (tiny fake files and a fake `report.json`): every key is there, each sha256 matches its file, and the threshold and patience equal `report.json`. A missing `report.json` or a missing file stops with its name.
  - [x] A test checks that `warmup_blocks` equals `export_tflite.WARM`, so the two cannot drift.
  - [x] On a fixed list of block times, the stats function gives the expected p50, p95, mean and RTF.
  - [x] The bench length is 600 s without `--small` and 300 s with it, each tested on its own, and a shard shorter than the length stops with its name.
  - [x] `run_all.sh` calls `bench` after `eval` and before `sample`, and `save()` copies `out/wake.json` and `out/bench.json` (stub test).
  - [x] `.venv/bin/python -m pytest -q` is green, and CI is green after the push. (2026-12-03: the re-check of round 1 approved `ac6473b`, with 262 passed in both orders at each commit; it was pushed that day, and `tests.yml` run `47070526585` concluded `success` on that SHA. Not run: the timing loop and `head_params` with the real `openwakeword` and torch; their first measurement is T24's smoke.)
  - The timing loop and `head_params` run first in T24's smoke: they need `openwakeword` and torch, which the light CI does not install.
- **Not in scope:** int8 quantization; timing the TFLite files; uploading the head anywhere (AGENTS.md).
- **Test command:** `.venv/bin/python -m pytest -q tests/test_bench.py tests/test_run_all.py`
- **Gate:** none
- **Depends on:** T22

## T24. R0: v1 recipe under the v2 protocol, test #1 (done)

- **Goal:** the baseline under the frozen protocol, and the only test run before the final one.
- **Files:** none in the repo during the run. The results go to `$WW_SAVE`; T28 commits the small text files.
- **Labels in this task.** **[run]** = measured, and the run is named. **†** = from a v1 rate in this plan. **‡** = an assumption that no run has checked. Anything else that did not run is written as "not run".
- **S1, the first smoke (F-01, 2026-12-03). It stopped, and the cause is a sizing mistake, not a bug.**
  - **What ran:** `WW_SMALL=1 bash colab/run_all.sh` on a T4 standard runtime, created 09:42:16Z and deleted 11:13:24Z on 2026-12-03, so 1.52 h of T4 [run: S1's handover files: the operator's log, `memlog.txt`, `data.log` and `data_layout.txt`, kept outside the repo]. It stopped at the 1.5 h limit this task set, inside the `data` stage, while it read the MUSAN archive. `feats`, `train`, `eval` and the new paths did not run: **not run**.
  - **Archive sizes** [run: HEAD requests from a local machine, not from the runtime, 2026-12-03 at 11:18Z and 11:36Z, and again for the third listed mirror and the `www` host later that day]:
    - `musan.tar.gz` is 11,086,114,085 B and supports Range. The main host, the EU mirror and one more listed mirror return the same size. A `Range: bytes=0-0` request to the EU mirror returned 206.
    - The second URL of the old MUSAN list did not answer a HEAD within 20 s, and it is not one of the three mirrors that the source page lists. The old LibriSpeech list had the same host.
    - The MLS pt opus archive is 2,597,205,013 B and supports Range. LibriSpeech `dev-clean.tar.gz` is 337,926,286 B and supports Range; three hosts return the same size.
  - **Progress at the stop** [run S1: the operator's log]: the MUSAN socket had received 10,126,622,392 B, which is 91.3 % of the archive. 959,491,693 B were still to come, about 9–12 more minutes at the last rates (1.3–1.75 MB/s) ‡.
  - **Timeline** [derived from the disk-free column of `memlog.txt`, the `du` values in the pings and `data_layout.txt`]: FLEURS ended at 09:46:45 (`data.log`); MLS ended about 09:48–09:50; MUSAN started then. The disk fell 4.47 GB between about 09:50 and 10:06, which is the MUSAN music (`du` 4.6G). From 10:07 on the stream was reading the `speech` members, which `musan_member` skips. MUSAN ran for about 83–85 min and received 10.13 GB, an average of about 2.0 MB/s, and the rate swung between 0.08 and about 4.4 MB/s. The archive holds the music first, then the speech, then the noise, which starts after about 10 GB of the stream [derived].
  - **Cause:** the source has one gzip archive, and gzip has no random access. To keep about 5.6 GB ‡ of music and noise, the run must read all 11.09 GB. This task priced that download at 0.3 h ‡; at S1's average rate it takes about 1.55 h ‡.
  - **What the smoke showed in the code**, fixed before the next smoke: no progress line during MLS and MUSAN; a 60 s socket timeout that cannot catch a slow link; no resume (a cut stream raised `EOFError`, `zlib.error` or `tarfile.ReadError`, which `data` did not catch, and an `OSError` restarted the next mirror at byte 0); a half-extracted source that counted as done; and a mirror in the list that did not answer. The fixes are F-02 and F-03 below. Whether the second mirror answers from the runtime: not run.
- **Local prep before the next smoke** (all done before the first push of this text; ‡ hours: 2 + 0.5 + 0.5 + 0.5 h):
  - **F-02** (`e070944`): `ww.download` writes to `<dest>.part` with the total size recorded beside it, resumes with `Range` only when the server reports the same total, checks the final size against `Content-Length`, prints `dl <name> <got>/<total> GB <MB/s>` every 60 s and `sha256 <name> <hex> <bytes>`, then renames. `untar_stream` extracts from the local file with the same keep filters, then deletes it, and tries each mirror 3 times. FLEURS, MLS, MUSAN and LibriSpeech use it. The MUSAN and LibriSpeech lists keep the three hosts that answered with the right size.
  - **F-03** (`0af1b56`): a source counts as present only with `data/<source>/.complete`, written after the whole extraction, with one `url bytes sha256` line per archive (FLEURS has three), and printed in `data.log`.
  - **F-T25a** (`a926fd8`): in full mode `ww.py data` stops with BLOQUEIO when LibriSpeech has no marker or no file on disk, and `data.log` and `work/split.json` record `libri_files`. LibriSpeech feeds `feat_speech`, `feat_pos` and `feat_neg`, which R0 builds first and T25 and T27 inherit from R0's `work.tar`; R0 cannot be repeated once the test is read, so the check has to be in R0's code. Small mode is not affected. This moves the check from T25 to here.
  - **Fixes from the first review** (new commits on top; the three commits above stay as they are): `b2ae3cb` prints the marker lines and the `sha256` line also for data that was restored, so a run over restored data (S2) or a restart shows them in `data.log`; `6887882` makes full mode need the LibriSpeech marker, not only some files, so a half-extracted tree stops the run; `7c76764` prints `x <name> <files> files <GB> GB` every 60 s while an archive is extracted, which the 5-min stall rule below needs; `b509a19` adds tests for the resume reset, the `Content-Range` total and the MUSAN and LibriSpeech markers; `9bc2140` stops on a full disk and keeps the archive; `108253d` waits 10 s and then 20 s between the tries of a mirror. Left for later: the v1 MLS transcript recovery (`ensure_mls_transcripts`) has no resume or progress, and it runs only for the v1 layout, which block D does not reach.
  - **P-01:** this text.
  - **Published (2026-12-03):** F-02, F-03, F-T25a and P-01 went through four review rounds and were published as `498d2c2` on `origin/main`; CI run 47159748740 passed on Python 3.11 and 3.13. The T24 blocks D, S2 and R0 have not run.
  - **Published (2026-12-04):** T29's local part (three review rounds), F-04 and the C5 element rule (two review rounds) were published as `082b8ff` on `origin/main`; CI run 47416699416 passed on Python 3.11 and 3.13. S3 and R0 have not run.
  - **Published (2026-12-05):** T24's record (block D, S3 and R0, two review rounds) was published as `39f3267` on `origin/main`; CI run 47485222431 passed on Python 3.11 and 3.13. T25, T29 step 2 and block 2 have not run.
  - `colab/run_all.sh` does not change: the restore, the snapshot and the copies are operator steps, and S1 showed that SIGTERM skips `save()`, so on a stop the operator copies the logs straight from the run folder, which needs no code.
- **S2, the second smoke (F-04, 2026-12-04). Every stage before `sample`, the last one, passed; `sample` failed, so G0 and R0 did not start.**
  - **What ran:** `WW_SMALL=1 bash colab/run_all.sh` at `0f306f4`, on a T4 standard runtime (2 vCPUs, 12.7 GiB), flow B, after the restore of the four data tars from the Drive (6 min 48 s, `sha256sum -c` OK for each) [run: S2's handover files: the operator's log, `stage.txt`, `run_info.txt`, the `*.log` files and the pings, kept outside the repo; the save folder is on the Drive as `r0-smoke-2026-12-04-2/`]. The runtime was found at 17:16:38Z and deleted at 17:47:59Z, 0.52 h; from its boot (about 17:10Z, derived from its uptime) about 0.63 h of T4. T24 so far: S1 1.52 h + S2 0.63 h = 2.15 h of T4.
  - **Stages** [run S2 `stage.txt`]: setup 17:26:57, data 17:27:39, gen 17:27:50, feats 17:31:11, pack 17:37:38, train 17:37:40, eval 17:39:36, pack 17:43:09, bench 17:43:12, sample 17:43:33, then `FAILED (exit 1)`.
  - **Checks** (runner step 2 and block S2 step 5): all passed except `ALLDONE`. `head_params` 213889; dev 4 and test 8 readers; 6 dev and 6 fixture shards; a MUSAN row in each `fa_by_source`; the `fixture_*` keys and no `test` key; `head_sha256` equal to the sha256 of `out/head.pt`; `ls work | grep -c _test` = 0; the per-source speech lines (FLEURS 150 files, MLS 40, LibriSpeech 40); `data.log` with no `dl` line, six `complete` lines, `libri_files: 2703` and `dados ok`; `music_kept` false, `music_files` 0, `noise_files` 930, and the dev and test MUSAN lists hold noise files only (18 and 14). The save folder passed the Drive check. E1 and E2 ran with exit 0, after the failure and so out of their order, and their three files passed the Drive check.
  - **MUSAN note layout** [run S2]: 11 note files (four README files, and a LICENSE file in five music and two noise subfolders). No tab separator; a record spans several lines, and most lines hold one word. "License:" lines are in two subfolders only. `music_kept` came out `false`. Whether this layout matches one of the three that T21 reads: not verified.
  - **F-04** [run S2 `sample.log`, one line]: `plan_sample` found fewer than 5 hard negatives (`'neg'`) with 1.0 s before and 1.5 s after (`export_tflite.py:62`). Its text named the test stream, also in a smoke.
  - **Cause:** with `--small`, `sample` read only fixture shard 0. A smoke shard is 0.1 h (`SMALL_SHARD_H`), and S2's fixture was 0.51 h with 100 utterances (40 positives, 40 hard negatives, 20 sentences), spread evenly over its files, so shard 0 held about a fifth of them: about 8 hard negatives on average [derived, not counted]. `plan_sample` takes 5 positives first; a hard negative next to a chosen positive, with no real-speech file between them, never keeps its 1 s and 1.5 s margins [derived from the code]. The count in S2's shard 0 is not verified. The seeds and the data are fixed, so a plain rerun would very likely fail the same way [derived, not run].
  - **Fix:** with `--small`, `sample` reads the whole fixture; the full run still reads test shard 0 only, and on its path only two error texts change. The red test (`test_sample_do_smoke_le_o_fixture_inteiro`) publishes a two-shard fixture with the positives in shard 0 and the hard negatives in shard 1: it failed with S2's text before the fix and passes after it.
  - **R0's `sample`** reads test shard 0: 8.5 h of a stream of about 26 h ‡ with 600 hard negatives, so about 200 of them [derived, not run]. v1's `sample` found its 5 + 5 on an 8.5 h test stream with 1,500 utterances (T07).
  - **Next:** S3, the smoke again with the fix, in R0's runtime, as block S2 steps 4–5 say, with the save folder `r0-smoke-<UTC date>-3` (locally and on the Drive; the `-2` folder holds S2's publication, runner step 4). E1 and E2 run after its `ALLDONE`. Then G0, step 7 and R0. This uses the one S2 rerun that plan B's margin allows (the hours below). G0 preview from S2's rates: R0 ≈ 6.78 h, T24 ≈ 9.5 h [derived, not run].
  - **Owner hours:** block 1 may use up to 16 h of T4 (D4, dated note of 2026-12-04).
- **Block D (2026-12-04). Passed, flow B.** [run: block D's handover files (the operator's log, `data.log`, `split.json`, the pings and the snapshot log), kept outside the repo]
  - **What ran:** `python ww.py data` in full mode at `0f306f4`, on a CPU runtime (AMD EPYC 7B12, 2 vCPUs, 12.7 GiB, Python 3.13.18) that the owner created in the browser (flow B). The operator found it through the Colab API at 14:04:45Z, the marker matched, and the session attached. The runtime was deleted at 16:09:10Z, and the list of runtimes was empty after. 2.07 h from found to delete; about 2.23 h from boot (about 13:55Z, derived from its uptime), which is the convention of the T4 rows and the number that counts. These are CPU runtime hours, apart from the T4 hours.
  - **Data:** `data` ran once, 14:10:37Z → 15:53:50Z (1 h 43 min), with no restart. `data.log` has 96 `dl` lines, 7 `x` lines, one `sha256` line per archive (six), six distinct `complete` lines, `libri_files: 2703`, `split: dev 14.22 h, test 26.57 h, leitores 11+28` and `dados ok`. MUSAN: 11,086,114,085 B in 87 min 20 s, 2.12 MB/s on average (the worst 20-min average seen: 1.27 MB/s). MLS: 5 min 04 s (8.5 MB/s). LibriSpeech: 6 min 21 s (0.89 MB/s).
  - **Drive:** the four tars and their `.sha256` files passed the Drive check in `MyDrive/ww-v2/data/` (size and `sha256Checksum` equal to the local values): `data-fleurs.tar` 3,395,153,920 B `a79fe3a6d4d1747d39c199c66790715d3e1555ab767b6a4f3b223515ba413ca4`; `data-mls.tar` 2,658,826,240 B `062c821430361fcfaca599c3d15932e7d5e724da2815627b4d959bb1bb04d790`; `data-musan.tar` 5,627,883,520 B `cc419a84ff0125aec64542cbef3be4896a40f92f22818abad78a4fd1f77f68c3`; `data-libri.tar` 361,195,520 B `a9c999140f01a86cb531b03e40a67a1483d488a604aff86857f487494f4f282a`. Drive write rate: at least 29.2 MB/s (12,043,059,200 B from the start of the first `cp` to the last checksum match, 413 s, limited by the 2-min polls).
  - **Mount:** there at every ping from 14:07:40Z to 16:07:47Z with the tab closed: 2 h 02 min counted from the mount check at 14:05:26Z (the operator cannot see when the tab closed; the owner closed it before that check). `drive.flush_and_unmount()` from the operator's session worked. The runtime stayed alive for the whole block.
  - **Deviations:** the bundle went up as five base64 chunks through code cells, not through the Jupyter contents API. A second T4 runtime, which the operator did not create, was listed at 16:03Z and was gone at 16:09Z; it was not touched. No token is in any handover, runtime or Drive file (checked).
- **S3, G0 and R0 (2026-12-04 and 2026-12-05). All passed, and test #1 is read.** [run: the handover files of S3 and R0 (the operator's log, `stage.txt`, `run_info.txt`, the `*.log` files, `bench.json`, `wake.json`, `models.sha256`, `gpu_stack.txt`, the ping digest and the Drive table), kept outside the repo. `report.json`, `split.json` and `provenance.json` stay on the Drive; the operator read their numbers below on the runtime, before the delete.]
  - **Runtime:** one Colab T4 standard runtime, flow B: Tesla T4 (driver 580.82.07), 2 vCPUs (Intel Xeon 2.00 GHz, AVX), 12.7 GiB, Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, cuDNN 92801, onnxruntime 1.32.0, openwakeword 0.6.0, kokoro 0.9.4, piper-tts 1.8.0. Booted at 22:05:24Z on 2026-12-04; the owner's marker matched (written at 22:11:51Z); deleted at 04:10:19Z on 2026-12-05, and the list of runtimes was empty after. 6.08 h of T4 from boot (5.91 h from found).
  - **Code:** `af60373` (`origin/main`; `tests.yml` run `47418943321` started at 20:28Z and concluded `success` on it at 20:33Z, before S3), sent as an incremental bundle `082b8ff..af60373` (801 B, sha256 `63610bba44fdcf6a4d3ab3d7db0a2b57a7e3d56909eba200a68532afd53b21de` on both sides) onto a clone of the public repo; the tree `1edd6d18c77de31d768283f9dff8471bfd2d04bc` is the same on both sides. The restore of the four data tars from the Drive took 5 min 23 s, with `sha256sum -c` OK for each and the four markers.
  - **S3:** `WW_SMALL=1 WW_SAVE=<local>/r0-smoke-2026-12-04-3 bash colab/run_all.sh`, 22:23:28Z → `ALLDONE` at 22:39:48Z (16 min 20 s). Stages [run S3 `stage.txt`]: setup 22:23:28, data 22:24:07, gen 22:24:18, feats 22:27:34, pack 22:33:58, train 22:33:59, eval 22:35:53, pack 22:39:19, bench 22:39:27, sample 22:39:46, ALLDONE 22:39:48. Every check of runner step 2 and block S2 step 5 passed: `head_params` 213889; dev 4 and test 8 readers; 6 dev and 6 fixture shards; a MUSAN row in each `fa_by_source`; the `fixture_*` keys and no `test` key; `head_sha256` equal to the sha256 of `out/head.pt`; `ls work | grep -c _test` = 0; the per-source speech lines (FLEURS 150, MLS 40 and LibriSpeech 40 files); `data.log` with no `dl` line, six `complete` lines, `libri_files: 2703` and `dados ok`; `music_kept` false, `music_files` 0, `noise_files` 930, and noise files only in the dev and test MUSAN lists (18 and 14). `sample` (F-04): `out/check.wav` 71.7 s with 10 utterances. E1 and E2 ran after `ALLDONE`, exit 0 each. The S3 save folder passed the Drive check.
  - **G0** (S3's rates on this runtime): R0 projected at 6.57 h (limit 10 h), and 2.15 + 0.75 (this runtime so far) + 6.57 = 9.47 h (limit 11.5 h). Passed. The projection used 9,000 MLS training files; R0 had 46 (F-a below).
  - **R0:** `WW_SAVE=<local>/r0-2026-12-04 bash colab/run_all.sh`, with every other `WW_*` variable and `GEN_PARTS` unset, launched at 22:50:23Z on 2026-12-04, `ALLDONE` at 04:04:59Z on 2026-12-05: 5 h 14 min 36 s, run once, no restart. `run_info.txt`: commit `af6037396b8dd8f549bdf42f32d08573274effbf`, `WW_SMALL` and `WW_DEV_ONLY` empty, `cache: none`, `test_cache: none`. Stages [run R0 `stage.txt`]: setup 22:50:23 (15 s), data 22:50:38 (16 s), gen 22:50:54 (28 min 3 s), feats 23:18:57 (59 min 9 s), pack 00:18:06 (25 s), train 00:18:31 (51 min 0 s: the dev stream 48 min 57 s, then 20,000 steps in about 2 min), eval 01:09:31 (2 h 52 min 51 s: the test stream 1 h 31 min 9 s, then the `Model` pass 4,849 s), pack 04:02:22 (1 min 53 s), bench 04:04:15 (39 s), sample 04:04:54 (5 s), ALLDONE 04:04:59.
  - **G1** passed: `data` 16 s; `libri_files` 2703; split dev 14.22 h, test 26.57 h, readers 11 + 28. **G2** passed: `feats speech: (143037, 16, 96) em 1514s`, under 1.5 × 5,225 = 7,837.5 s.
  - **Speech pass, for T25 step 3** [run R0 `feats.log`]: 5,542 files in 2 processes, the pass 1,507 s. FLEURS train 2,793 files, part 1,004 s; MLS 46 files, part 18 s; LibriSpeech 2,703 files, part 485 s. The other parts: noise 119 s, pos 797 s, neg 581 s, sent 536 s.
  - **R0 numbers** (the R0 command above; 2026-12-04 and 2026-12-05 UTC; the T4 runtime above). The operating point, picked on dev only: threshold 0.99, patience 3, at step 18,000 of 20,000.
    - **Dev** (`val_at_pick`): recall 0.920 [0.889, 0.943] (368 of 400); FA/h 0.404 [0.148, 0.880] over 14.84 listening hours (a 15.31 h stream with 1,000 utterances): 4 alarms in real speech, 2 in TTS sentences; hard negatives that fire: 1.75%. Per voice: `kokoro:bm_daniel` 127/133, 0.955 [0.905, 0.979]; `kokoro:hf_beta` 122/133, 0.917 [0.858, 0.953]; `kokoro:af_nicole` 119/134, 0.888 [0.824, 0.931]. By source: MLS 4 alarms in 12.21 h, TTS 2 in 0.83 h, MUSAN 0 in 2.01 h. 21 MLS speakers.
    - **Test** (`test_streaming_official`, the `openwakeword.Model` pass): recall 0.843 [0.812, 0.870] (506 of 600); FA/h 1.386 [0.981, 1.902] over 27.42 listening hours (a 28.09 h stream with 1,500 utterances): 35 alarms in real speech, 3 in TTS sentences; hard negatives that fire: 1.0%. Per voice, 120 utterances each: `kokoro:am_michael` 117, 0.975 [0.929, 0.991]; `kokoro:af_sarah` 116, 0.967 [0.917, 0.987]; `kokoro:pm_santa` 114, 0.950 [0.895, 0.977]; `kokoro:bf_emma` 113, 0.942 [0.884, 0.971]; `piper:jeff` 46, 0.383 [0.301, 0.473]. By source: MLS 29 alarms in 21.33 h, TTS 4 in 1.18 h, MUSAN 1 in 2.00 h, FLEURS 4 in 3.24 h. 38 MLS speakers.
    - **Where each number comes from:** the dev per-voice counts and intervals are in R0's `train.log` [run]. The test per-voice counts and both sets of source rows were read from `report.json` on the runtime by the operator. The test per-voice intervals were computed again with `ww.wilson` from those counts (the planner, 2026-12-05, local development VM, Python 3.12.3, numpy 2.5.5); the totals give back `report.json`'s values.
    - No choice is taken from the test numbers (protocol), and the target table is graded for T27 only (W3). The dev set has no Piper voice (the three dev voices are Kokoro voices, frozen in T19), so no dev number measures a Piper voice; that stays as frozen.
    - **Bench** [run R0 `bench.json`]: 7,474 blocks of 80 ms on 1 thread, p50 3.74 ms, p95 5.70 ms, mean 4.17 ms, RTF 0.0521; `head_params` 213889; bytes: `jabuti.onnx` 856,923, `melspectrogram.onnx` 1,087,958, `embedding_model.onnx` 1,326,578. `wake.json`: threshold 0.99, patience 3, 26 warm-up blocks. `sample`: `out/check.wav` 70.8 s with 10 utterances.
  - **Hashes** [run R0, each file's sha256 on the runtime; the tars' equal their Drive `sha256Checksum`]:
    - `head.pt` `661e14c79bd6c7ec2f52411c8fb34c9c1469e0cfec969383a2d05a51b00db480` (equal to `report.json`'s `head_sha256`); `jabuti.onnx` `e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d`.
    - `work.tar` 3,656,550,400 B `15de2adf16982f07961e522007732b7d7a1d2da141d7f551fe6114d6f30a282d`; `test.tar` 3,579,125,760 B `a9a8030467d110aa90a728e59b7d7e8fa47b69c94a5fab88f5ffb00229cf1f3a`.
    - Dev `shards_sha256`: `stream_val_815c05657dae_0.npz` `d3c809b8989797f774a1ec28ed8f8c795bce5d1f4d3b9e14225c296e5bc4ce68`; `stream_val_815c05657dae_1.npz` `ed600c4bc27a139246e6861dae9016937de70655cc9375f7c3fd90c34e49875b`.
    - Test `shards_sha256`: `stream_test_4331157a187c_0.npz` `deeddfca5badf8b594c379207ad6eabbcb686e730286772249fd3028af0cb477`; `_1.npz` `fe268c07f1dfddea03419d79c728dcf42cc893a628462def09301338890f4e59`; `_2.npz` `68784f17fb0f4ccde839ab2eb8587f612fa31e7bdc4c4599d096ee1a827c649d`; `_3.npz` `c936bf4799414e0e8a9d28111a396e9deb84a3b4b24c31b891a4d215e6edca53`.
  - **E1 and E2:** in S3 after `ALLDONE` and in R0 at `feats`, exit 0 each. `pip_freeze.txt` has 739 lines (sha256 `260978bea0624e39a07109338b12c58af7087a5044dd3875a75c6a1f508843b8` in both runs). E1's `grep` printed three URL lines (a model wheel, a `file://` path of the runtime's own tools and a `git+` URL), checked by hand: no token. `gpu_stack.txt`: `Tesla T4, 580.82.07` and `torch_cuda 13.0 cudnn 92801`. `models.sha256`: 45 lines in S3 (`90efb34116a027b7cc3214eaa8c4a6095a33556dc059a060ee619a17dafc3ba6`) and 49 in R0 (`ea65bf238bd2a727a4a0fb8fcb3b074d4b96a06eb36b48c23d7ebe9aeeec98b8`), with the Hub line of `hexgrad/Kokoro-82M` at `f3ff3571791e39611d31c381e3a41a3af07b4987`. All passed the Drive check, in `operator/` inside the run's Drive folder (deviation below).
  - **Drive folders** [run: a Drive API listing on 2026-12-05 at about 04:18Z, compared row by row with a fresh listing: 69 of 69 rows equal]: `MyDrive/ww-v2/r0-2026-12-04/` holds 36 files (26 in the folder and 10 in `operator/`), and `MyDrive/ww-v2/r0-smoke-2026-12-04-3/` holds 33 (24 and 9). Every file with bytes has the local size and sha256 as its Drive `size` and `sha256Checksum`; the empty files (`run_all.log`, `operator/run.log` and the launch output in `operator/`) have size 0 and no checksum. `operator/` holds the operator's files: E1 and E2, `split.json`, `provenance.json`, the logs of the launch, the restore and the copy, and the pings. `report.json` is 272,712 B, `bccc72a083d8f548ba0a4a7c4d8f47eb454f40f45950df586453dea5abc9ef88`.
  - **Hours:** 6.08 h of T4 for S3 and R0 together, from boot to delete (the convention of S2's record), so **T24 = 1.52 + 0.63 + 6.08 = 8.23 h of T4** (8.06 h if counted from the time the runtime was found). Block D's hours are CPU runtime hours, apart (above). Block 1 so far: 8.23 of the 16 h of D4.
  - **F-a, the MLS training pool (finding; the code follows the protocol).** R0 trained on 46 MLS files from 3 readers, about 0.2 h [derived: 46 × 15.44 s], against v1's 9,000 files, about 37 h; G0 assumed 9,000. The split follows the protocol's rule on held-out readers as written (`ww.py:100`, `:296-310`, `:797-820` and `:995-1006`): in the seed-1201 order, each reader goes to dev or test until both floors are met, a held-out reader gives at most 4.0 h, and the rest of its files are used nowhere. MLS pt train is uneven: 6 of its 42 readers hold 36,960 of its 37,533 files (98.5%; 8.7–87.3 h each), and the other 36 hold 1–50 files each, about 2.5 h together [run: the column statistics of the MLS Portuguese train split in the dataset viewer of the Hugging Face Hub, read by the planner on 2026-12-05 from the local development VM]. The floors need about 21.4 h from readers (about 6.4 h for dev and 15.0 h for test, after the other sources [derived]), so at least 5 of the 6 large readers are held out, and with seed 1201 all 6 are. A replay of `_readers()` on those counts, with each file at the mean 15.44 s, gives the run's split: dev 11 readers and 14.24 h, test 28 readers and 26.63 h, 3 training readers with 46 files (the run: 14.22 h, 26.57 h, the same 3 readers and 46 files). Over the seeds 0–1999 the replay holds out 5 or 6 of the 6, and the training pool has a median of 0.25 h and at most 12.6 h [run: the planner, same VM, Python 3.12.3, numpy 2.5.5]. The fact was already in block D's `split.json` (`train_mls_files: 46`, 2026-12-04 at 15:53Z), before R0 started. The operator saw it at about 23:46Z, during `feats`, and went on under the protocol's rule without asking. So R0 is "the v1 recipe minus the held-out readers" as the protocol defines it, and here that means almost no MLS in training: it is not v1's training pool, and RESULTS (T28) says so next to R0's numbers. T25's "about 137 h ‡" and G0's 9,000 files were the planner's assumption, and neither is reachable under this split.
  - **F-b, memory (finding).** In `eval`, `ww.py eval` reached 7.3 GB of RSS (01:23Z) and `MemAvailable` fell to 0.86 GB (02:19Z); no swap, no OOM. The low points are in the build of the 28.09 h test stream (01:09Z → 02:40Z), which holds the whole stream in RAM as int16 parts and then joins them (`build_stream_ex`, `ww.py:1391-1432`). The `Model` pass after it ran with 4.6–6.3 GB free, and the 15.31 h dev stream build in `train` kept at least 4.25 GB free [run: the ping digest]. That is about 0.27 GB per stream hour, so this runtime builds at most about 31 h of stream in one piece [derived]. No later v2 run builds a base stream: R1–R3 and T27 restore them (protocol; T22). Supplementary streams are built (T26, T27): each one stays at most 28 h, R0's largest, or the build is changed first, with its own test.
  - **F-c, stream hours (finding, for the estimates).** R0's streams were 15.31 h (dev) and 28.09 h (test), 43.4 h against G0's 37.1 h (12.47 + 24.67 ‡). The build rate held: 192 s (dev) and 195 s (test) per stream hour, against S3's 197.5 s. The `Model` pass took 4,849 s for 28.09 h, 173 s per stream hour (G0: 198.5 s). R1 and R2 build no stream and, with `WW_DEV_ONLY=1`, run no `Model` pass. T27's `Model` pass reads the same 28.09 h, and T29's `devcheck` reads the 15.31 h dev stream; T25, T27 and T29 carry the new estimates.
  - **Other deviations** (no rule broken): the owner was ready at about 22:11Z, not at the planned time. The bundle was incremental, its base from a clone of the public repo, and its integrity is the SHA, the tree and the bundle's sha256. The operator imported `ww` read-only in its own kernel on the runtime to check the split. At step 7 it also removed S3's three E1 and E2 files from the run folder, after their copies had passed the Drive check. The first E1 and E2 call in R0 timed out on the tool side and finished in the kernel. E1 and E2 went to `operator/` inside the run's Drive folder, not to the folder itself (E1 and E2, "Where"). The S3 and R0 handover files hold no token (checked).
- **Where the data lives.** The owner's Drive, mounted by hand in the owner's browser (the owner's choice). `data/` goes there as one tar per source with a `.sha256` file, in `MyDrive/ww-v2/data/`: `data-fleurs.tar`, `data-mls.tar`, `data-musan.tar`, `data-libri.tar`. Runs never read file trees through the mount, only these tars.
  - `data/` holds only the raw sources, and step 3 of the old text already kept it between the smoke and R0. `WW_CACHE` and `WW_TEST_CACHE` stay unset, so `run_info.txt` still says `cache: none` and `test_cache: none`.
  - `WW_SAVE` stays on the runtime's local disk. `pack_work` runs `mkdir -p "$WW_SAVE" || return 1` and then `tar -cf "$WW_SAVE/…"`: with `WW_SAVE` on the mount, a lost mount would end R0 in FAILED hours into the run. With a local `WW_SAVE`, no Drive problem can fail the run. The operator copies files to the Drive at fixed points (below), each as `<name>.tmp` and then `mv`.
  - Space on the Drive ‡: the four data tars about 12–13 GB (S1's `du -sh`: fleurs 3.2G, mls 2.6G, MUSAN music 4.6G; noise about 0.7 GB ‡; LibriSpeech about 0.34 GB [run: HEAD]); S2's save folder under 1 GB; R0's about 8–9 GB (`work.tar` 4–5 GB, `test.tar` 3–4 GB); each T25 save folder about 4–6 GB. T24 total about 22 GB, against 4,731 GB free [run: Drive API `about`, read-only, 2026-12-03].
  - Not run: whether the mount survives after the browser tab closes; the Drive write and read rates; whether `drive.flush_and_unmount()` works from the operator's session; whether a runtime lives longer than 1.52 h. Block D measures all of them.
- **Who creates the runtime.** Flow B first, flow A as the fallback. Block D is the test of both.
  - **Flow B:** the owner creates the runtime in the browser, mounts the Drive, writes a marker file and closes the tab; the operator finds the runtime through the Colab API, checks the marker and attaches a session. The T4 clock starts only when the owner is ready.
  - **Flow A:** the operator creates the runtime and writes the marker; the owner opens a notebook, connects it to that runtime (if the UI offers it), runs `!cat` on the marker, then mounts. The T4 clock runs while the operator waits for the owner.
  - **Not proven:** that a runtime made in the browser shows up in the Colab API's list; that a session can attach to it; that the operator can delete a runtime the owner made. If the delete is refused, the owner deletes it (open a notebook connected to it, Runtime → "Disconnect and delete runtime").
- **Owner steps (flow B), about 6 min ‡ each time: once for block D (CPU), once for S2 (T4 GPU, standard RAM), and once more for S3 + R0 after F-04 (2026-12-04).**
  1. **[OWNER, ~3 min]** At the agreed time, open Colab in a browser signed in with the account that runs Colab. Click "New notebook". Runtime → Change runtime type: **CPU** for block D, **T4 GPU** with standard RAM for S2, S3 and R0. Click Connect.
  2. **[OWNER, ~2 min]** Run `from google.colab import drive; drive.mount('/content/drive')`. Choose the **same account** and allow access. Wait for "Mounted at /content/drive". (If another account signs in, the operator's Drive check finds nothing.)
  3. **[OWNER, ~1 min]** Run `!echo <word> > /content/owner_ready.txt`, with the word the operator sent, and reply "ready".
  4. **[OWNER]** Close the tab. Do **not** click "Disconnect and delete runtime", and do not end the session.
  - If the mount is lost during a run, the operator asks the owner to run `drive.mount('/content/drive', force_remount=True)` in the same notebook. The operator never remounts on its own.
- **Rules for every block.**
  - **Code:** the bundle of `origin/main` at the commit that has F-02, F-03, F-T25a, P-01 and F-04, with green CI. Write down the SHA. Paths: `RUN` is the run folder on the runtime, `DRV` is `MyDrive/ww-v2` on the mount.
  - **Secrets:** no token goes into any file or log.
  - **Pings:** at least every 7 min with a short command (S1 stayed alive 1.52 h this way [run]). Each ping records the last line of `stage.txt` and of the current log, `MemAvailable`, free disk, whether the mount is there plus one line written to `DRV/ping.txt`, and the total CPU time of the run's processes from `/proc/<pid>/stat`.
  - **Drive check:** through the Drive API, on the same account as the Colab account, each file's `size` and `sha256Checksum` equal the local size and the local `.sha256`. Poll every 2 min, for up to 60 min. The runtime is never deleted before it passes.
  - **Handover folder** (outside the repo): text files only: `operator.txt` with the UTC time of each step, `stage.txt`, `run_info.txt`, the `*.log` files, `memlog.txt`, the Drive check table and the pings. No tar leaves the runtime except to the Drive.
  - **Stop procedure:** a stack dump of the Python process, kill the process group, copy the logs, run the Drive check on what was copied, delete the runtime.
- **Block D: data to the Drive, on a CPU runtime (also the attach and mount test).**
  1. Owner steps, flow B, CPU. Find the runtime and attach. `cat /content/owner_ready.txt` must print the word. Not listed after 15 min: try flow A once. Both flows fail: stop, delete anything the operator created, and return **BLOQUEIO C** (below).
  2. Record whether the mount is there and when the tab was closed.
  3. Upload the bundle, check out the SHA, run `bash colab/setup.sh > setup.log 2>&1`. Record `nproc`, RAM, free disk and `nvidia-smi` (no GPU expected). Peak local disk is about 45 GB ‡ (the archive, the tree, the snapshot and the mount cache). If less than 60 GB is free, delete each local snapshot tar as soon as it passes the Drive check; F-02 already deletes each archive after extraction.
  4. `cd $RUN && nohup python ww.py data > data.log 2>&1 &`, in full mode (no `--small`).
  5. After `dados ok`: the four `.complete` files have their lines; `libri_files` is above 0 in `work/split.json`; the split line says dev ≥ 12 h and test ≥ 24 h.
  6. Snapshot, for each source: `tar -cf snap/data-<s>.tar -C $RUN data/<s>`, `sha256sum` into `data-<s>.tar.sha256`, `cp` the tar to `$DRV/data/data-<s>.tar.tmp` and `mv` it to the final name, copy the `.sha256` file too, and time the copy.
  7. Drive check on the four tars. If the tab has been closed for less than 2 h, keep pinging until it reaches 2 h.
  8. `drive.flush_and_unmount()` from the operator's session; record the result. Then delete the runtime, and the list of runtimes must be empty. If the delete is refused, ask the owner to delete it, and record that flow B also needs the owner at the end.
  - **Acceptance for block D:**
    - [x] Flow B or flow A worked, and the record says which.
    - [x] The mount stayed up at every ping after the tab closed, for at least 2 h.
    - [x] The runtime stayed alive for the whole block.
    - [x] Either the delete worked and the list of runtimes was empty, or the owner's delete is recorded.
    - [x] `data.log` has progress lines (`dl` while downloading, `x` while extracting), at least one `sha256` line per archive, the four markers (six distinct `complete` lines, FLEURS has three; a restart prints them again, so count `grep ' complete ' data.log | cut -d' ' -f2- | sort -u | wc -l` = 6), `dados ok` and `libri_files` above 0.
    - [x] All four tars passed the Drive check.
    - [x] The record has the MUSAN download time and average rate, the Drive write rate (bytes ÷ seconds, from the `cp` start to the last checksum match), whether the flush worked, and the CPU runtime hours (**counted apart from the T4 hours**; see the hours below).
  - **Stop rules for block D:**
    - **Stalled:** no `dl`, `x` or `download falhou` line for 5 min, or the same byte count for 10 min. A dead mirror prints a `download falhou` line at most every 80 s, and these count. This rule applies until the last `complete` line: after it only `libri_files:` and, up to 3 min ‡ later, the `split:` line and then `dados ok` are printed (the split reads the length of the drawn readers' files and of every MUSAN file), so there the rule is the run's total CPU time (from the ping) not changing at all between two pings 10 min apart. Kill and restart the same command with `>>` in place of `>` (a `>` would erase the `sha256` and `complete` lines of the archives already done); F-02 resumes, and a finished archive is only checked and extracted.
    - **Too slow:** a 20-min average below 0.3 MB/s. Same restart, which opens a new connection.
    - **Too many restarts:** after 3 restarts for one source, stop.
    - **Too long:** the runtime has run more than 4 h (twice the estimate). Stop.
    - **Mount lost:** no remount within 60 min. Stop.
    - **BLOQUEIO from `ww.py data`** (floors, MUSAN slice, LibriSpeech, disk full): stop, and pass the message up unchanged.
- **Block S2, then R0, in the same T4 runtime.**
  1. Owner steps, flow B, **T4 GPU, standard RAM** (flow A instead if block D showed that flow B fails). Attach as in block D. `nvidia-smi` must show a T4. Record `nproc`: G0 uses the rates measured on this machine.
  2. Upload the bundle and check out the SHA.
  3. **Restore the data:** `cp` the four tars and their `.sha256` files from `$DRV/data/` to a local folder; `sha256sum -c` on each (any mismatch: stop); `tar -xf … -C $RUN`; check the four markers; time the restore.
  4. **S2:** `WW_SMALL=1 WW_SAVE=<local>/r0-smoke-<UTC date>-2 nohup bash colab/run_all.sh > run.log 2>&1 &`, with every other `WW_*` variable and `GEN_PARTS` unset.
  5. **S2 acceptance:** step 2 of the runner steps below, unchanged, plus: `data.log` has no `dl` line and prints the markers of the four sources (six `complete` lines: FLEURS has three); `feats.log` has a per-source line for LibriSpeech; the MUSAN note layout and the `musan` entry of `split.json` are written down; the S2 save folder was copied to `$DRV/r0-smoke-<date>-2/` and passed the Drive check, without unmounting; E1 and E2 (below) ran once as their smoke, wrote their three files, and the three were copied from the run folder to `$DRV/r0-smoke-<date>-2/` and passed the Drive check. If any of these fails, stop and open an `F-xx`; delete the runtime after the Drive check of what exists.
  6. **G0:** project R0's hours from S2's measured rates, scaled to R0's amounts:

     | Part | Projection |
     |---|---|
     | `gen` | S2's `gen` time × (R0 clips ÷ S2 clips), the counts from `COUNTS` and the gen logs |
     | `feats`, speech pass | each source's `part_s` in `feats.log` × (R0 files of that source ÷ S2 files of it); R0's files are FLEURS train, 9,000 MLS and `libri_files` from block D |
     | `feats`, other parts | each `feats <part>: … em Ns` line × (R0 items ÷ S2 items) |
     | Streams | S2's stream-build minutes per stream hour (from the `HH:MM:SS` stamps in `train.log` and `eval.log`) × 37.1 h (12.47 h dev + 24.67 h test ‡) |
     | `Model` pass | S2's minutes per stream hour × 24.67 h |
     | Fixed parts | 0.06 h (setup and data) + 0.1 h (train) + 0.45 h (bench, sample, packs and the Drive copies) |

     Start R0 only if both hold: the projection is at most 10 h, and 2.15 (S1 1.52 + S2 0.63, F-04) + this runtime's hours so far + the projection is at most 11.5 h. Otherwise stop, keep S2 on the Drive, delete the runtime and return a BLOQUEIO with the numbers. Rates from small mode include fixed start-up costs, so the projection comes out high; a G0 fail goes back to the plan's author first, not straight to the owner.
  7. Old step 3: `rm -rf work out stage.txt *.log run_info.txt`. Keep `data/`, `voices/` and `models/`.
  8. **R0:** `WW_SAVE=<local>/r0-<UTC date> nohup bash colab/run_all.sh > run.log 2>&1 &`, with `WW_SMALL`, `WW_DEV_ONLY`, `WW_WORD`, `WW_CACHE`, `WW_TEST_CACHE` and `WW_HEAD` unset.
  9. **G1, at `gen`:** `data` took at most 0.25 h, and `libri_files` is above 0. Project R0 as the time so far + 6.1–7.4 h ‡. Over 10 h: stop; only about 0.1 h is lost.
  10. **G2, when the `feats speech:` line appears:** if its seconds are more than 1.5 × 5,225 s (v1's real-speech part, T25), the projection may pass 10 h. Report it to the owner at once and **keep running unless told to stop**. From the end of `feats` on, slowness alone is never a reason to stop: finishing costs less than any rerun.
  11. **When `stage.txt` shows `bench`:** copy `work.tar`, `test.tar` and their `.sha256` files to `$DRV/r0-<date>/` (`.tmp` first, then `mv`), and start the Drive check. Both tars are complete by then, because the pack after `eval` ends before `st bench`.
  12. **At `ALLDONE`:** copy the rest of the save folder without overwriting, and copy `pip_freeze.txt`, `gpu_stack.txt` and `models.sha256` from the run folder to the same Drive folder (they are not in `$WW_SAVE`: `save()` copies only its `pub` list); Drive check on every file; `drive.flush_and_unmount()`; delete the runtime.
  - **E1 and E2: facts that die with the runtime (added 2026-12-04, from the release plan; not run).** E1 saves the Python environment and the GPU stack. E2 saves the sha256 of the voice files, of the feature models and of the Hub files that made the clips (Kokoro), with the Hub revision. A release needs them, and nothing can recreate them once the runtime is deleted. The commands print relative names only, so no machine path enters the files.
    - **When:**
      - S2: once, after its `ALLDONE`, in the same runtime, as the smoke of both. A failure is an `F-xx` and is fixed before R0 starts.
      - R0: when `stage.txt` shows `feats`. `gen` has ended by then, so the Hub cache holds every voice pack that made the clips, and the steps stay away from the end of a run that may be near the hour ceiling.
      - Every later run that trains a head (R1, R2, R3): E1 only, after `setup`. Any of them may give the published head. In R1 and R2 the clips come from R0's `work.tar`, so hashes taken there would describe files that made no clip. E2 runs again only in R3, for the cloning model (T26).
    - **Where:** in the run folder, under names the scripts never use (`pip_freeze.txt`, `gpu_stack.txt`, `models.sha256`). They are not in `$WW_SAVE` (`save()` copies only the names in `pub`, `colab/run_all.sh:37-51`), so each run copies them from the run folder to its Drive folder: S2 in step 5, R0 in step 12, R1–R3 in their T25 and T26 steps. Dated note (2026-12-05): S3 and R0 copied them to `operator/` inside the run's Drive folder, next to the operator's other files, and they stay there; R1–R3 do the same, so "the run's Drive folder" in T25 and T26 includes that subfolder.
    - **E1, environment:**
      ```bash
      python -m pip freeze > pip_freeze.txt
      { nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
        python -c 'import torch; print("torch_cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())'
      } > gpu_stack.txt
      grep -n '@' pip_freeze.txt || echo "no URL lines"   # a VCS or file URL line is checked by hand before any publication
      ```
    - **E2, hashes of the voice, feature-model and Hub files:**
      ```bash
      sha256sum voices/* models/* > models.sha256
      python - >> models.sha256 <<'PY'
      import hashlib
      from huggingface_hub import scan_cache_dir
      for repo in scan_cache_dir().repos:
          for rev in repo.revisions:
              print("hub", repo.repo_id, rev.commit_hash)
              for f in sorted(rev.files, key=lambda f: str(f.file_path)):
                  h = hashlib.sha256(open(f.blob_path, "rb").read()).hexdigest()
                  print(h, f.file_path.relative_to(rev.snapshot_path))
      PY
      ```
    - **Not verified:** the attribute names of `scan_cache_dir` (`repos`, `revisions`, `commit_hash`, `files`, `file_path`, `blob_path`, `snapshot_path`) are from memory of `huggingface_hub`; S2 is the check. Neither command block has run anywhere.
  - **Stop rules for S2 and R0** (they replace the 1.5 h limit and the 20-min "no new log line" rule):
    - **Stuck:** all of these hold for 20 min: the stage log, `work/` and `out/` have not changed; the run's total CPU time grew by less than 60 s; GPU use was 0 % at 3 samples. Then a stack dump and stop. A slow run whose CPU time keeps growing is not stuck.
    - **Gates:** G0, G1 and G2 above.
    - **The test:** once `eval` starts, never rerun `train` or `eval`; any failure after `eval` starts is a BLOQUEIO. A runtime that dies before `eval`: rerun R0 only with the owner's yes (see the hours).
    - **Owner not ready:** flow B, nothing runs and nothing is spent; flow A, wait at most 20 min, then delete the runtime.
    - **Mount lost:** wait up to 60 min after `ALLDONE` for a remount, still pinging. If there is none, pull the small text files into the handover folder (the tars cannot come to a local machine: a download over 500 MB is not allowed there) and return a BLOQUEIO; the loss of `test.tar` goes to the owner. A copy that fails or a checksum that differs: copy again from the local file; after 3 failures, BLOQUEIO. A runtime that dies at `eval` or later: never rerun `train` or `eval`; BLOQUEIO with the logs. If `test.tar` had not passed the Drive check, T27 has no test cache and stops.
  - **BLOQUEIO C** (only if block D shows it): neither flow attaches. Options: (1) a separate task for another save path, for example a Drive API upload session whose upload address alone goes to the runtime; it raises new trust and secret questions, so it goes to the owner before any code is written (recommended); (2) run T24 with no saved caches, which loses `work.tar` and `test.tar` for T25 and T27 and breaks the protocol.
- **Steps for the runner** (as T06 and T07: a `git bundle` of `origin/main`, and no token in any log, cell output or `.git/config`). The old steps 2–4 are the blocks above: step 2 is S2, step 3 is block S2 step 7, and step 4 is R0.
  1. `origin/main` has T20–T23, F-02, F-03, F-T25a, F-04 and this text, with green CI. Write down `git rev-parse origin/main`, bundle it, and check out the same SHA on each runtime.
  2. Smoke (S2): `WW_SMALL=1 WW_SAVE=<folder>/r0-smoke-<UTC date>-2 bash colab/run_all.sh`, as block S2 step 4. It must end in `ALLDONE`, and its `bench.json` must have `head_params` `213889`. Its `work/split.json` must have dev and test reader lists that are not empty; its `report.json` must have at least 2 shards for dev and for the fixture, a MUSAN row in each `fa_by_source`, the `fixture_*` keys, no `test` key, and a `head_sha256` equal to `sha256sum out/head.pt`; `ls work | grep -c _test` must print `0`; and its `feats.log` must have the per-source lines of the speech pass (T21). If not, the smoke did not touch the new paths, or it touched the test, and it counts as failed. A failure becomes an `F-xx` task (local test first), and then the smoke runs again. The smoke also writes down, in this task, the record layout of the MUSAN licence notes it found under `data/musan` (the separator and the column count of a record, empty columns counted; no line of a note is copied) and the `musan` entry of its `work/split.json` (`music_kept`, and `music_files`, the count of music files kept). T21 reads only three record layouts, so a note in any other layout leaves the per-file licence undetermined; then `music_kept` must be `false`, and the `musan` lists of `val` and `test` in `work/split.json` must hold noise files only. Not run: no real MUSAN note has been read yet.
  3. Run `rm -rf work out stage.txt *.log run_info.txt`. Keep `data/`, `voices/` and `models/`.
  4. Full run: `WW_SAVE=<folder>/r0-<UTC date> nohup bash colab/run_all.sh > run.log 2>&1 &`, with `WW_WORD`, `WW_CACHE`, `WW_TEST_CACHE` and `WW_HEAD` unset and without `WW_DEV_ONLY`. Its `$WW_SAVE` keeps `work.tar` for T25 and `test.tar` for T27 (T22). A rerun of the smoke or of this run uses a new folder, such as `r0-smoke-<UTC date>-3` or `r0-<UTC date>-2`: `run_all.sh` refuses a folder that already holds a publication (T22).
- **Acceptance:**
  - [x] Block D passed its acceptance list above (or the record says why flow A or a fallback was used).
  - [x] The last smoke (S3, after F-04) and the full run end in `ALLDONE`; S2 ended in `FAILED` at `sample` (F-04).
  - [x] `report.json` has dev and test, with the intervals, `recall_by_voice`, `fa_by_source`, the listening hours (dev ≥ 12, test ≥ 24), the speaker counts and `shards_sha256`. The test's `recall_by_voice` has exactly the five test voices, with `n` 120 each. Short of the hours: BLOQUEIO.
  - [x] `run_info.txt`, `stage.txt`, `bench.json` and `wake.json` are saved. `run_info.txt` has the bundle's SHA, an empty `WW_SMALL`, `cache: none` and `test_cache: none`. `$WW_SAVE` has `work.tar` and `test.tar` with their sha256 files, and both sha256 values and the dev and test `shards_sha256` are written in this task.
  - [x] The sha256 of each of the four data tars, and `libri_files` from `work/split.json`, are written in this task.
  - [x] `work.tar` and `test.tar` passed the Drive check, and the Drive `sha256Checksum` of each is written in this task.
  - [x] The R0 numbers are written in this task, with the command, the date and the machine.
  - [x] From R0's `feats.log` (T21), the speech pass's MLS file count and MLS part, and its FLEURS train and LibriSpeech parts, are written in this task, for T25's re-estimate (T25, step 3).
  - [x] E1 and E2 ran in S2 and in R0, and `pip_freeze.txt`, `gpu_stack.txt` and `models.sha256` of each passed the Drive check. The `grep` line of E1 printed `no URL lines`, or its lines were checked by hand.
  - [x] The T24 total is written: S1's 1.52 h + S2's 0.63 h + the runtime of S3 and R0, from `stage.txt` and the runtime times, in T4 hours; the CPU runtime hours of block D are written apart.
  - [x] Nothing was changed after the test numbers were seen.
  - Evidence (2026-12-05): the block D record and the S3, G0 and R0 record above. E1 and E2 of S3 and R0 are in `operator/` of each run's Drive folder.
- **Not in scope:** tuning anything; T4 high-memory runtimes (they are eligible, but their `nproc` and cost per hour are not run: measure both before T25's R1).
- **Test command:** `tail -1 stage.txt`, `grep -E '^(commit|WW_SMALL|WW_DEV_ONLY|cache|test_cache)' run_info.txt`, `ls work | grep -c _test` (smoke only, expected `0`), and a read of the `report.json` keys named above.
- **Colab T4 hours.** The ceilings: T24 at most 11.5 h of T4, and R0 at most 10 h. Plan A would download on the T4 clock; plan B (chosen) restores the data from the Drive.

  | Row | A: downloads on the T4 clock | B: data from the Drive (chosen) | Origin |
  |---|---|---|---|
  | **S2:** create, bundle, launch | 0.05 | 0.05 | S1: 2 min 48 s [run] |
  | Owner creates and mounts | 0.1 | 0.1 | ‡ |
  | Restore four tars from the Drive | — | 0.15–0.3 | ‡, S2 measures it |
  | setup | 0.0125 | 0.0125 | S1 `stage.txt`, 45 s [run] |
  | FLEURS + voices + base models | 0.015 | 0 | S1 `data.log`, 54 s [run] |
  | MLS | 0.03–0.06 | 0 | derived from S1's disk series |
  | MUSAN download + extraction from the file | 1.55 + 0.1 | 0 | 11.09 GB at S1's ≈ 2.0 MB/s ‡ |
  | split (small) | 0.02 | 0.02 | ‡ |
  | `gen` → `sample` (small) | 0.3 | 0.3 | ‡ (T06's smoke took 15.7 min †, on v1 paths) |
  | Copies + Drive checks | 0.15 | 0.05 | ‡ |
  | **S2 subtotal** | **≈ 2.3** | **≈ 0.68–0.83** | |
  | **R0** (same runtime): setup | 0.0125 | 0.0125 | S1 [run] |
  | LibriSpeech download | 0.05 | 0 | 337.9 MB [run: HEAD] at ≈ 2 MB/s ‡ |
  | split (full) | 0.05 | 0.05 | ‡ |
  | `gen` / `feats` / `train` | 0.49 / 2.01 / 0.1 | same | † / † / ‡ (T07: 29m31s, 2h00m42s, 1m31s for the steps) |
  | Dev / test stream | 0.62 / 1.22 | same | † + windows ‡: 12.0 h and 24.0 h × 2.97 min per stream hour, plus 0.4750 h and 0.6668 h of windows (v1's `report.json`) |
  | `Model` pass | 1.23 | same | † + ‡: 24.0 h × 2.99 min (`eval.log:4`) plus 0.6668 h |
  | bench, sample, 3 packs | 0.2 | same | ‡ |
  | Copies after `ALLDONE` + Drive checks | 0.25 | same | ‡, block D measures the rate |
  | **R0 subtotal** | **6.23–7.52** | **6.18–7.47** | the low end is the rows above; the high end uses 7.62 h for the earlier estimate of R0 with its 0.46 h of data rows replaced by these rows ‡ |
  | **T24 = 1.52 + S2 + R0** | **≈ 10.1–11.4 h** | **≈ 8.4–9.8 h** | ceiling 11.5 h; after F-04 (2026-12-04), plan B is 1.52 + S2's 0.63 h [run] + S3 ≈ 0.6 h ‡ + R0 = ≈ 8.9–10.2 h (the S2 record above) |
  | CPU runtime (block D) | — | ≈ 2.2–2.6 h (at least 2 h with the tab closed) | ‡: the same download rows, plus LibriSpeech, the snapshot and the Drive copy |

  - **Core count.** `WORKERS = min(os.cpu_count(), 6)`, so on 2 cores `feats` and the `Model` pass each run 2 processes, `embed_clips` gets `ncpu` 2, `GEN_PARTS` 3 starts 3 `gen` processes with 1 torch thread each, and `WW_STREAM_WORKERS` 3 starts 3 ONNX processes, which are more processes than cores. T07's `nproc` was not recorded; earlier T4 standard runtimes recorded 2 vCPUs, and S1 had 2. If T07 had more cores, the CPU rows (`feats` 2.01 h, the streams 1.84 h and `Model` 1.23 h, 5.08 h in total) are too low by a factor that no run gives. G0 and G2 catch this.
  - **Plan A** fits only if MUSAN downloads at S1's average rate again: its margin is 0.1–1.4 h, and at half that rate T24 goes over the ceiling. **Plan B** leaves 1.7–3.1 h: enough to rerun S2 once (at most 0.83 h), **not** enough to rerun R0 (at least 6.2 h). A rerun of R0 makes T24 about 14.6–17.3 h in plan B, so it needs the owner's yes first, and the answer is asked before block D starts. Dated note (2026-12-05, measured): plan B used 8.23 h of T4 for T24 (S1 1.52, S2 0.63, the S3 and R0 runtime 6.08 [run]), so it left 3.27 h under the ceiling, and S3 used the one smoke rerun. A rerun of R0 would cost about 5.6 h in a new runtime (0.30 h from boot to launch, R0's 5.24 h, and 0.09 h from `ALLDONE` to the delete [derived from this runtime's times]) and make T24 about 13.9 h: over the 11.5 h ceiling, with about 2.1 h of block 1's 16 h left. It cannot happen: R0's `eval` started, and the stop rule "The test" forbids any rerun of `train` or `eval` after that (W2).
  - **CPU runtime hours.** Block D's hours are a CPU runtime, not T4, and are recorded **apart from the T4 hours**. A new R0 run needs the owner's yes. Dated note (2026-12-05): moot, since R0's eval ran (W2; plan B's dated note above).
  - **For T25 step 3:** block 1's T24 part is S1 + S2 + S3 + R0, in T4 hours (8.23 h [run], the record above; the estimate was about 8.9–10.2 h ‡ in plan B, after F-04). The CPU hours of block D do not count in it.
- **Gate:** GPU (block 1, approved in D4)
- **Depends on:** T20, T21, T22, T23

## T25. R1 more negatives, then R2 hard-negative mining (dev only; done)

- **Goal:** two runs, one variable each, judged on dev only.
- **Dated note (2026-12-05, W1; runs touched: T25's smoke and R1; R0, R2, R3 and T27 do not change).** R0's split left 3 training readers with 46 MLS files (block D's `split.json` of 2026-12-04, before R0 ran; T24, F-a). `WW_MLS_TRAIN_FILES=all` would take the same 46 files: no new data, yet a changed value drops `feat_speech.npy` (T22's table) and rebuilds it, about 25 min ‡ (R0's speech pass took 1,507 s), and nothing shows that the rebuild gives the same array, so it could be a second change in a one-variable run. So R1 = R0's recipe + `WW_MUSAN_TRAIN=1`, and `WW_MLS_TRAIN_FILES` is not written. The MUSAN train slice is 301 of the 930 noise files (the dev and test slices hold 313 and 316; block D's `split.json`), about 1.9 h [derived: at the dev slice's 23.1 s per file], and R0's training had no MUSAN file. The split, the dev and test base streams and the test stay as R0 made them (protocol): a new split or a new R0 would need a third test run, which W2 rules out. The smoke, R1 and R2 run in one T4 runtime, with the owner steps of T24 once (protocol, choosing between runs). This note cites `split.json` and the code only; no test number. Recommended by the planner, applied under the owner's authorization of 2026-12-05 to apply the recommended option ("faz tudo aí até ficar pronto ok, pode fazer do jeito recomendado"). The owner did not pick an option. More real-speech negatives can only come from a new source with its own speakers (Common Voice after O1 is the one in this plan); that is a new variable, and it goes with block 2 (D4).
- **Files (local part):**
  - `ww.py` (dated note of 2026-12-05: `MLS_TRAIN_FILES` and `speech_files` do not change): `cmd_feats` (`:409-452`), the training mix (`:632`), and a new `mine` command;
  - `colab/run_all.sh`: a `mine` stage before `train` when `WW_MINE=1`;
  - `tests/test_mining.py` (new), `tests/test_negatives.py` and `tests/test_run_all.py`.
- **Behavior:**
  - **R1, variable: the training negative pool.** (Dropped by the dated note of 2026-12-05: `WW_MLS_TRAIN_FILES=all` was to take every MLS file of the training readers, about 137 h ‡; under R0's split that is the same 46 files.) `WW_MUSAN_TRAIN=1` adds the MUSAN train slice as a new negative part (`feat_musan`), which takes 64 of each batch's 576 `speech` windows (64 is the size of the `noise` part, `ww.py:632`), so the batch size stays the same. The backgrounds of `placed()` keep drawing from R0's training list. The defaults keep R0's recipe.
  - **R2, variable: mined hard negatives.** `ww.py mine` scores the training negative windows (`feat_speech`, `feat_sent`, `feat_noise`, and `feat_musan` if it exists; never a dev or test file) with the head in `WW_MINE_HEAD` (the `head.pt` of the run that won so far). It keeps the windows with a score ≥ 0.5 in `work/feat_mined.npy`. Training then takes 128 of each batch's 576 `speech` windows from them, so the batch size stays the same. These two ratios are set here, before the runs, and are not tuned. `mine` writes `mined: <count>` to its log; with 0 windows ≥ 0.5 it writes an empty file, training keeps the mix without mining, and that is a valid result, not a failure.
- **Steps:**
  1. Local: the code above, with its tests; push; green CI.
     - **Published (2026-12-05):** T25 step 1's code (feat_musan, mine, run_all and their tests; two review rounds) was published as `09fbbe3` on `origin/main`; CI run 47498800288 passed on Python 3.11 and 3.13. The smoke, R1 and R2 have not run.
  2. Smoke: `WW_SMALL=1 WW_DEV_ONLY=1 WW_MUSAN_TRAIN=1 WW_MINE=1`, with `WW_CACHE` set to R0's smoke folder and `WW_MINE_HEAD` to the head of R0's smoke, so the cache restore, `feat_musan` and `mine` run here first (R0's smoke folder is `r0-smoke-2026-12-04-3`, T24). It ends in `ALLDONE`, and `cache_drop:` is empty: no recorded value changes, so the provenance drop first runs for real in T26, and T22's stub tests cover it until then.
  3. Before R1, re-estimate it and write it here, from R0's speech-pass parts written in T24: R0's MLS part × R1's MLS file count (every MLS file of the training readers, R0's `work/split.json`) ÷ R0's MLS file count (its `feats.log`), plus R0's FLEURS train and LibriSpeech parts, which R1 spends again unscaled, plus R1's other parts. Only then apply the limit: block 1 = T24's T4 hours (S1, S2, S3 and R0, from their runtime times) + this task's smoke + that R1 estimate + R2's 1.5 h ‡. If block 1 passes the 16 h approved in D4 (dated note of 2026-12-04), R1 waits for the owner (BLOQUEIO).
  4. R1: `WW_DEV_ONLY=1 WW_MUSAN_TRAIN=1 WW_CACHE=<R0's save folder>`. `run_info.txt` must have an empty `cache_drop:`. Run E1 (T24) in this run, after `setup`, and copy `pip_freeze.txt` and `gpu_stack.txt` from the run folder to the run's Drive folder, with the Drive check.
  5. Choose between R0 and R1 by the protocol's rule, and write it here.
  6. R2: the chosen recipe plus `WW_MINE=1`, with `WW_DEV_ONLY=1`, `WW_CACHE` set to the chosen run's save folder (`cache_drop:` empty) and `WW_MINE_HEAD` to its `head.pt`. Run E1 (T24) in this run too, and copy `pip_freeze.txt` and `gpu_stack.txt` from the run folder to the run's Drive folder, with the Drive check. Choose between R2 and the winner of step 5, and write it here.
- **Record (2026-12-05). R1 and R2 do not beat R0, so R0 stays.** [run: the operator's handover files (its log, the Drive tables, and the `stage.txt`, `run_info.txt` and `*.log` files of the smoke, R1 and R2), kept outside the repo. `report.json`, `bench.json`, `wake.json`, `val_pick.json`, `split.json`, `provenance.json`, the heads and the ONNX files stay on the Drive; the operator read their numbers below on the runtime, before the delete.]
  - **Runtime:** one Colab T4 standard runtime, flow B, for the smoke, R1 and R2: Tesla T4 (driver 580.82.07), 2 vCPUs (Intel Xeon 2.00 GHz, AVX and AVX2), 12.7 GiB, Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, cuDNN 92801, onnxruntime 1.32.0, openwakeword 0.6.0, kokoro 0.9.4, piper-tts 1.8.0. Booted at 12:34:28Z on 2026-12-05; the owner's marker matched (written at 12:39:11Z); the operator found the runtime at 12:52:30Z and attached; deleted at 13:35:17Z, and the list of runtimes was empty after. No restart.
  - **Code:** `45f344b` (`origin/main`; `tests.yml` run 47499877442 concluded `success` on it, Python 3.11 and 3.13), sent as an incremental bundle `09fbbe3..45f344b` (755 B, sha256 `b70956b4…5afc` on both sides, the same bundle as T29's step 2) onto a clone of the public repo; the tree `b1cfbeac833f7a6acc863d58806dd0eda8fbfb3e` is the same on both sides.
  - **Restore:** the four data tars from the Drive in 6 min 35 s, with `sha256sum -c` OK for each and the four markers (six `complete` lines). Then local copies of two save folders, each file with the Drive check, and never `test.tar`: `r0-smoke-2026-12-04-3` (`work.tar` `5d8a6221…8c1e`, `head.pt` `e61a755f…0d6a`) and `r0-2026-12-04` (`work.tar` `15de2adf…282d`, `head.pt` `661e14c7…b480`), the values of T24. 8 min 39 s in all.
  - **Smoke (step 2):** `WW_SMALL=1 WW_DEV_ONLY=1 WW_MUSAN_TRAIN=1 WW_MINE=1 WW_CACHE=<local>/r0-smoke-2026-12-04-3 WW_MINE_HEAD=<local>/r0-smoke-2026-12-04-3/head.pt WW_SAVE=<local>/t25-smoke-2026-12-05 bash colab/run_all.sh`, with every other `WW_*` variable and `GEN_PARTS` unset, 13:04:41Z → `ALLDONE` at 13:09:40Z (4 min 59 s), run once. Stages [run: the smoke's `stage.txt`]: setup 13:04:41, cache 13:05:23, data 13:05:26, drop 13:05:38, gen 13:05:41, feats 13:06:28, pack 13:07:00, mine 13:07:03, train 13:07:07, eval 13:07:23, pack 13:09:16, bench 13:09:18, sample 13:09:39, ALLDONE 13:09:40. Every check of step 2 passed: `run_info.txt` has `cache: restored 5d8a6221…8c1e` (that folder's `work.tar`), an empty `cache_drop:`, `WW_MUSAN_TRAIN: 1`, `WW_MINE: 1`, `WW_DEV_ONLY: 1` and `test_cache: none`; `feats.log` has `musan de treino: 40 arquivos` and `feats musan: (2437, 16, 96) em 30s`; `mine.log` has `mine_head: e61a755f…0d6a` (that folder's head) and `mined: 2`; `grep -c '"test' out/report.json` = 0, and `ls work | grep -c _test` = 0. The training parts, in windows: `pos` 2,000, `neg` 1,500, `sent` 9,051, `speech` 7,590, `noise` 3,000, `musan` 2,437 and `mined` 2. A smoke's numbers judge nothing (protocol).
  - **R1 (step 4):** `WW_DEV_ONLY=1 WW_MUSAN_TRAIN=1 WW_CACHE=<local>/r0-2026-12-04 WW_SAVE=<local>/r1-2026-12-05 bash colab/run_all.sh`, with `WW_MINE` and `GEN_PARTS` unset, 13:10:08Z → `ALLDONE` at 13:21:26Z (11 min 18 s), run once. Stages [run: R1's `stage.txt`]: setup 15 s, cache 49 s, data 17 s, drop 21 s, gen 48 s (every clip from the cache), feats 3 min 52 s (`feat_musan` 229 s), pack 40 s, train 2 min 23 s, eval 20 s, pack 49 s, bench 44 s. Checks: `cache: restored 15de2adf…282d` (R0's `work.tar`), an empty `cache_drop:`, `WW_MUSAN_TRAIN: 1` and an empty `WW_MINE`; `musan de treino: 301 arquivos` and `feats musan: (21083, 16, 96) em 229s`; no test key; R0's dev `shards_sha256` (`stream_val_815c05657dae_0.npz` `d3c809b8…ce68`, `_1.npz` `ed600c4b…875b`). The training parts: R0's (`pos` 20,000, `neg` 15,000, `sent` 89,690, `speech` 143,037, `noise` 3,000) and `musan` 21,083.
  - **R1 numbers** (the R1 command above; 2026-12-05 UTC; the T4 runtime above). Dev (`val_at_pick`), at threshold 0.99, patience 3, step 20,000 of 20,000: recall 0.9125 [0.881, 0.936] (365 of 400); FA/h 0.472 [0.190, 0.972] over 14.84 listening hours: 6 alarms in real speech, 1 in TTS sentences; hard negatives that fire: 1.0%. Per voice: `kokoro:bm_daniel` 126/133, 0.947 [0.895, 0.974]; `kokoro:hf_beta` 122/133, 0.917 [0.858, 0.953]; `kokoro:af_nicole` 117/134, 0.873 [0.806, 0.919]. By source: MLS 6 alarms in 12.21 h, TTS 1 in 0.83 h, MUSAN 0 in 2.01 h [run: R1's `train.log`]. Bench: p50 4.02 ms, p95 6.29 ms, mean 4.52 ms, RTF 0.0565 [run: R1's `bench.log`]. `head.pt` `a8aff90a…fb4c`, `jabuti.onnx` `c0f3eab4…2cd6`.
  - **Step 5, R0 against R1** (written in the operator's log at 13:22Z, before R2 started, as the protocol's dated note on runs in one runtime says, and copied here after the delete): both pass the operating-point rule (R0: FA/h 0.404 and hard negatives 1.75%; R1: 0.472 and 1.0%), so the higher dev recall wins, R0's 0.920 against R1's 0.9125. **R0 wins**, and R1's change (`WW_MUSAN_TRAIN=1`) is not kept. The gap is 3 of 400 utterances, inside both intervals; the rule picks on the point, as frozen.
  - **R2 (step 6):** R0's recipe plus mining: `WW_DEV_ONLY=1 WW_MINE=1 WW_CACHE=<local>/r0-2026-12-04 WW_MINE_HEAD=<local>/r0-2026-12-04/head.pt WW_SAVE=<local>/r2-2026-12-05 bash colab/run_all.sh`, with `WW_MUSAN_TRAIN` and `GEN_PARTS` unset, 13:22:09Z → `ALLDONE` at 13:30:41Z (8 min 32 s), run once. Stages [run: R2's `stage.txt`]: setup 31 s, cache 1 min 22 s (R1's copy to the Drive ran at the same time), data 19 s, drop 20 s, gen 48 s, feats 2 s (nothing built), pack 41 s, mine 11 s, train 2 min 22 s, eval 23 s, pack 49 s, bench 44 s. Checks: `cache: restored 15de2adf…282d`, an empty `cache_drop:`, `WW_MINE: 1` and an empty `WW_MUSAN_TRAIN`; `mine.log` has `mine_head: 661e14c7…b480` (R0's head) and **`mined: 0`**; no test key; R0's dev `shards_sha256`. With 0 windows, `feat_mined.npy` is empty and the batch is R0's (step 2's valid result).
  - **R2 numbers** (the R2 command above; same date and runtime): R0's, bit for bit. `head.pt` `661e14c7…b480` and `jabuti.onnx` `e8f86173…809d` equal R0's (T24), and so do the dev `val_curves` [read by the operator on the runtime, against R0's `report.json`]. Dev at threshold 0.99, patience 3, step 18,000: recall 0.920 [0.889, 0.943] (368 of 400); FA/h 0.404 [0.148, 0.880] over 14.84 listening hours, 4 alarms in real speech and 2 in TTS sentences; hard negatives 1.75%; the per-voice and per-source counts are R0's [run: R2's `train.log`]. Bench: p50 3.99 ms, p95 6.07 ms, mean 4.44 ms, RTF 0.0555 [run: R2's `bench.log`].
  - **Step 6, R2 against R0** (written in the operator's log at 13:31Z): both pass the rule with recall 0.920, a tie, so the earlier run stays: **R0**. The mining change is not kept. **After T25, the best dev recipe is R0's**, and its save folder `r0-2026-12-04` is the one T26 and T27 start from.
  - **Why `mined: 0`** (the planner's reading, 2026-12-05; nothing ran for it). R2's `feats` built nothing, so `mine` scored the three negative parts of R0's `work/`: `feat_speech`, `feat_sent` and `feat_noise`, 235,727 windows (`mine_inputs`, `ww.py`). R0's head trained on every one of them: up to its step 18,000 the batches drew each window about 72, 26 and 384 times on average [derived: 576, 128 and 64 slots × 18,000 steps ÷ 143,037, 89,690 and 3,000 windows]. On the dev base stream, which it never trained on, the same head passes 0.5 often: 19.41 FA/h at threshold 0.5 and patience 1 [run: R2's `eval.log`]. So 0 windows at 0.5 is consistent with a head scored on its own training negatives, and nothing that ran points to a bug. The smoke's `mined: 2` does not contradict it: the smoke's pool also held `feat_musan` (2,437 windows), which the smoke's head had never seen. Not verified: which part the smoke's 2 windows came from, and the highest score in R0's three parts (inference does not run on the local development VM). **What R2 shows:** with the mining rule as frozen (R0's own training negatives at ≥ 0.5), the rule selected nothing, and the training reproduced R0. It does not show that mining was tried and lost: no run has mined a pool that its head did not train on. That needs a new pool or a new rule, which is a new variable, not part of T25.
  - **E1 and E2:** E1 ran in R1 and R2 after `setup`, exit 0 each: `pip_freeze.txt` has 739 lines, sha256 `260978be…43b8` (R0's), and `gpu_stack.txt` is `f663e6e9…8b96` (`Tesla T4, 580.82.07`; `torch_cuda 13.0 cudnn 92801`). E1's `grep` printed the same three URL lines as in T24, checked by hand: no token. They are in `operator/` of R1's and R2's Drive folders. E2 did not run: after R0 it runs only in R3 (T26), for the cloning model (T24, E1 and E2).
  - **Drive folders** [run: a Drive API listing at about 13:34Z, after the last copy]: `MyDrive/ww-v2/t25-smoke-2026-12-05/` holds 30 files (26 in the folder and 4 in `operator/`), `r1-2026-12-05/` 30 (23 and 7) and `r2-2026-12-05/` 37 (24 and 13), 97 in all. Every file with bytes has the local size and sha256 as its Drive `size` and `sha256Checksum`; the empty files have size 0 and no checksum. The `work.tar` files: the smoke's 298,936,320 B `bfd0549e36f475e95a6eaf0c06022d709022f9ec5d36f663903dfdc678119f0a`, R1's 3,721,359,360 B `986d534bbe6885dd1928ae04f4a08436714b2d3ae1f547c25cf8e704261d8969` and R2's 3,656,550,400 B `b2e7efa67f4632f1debd707c308caf9612423701a5a9e98dec975cdf102daf71`. No folder that existed before was written to, except one line per ping in `ping.txt`.
  - **Hours:** 1.01 h of T4 from boot to delete (the convention of T24's rows), 0.71 h from found to delete. The parts: the restore 8 min 39 s, the smoke 4 min 59 s, R1 11 min 18 s, R2 8 min 32 s, the copies 5 s, 52 s and 37 s. The re-estimate was ≈ 1.2 h ‡ (step 3). **Block 1 = T24's 8.23 h + T25's 1.01 h = 9.24 h of T4, of the 16 h of D4.**
  - **Pings and memory:** 60 pings, 12:54:31Z → 13:35:08Z, the largest gap 108 s, the mount there at each. The lowest `MemAvailable` was 7,955,368 kB, at 13:06:15Z, in the smoke's `gen`.
  - **Deviations** (none changed a run):
    - the bundle went up through a code cell, not the Jupyter contents API, as in T24's S3 and T29's step 2; its integrity is the SHA, the tree and the bundle's sha256;
    - at about 13:31Z, after R2's `ALLDONE`, the operator's stop of the memory log (`pkill -f memlog.txt`) also stopped its own shell, the same slip as in T29's step 2: the memory log ends at 13:30:46Z, the copy ran again without the stop, and no run file was touched;
    - some files are on the Drive only, not in the handover folder: the heads, the ONNX files, `check.wav`, `report.json`, `bench.json`, `wake.json`, `val_pick.json`, `split.json`, `provenance.json` and the `gen` logs of R1 and R2. The Drive tool returns JSON files parsed, not byte for byte; their Drive sha256 values are in the Drive tables, and their numbers were read on the runtime.
  - **Secrets:** no handover, runtime or Drive file holds a token (checked).
  - **Published (2026-12-05):** T25's record (R1 and R2 do not beat R0), its carry into T26, T27 and D4, and the fixes to T29's step 4 were published as `5e0c079` on `origin/main`; CI run 47536909509 passed on Python 3.11 and 3.13. T29's step 4 has not run.
- **Acceptance:**
  - [x] Tests: the MUSAN train slice shares no file with the dev and test slices; `mine` keeps only windows ≥ 0.5 and opens no dev or test file (synthetic features and a fake scorer); the defaults give R0's file lists. (`tests/test_negatives.py`, `tests/test_mining.py` and `tests/test_run_all.py`, from `09fbbe3`; CI run 47499877442 passed on `45f344b`, the SHA of the runs, on Python 3.11 and 3.13; this task's test command gave `177 passed` locally on 2026-12-05 at `ebe4f64`, whose code and tests are `45f344b`'s, Python 3.12.3.)
  - [x] Batch tests (fake feature arrays): every batch has 256 positives and 1,024 negatives (256 `neg`, 128 `sent`, 64 `noise` and 576 `speech` slots), in R0, R1, R2 and R1 + R2. The 576 slots are 576 `feat_speech` (R0); 64 `feat_musan` + 512 `feat_speech` (R1); 128 `feat_mined` + 448 `feat_speech` (R2 on R0); 128 + 64 + 384 (R2 on R1). With an empty `feat_mined.npy`, the batch is the mix without mining, and nothing fails. (The same tests and runs as the box above. R2's head, equal to R0's bit for bit, is the run's own check of the empty case.)
  - [x] Stub test of T27's call from a mining winner: a fake R2 save folder (`work.tar` with a dev base shard, `feat_mined.npy` and their records, `head.pt`, the ONNX and `report.json`) as `WW_CACHE` and `WW_HEAD`, and a fake R0 save folder (`test.tar` with a test base shard, its sha256 file, and a `report.json` whose `shards_sha256` lists that shard) as `WW_TEST_CACHE`, with R2's variables (`WW_MINE=1` and its `WW_MINE_HEAD`) and without `WW_DEV_ONLY`: neither `mine` nor `train` is called, `cache_drop:` is empty, the test shard is in `work/` before `eval`, and T22's three hash checks run before `eval`, each against the `report.json` of its own flag's folder. (`tests/test_run_all.py`, from `d5e479f`; the same runs as the first box.)
  - [x] The smoke ends in `ALLDONE`, its log gives the `feat_musan` window count and the `mined:` count, its `cache_drop:` is empty, and its `report.json` has no test key. (The record above: 2,437 windows, `mined: 2`.)
  - [x] The re-estimate of step 3, from R0's measured MLS part and its FLEURS train and LibriSpeech parts (T24), is written here before R1 ran; if block 1 passed 16 h (D4), the owner's approval is written too.
  - [x] R1 and R2 end in `ALLDONE`, their `report.json` has no test key and R0's dev `shards_sha256`, and their dev numbers are written here with the command, the date and the machine. (The record above.)
  - [x] Each run changes one variable against the run it is compared with. (R1 against R0: `WW_MUSAN_TRAIN=1` only; R2 against R0, step 5's winner: `WW_MINE=1` only. Both restored R0's `work.tar`, and `run_info.txt` of each shows the two variables.)
  - [x] The choice between R0, R1 and R2 is written here, and it cites dev numbers only. (Steps 5 and 6 in the record: R0.)
- **Not in scope:** the test; a second variable in the same run.
- **Test command:** local, `.venv/bin/python -m pytest -q tests/test_mining.py tests/test_negatives.py tests/test_run_all.py`; each run, `tail -1 stage.txt`, `grep -E '^(WW_DEV_ONLY|cache|cache_drop)' run_info.txt`, `grep -c '"test' out/report.json` (expected `0`) and `grep '^mined:' mine.log`.
- **Colab T4:**
  - smoke ≈ 0.3 h ‡ (T06's smoke took 15.7 min †, on other paths);
  - R1 ≈ 4 h ‡, a provisional hypothesis. R1 rebuilds `feat_speech.npy` whole, from FLEURS train, every MLS file of the training readers (about 137 h ‡) and LibriSpeech when it downloaded, because a changed `WW_MLS_TRAIN_FILES` drops it (T22); only the MLS part grows. Two illustrative projections, not the rule: scaling all of v1's real-speech feature time (5225 s †, `feats.log:17`, on about 37 h of MLS, `ww.py:70`) by the MLS hours gives 5225 × 137 / 37 / 3600 = 5.37 h ‡, and block 1 = 6.8 + 0.3 + 5.37 + 1.5 = 13.97 h ‡ before R1's other parts. Both scale the FLEURS train and LibriSpeech parts too, which those 5225 s include (`speech_files`, `ww.py:164-178`; `cmd_feats`, `ww.py:409-424`) and which do not grow, and v1's pool hours were not recorded. Step 3's rule, on R0's measured parts, replaces them before R1 starts;
  - R2 ≈ 1.5 h ‡.
  - **Re-estimate, step 3 (dated note of 2026-12-05; it replaces the three lines above).** From R0's measured times (T24) and R1 as narrowed above. R1 and R2 restore R0's `work/` (or the winner's), so `gen` makes no clip, `feats` builds only `feat_musan` (R1) and nothing in R2, the dev base stream is restored, and with `WW_DEV_ONLY=1` there is no test stream and no `Model` pass. Step 3's speech-pass formula gives 0 for R1, because `feat_speech.npy` is not rebuilt.
    - one T4 runtime, flow B, for the smoke, R1 and R2: 0.30 h from boot to the first launch (T24's runtime: owner, bundle, and the restore of the data tars in 5 min 23 s) [run], and 0.1 h from the last `ALLDONE` to the delete (T24: 0.09 h with 7.2 GB of copies) [run];
    - smoke ≈ 0.2 h ‡ (S3 took 16 min 20 s [run] with `gen`, `feats` and two stream builds, which the cache skips);
    - R1 ≈ 0.3 h ‡: copy and check R0's `work.tar` from the Drive ≈ 0.03 h (3.66 GB at the `cp` rates of T24's restore: 40–65 MB/s per tar and 56 MB/s over the four, which is 12,043,059,200 B in 213 s of `cp`; the restore's 5 min 23 s also holds 51 s of `sha256sum -c` and 59 s of `tar -xf` [run: the operator's log of S3 and R0]); setup, data and drop ≈ 0.03 h ‡ (R0: 15 s + 16 s [run]); `feat_musan` ≈ 0.05 h ‡ (301 MUSAN noise files, about 1.9 h [derived], at the LibriSpeech part's rate, about 90 s per audio hour [run: 485 s for 5.4 h]); training ≈ 0.04 h (R0: 20,000 steps in about 2 min [run]); the dev-only `eval` and `bench` ≈ 0.03 h (R0's `bench`: 39 s [run]); E1 ≈ 0.03 h (R0's E1 and E2: 1 min 41 s [run]); two packs and the Drive copies ≈ 0.1 h ‡;
    - R2 ≈ 0.3 h ‡: the same parts, with `mine` (seconds ‡) in place of `feat_musan`;
    - T25 ≈ 1.2 h ‡ (0.30 + 0.2 + 0.3 + 0.3 + 0.1), about 2.0 h with every ‡ doubled. Block 1 = 8.23 [run] + 1.2 ≈ 9.4 h ‡ (about 10.2 h with every ‡ doubled), under the 16 h of D4, so R1 does not wait for the owner on hours.
  - **Measured (2026-12-05):** 1.01 h of T4 from boot (0.71 h from found) for the smoke, R1 and R2 in one runtime [run: the record above], against ≈ 1.2 h ‡. Block 1 = 9.24 h of its 16 h.
- **Gate:** GPU (block 1, approved in D4)
- **Depends on:** T24

## T26. R3: more timbres by voice cloning (dev only; stopped at smoke)

- **Goal:** more training timbres, the lever for v1's spread of recall per voice.
- **Runs only if:** D3 holds, O1 is done (the key is a Colab secret), and the owner approved block 2 (D4). Otherwise T26 is skipped, and T27 uses the best of R0–R2, which is R0 (T25's record).
- **Files (local part):**
  - `ww.py`: the Common Voice download, a cloning part of `gen`, and the speaker lists;
  - `colab/setup.sh`: the pinned cloning package;
  - `tests/test_clone.py` (new);
  - `colab/run_all.sh` and `tests/test_run_all.py`: T27's rule for a failed Common Voice download (T27, step 2);
  - `THIRD_PARTY.md`: rows for the cloning model and for Common Voice pt, before the run.
- **Behavior:**
  - Chatterbox Multilingual clones Common Voice pt speakers (CC0) from one reference clip each.
  - The speakers are drawn with `np.random.default_rng(1203)` over the sorted Common Voice speaker ids and split with no overlap: train, 50 speakers × 160 clips (80 positives and 80 hard negatives); dev, 5 speakers × 120 positives; test, 10 speakers × 120 positives. That is 9,800 clips: R3 makes the 8,600 of train and dev, and T27 makes the 1,200 of test if R3 won (T27, step 2), because R3 is dev-only (protocol). The clones go into their own clip files (`work/clips_<kind>_<split>_clone*.npz`); the TTS clip files stay as they are. In small mode: 5 train speakers × 16 clips and 1 dev speaker × 12 clips, and no test speaker. The tenth applies only to the train speakers (50 to 5) and to the clips of each train and dev speaker (160 to 16, 120 to 12). The dev and test speaker counts are set apart: 1 dev speaker, the explicit minimum, since a tenth of 5 would be half a speaker; and 0 test speakers, because a smoke makes no test clip (protocol; T22).
  - The cloned dev and test voices are measured in supplementary streams (`stream_<split>_extra_<i>.npz`), as their own rows, with labels `clone_<split>_<i>`, never a Common Voice id; the base streams and the targets do not change (protocol). Dated note (2026-12-05, T24's F-b; runs touched: R3 and T27): each supplementary stream is built at most 28 h long, R0's largest build, or the stream build is changed first, with its own test.
  - The Common Voice dev and test clips are measured in supplementary streams too, as their own source rows (protocol); T26 writes their hours before its smoke. Common Voice and cloning are separate switches, so the Common Voice streams can run without clones. Which run builds which supplementary stream follows T26's case (T27, step 2). **Dated note (2026-12-14, Common Voice supplementary stream hours before the smoke):** dataset `cmruxo9ew00d3md07veethj6k` (O1) holds `5,051` `.mp3` clips across `202` distinct speakers (`133,502,189 B` uncompressed, ~6.2 h total estimated before MP3 decoding; exact decoded hours are written by the run in `report.json`). Drawing speakers with `np.random.default_rng(1203)` over the sorted `202` ids gives `50` train clone speakers, `5` dev clone speakers + `69` dev FA-only speakers (`74` disjoint dev speakers) and `10` test clone speakers + `68` test FA-only speakers (`78` disjoint test speakers). Each supplementary stream is capped at `≤ 28.0 h` (F-b; `≤ 0.1 h` in `--small`), and the clone supplementary stream mixes the split's clones over `2.0 h` (`0.1 h` in `--small`) of same-split real speech background.
- **Steps:**
  1. Local: the code, the tests and the licence rows; push; green CI.
  2. Smoke: `WW_SMALL=1 WW_DEV_ONLY=1`, with cloning on and the draw seed 1203, run as `timeout 36m bash colab/run_all.sh` (36 min = 2 × its 0.3 h ‡). It measures the seconds per clip, and that number replaces the 1.5 s ‡ below. The cloning stops here, and the reason is written here (D3's fallback), if the smoke fails, hits the time limit, or measures more than 3.0 s per clip (2 × the 1.5 s ‡, the same factor as "every ‡ doubles" in the totals).
  3. R3: `WW_DEV_ONLY=1` on the recipe that T25 chose, plus the cloned voices, with `WW_CACHE` set to the chosen run's save folder. Dated note (2026-12-05): T25 chose R0, so R3 sets neither `WW_MUSAN_TRAIN` nor `WW_MINE`, `WW_CACHE` is R0's save folder `r0-2026-12-04`, and step 4 keeps or drops R3 against R0's dev numbers (T24). `cache_drop:` must list `feat_neg.npy` and `feat_pos.npy` only: their clip files gained the clone files, and the TTS clip files are untouched (T22's table). Run E1 and E2 (T24) in this run, E2 once `gen` has ended, because R3 loads the cloning model. Copy `pip_freeze.txt`, `gpu_stack.txt` and `models.sha256` from the run folder to the run's Drive folder, with the Drive check.
  4. Keep or drop R3 by the protocol's rule, and write it here.
- **Smoke record (2026-12-14). Cloning stopped at the smoke (3.175 s/clip > 3.0 s/clip, D3 fallback).** [run: the smoke's `stage.txt`, `run_info.txt`, `data.log`, `gen0.log`–`gen2.log`, `feats.log`, `train.log`, `eval.log`, `bench.log`, `sample.log`, `setup.log`, `report.json`, `wake.json`, `bench.json`, `val_pick.json`, `pip_freeze.txt`, `gpu_stack.txt`, `models.sha256` and `work.tar`, all stored in `MyDrive/ww-v2/t26-smoke-2026-12-14/` (`24` main files + `5` in `operator/`), checked by the Drive API with `0` size/sha256 mismatches.]
  - **Runtime:** one Colab T4 standard runtime, flow B: Tesla T4 (driver `580.82.07`), 2 vCPUs (`Intel(R) Xeon(R) CPU @ 2.00GHz`, AVX), `12.7 GiB`, Python `3.13.18`, `torch 2.14.1+cu130`, CUDA `13.0`, cuDNN `92900`, `onnxruntime 1.32.0`, `openwakeword 0.6.0`, `kokoro 0.9.4`, `piper-tts 1.8.0`, `chatterbox-tts 0.1.7`.
  - **Code:** `6ffca25` (`origin/main`; CI `tests.yml` run `49213587948` passed on Python 3.11 and 3.13).
  - **Command & timing:** `WW_SMALL=1 WW_DEV_ONLY=1 WW_CV=1 WW_CLONE=1 WW_SAVE=<local>/save_t26_smoke timeout 36m bash colab/run_all.sh` (all other `WW_*` variables and `GEN_PARTS` unset), `09:38:03Z` → `ALLDONE` at `10:06:47Z` (`28m 44s`, `EXIT_CODE=0`), run once.
  - **Data & Common Voice:** all 5 datasets (`fleurs`, `mls`, `musan`, `libri`, `cv`) restored with verified SHA-256 checksums (`data/cv/.complete` for the `128,110,866 B` archive, sha256 `4665cae7b4b48349b39d2ee4b403ad774022e2437ca27f492833fade994495cd`, `202` distinct speakers). `libri_files: 2703`, `split: dev 0.41 h, test 0.82 h, leitores 4+8`.
  - **Cloning speed & D3 gate:** `gen0.log` measured `train pos clone: 40 falas, 5 falantes, 119.9s`, `train neg clone: 40 falas, 5 falantes, 139.8s`, `val pos clone: 12 falas, 1 falantes, 32.3s`, **`clone_s_per_clip: 3.175`** (`> 3.0 s/clip` limit). Under D3's fallback rule, cloning stops at the smoke, **R3 does not run**, and **R0** (`r0-2026-12-04`) stays the dev winner. Common Voice pt-BR worked cleanly, so T27 runs with `WW_CV=1` and `WW_CLONE` unset (T27, step 2).
  - **Checks & E1/E2:** `grep -c '"test' out/report.json` = `0`, `ls work | grep -c _test` = `0`, `0` of `202` Common Voice `client_id` strings found in `report.json`, `wake.json`, `split.json` or `bench.json`. `head_sha256` (`684972ef...d4729`) and `onnx_sha256` (`a0273aaf...62e9`) match `out/head.pt` and `out/jabuti.onnx`; `bench.json` has `head_params: 213889` (`p50 4.34 ms`, `p95 6.47 ms`, `mean 4.81 ms`, `RTF 0.0601`). `extra_streams` ran cleanly (`val.clone` `0.11 h` / `1` speaker, `val.common_voice` `0.10 h` / `29` speakers / `0.00 FA/h`; `fixture.clone` `0.11 h` / `1` speaker, `fixture.common_voice` `0.10 h` / `29` speakers / `0.00 FA/h`). E1: `pip_freeze.txt` (`746` lines; 3 benign URL lines checked by hand, no tokens), `gpu_stack.txt`; E2: `models.sha256` (`57` lines, Chatterbox rev `5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18`, Kokoro rev `f3ff3571791e39611d31c381e3a41a3af07b4987`). Drive `work.tar`: `348,170,240 B`, sha256 `caea86784e13d50b817d38d130444a49b8542c7e521abc2803895612beae3970`; `0` Drive mismatches across all `24 + 5` files.
- **Acceptance.** The boxes depend on how far T26 gets; the task records which case it is.
  - **Skipped before any work** (D3, O1 or block 2 missing): the reason is written here; no clone or Common Voice path ran in any run; T27 uses the best of R0–R2 and builds no supplementary stream.
  - **Local part done** (every other case):
    - [x] Tests: no Common Voice speaker is in two splits, and the draw is the same on every call; with a fake synthesizer, the draw gives 50, 5 and 10 speakers, each train speaker 80 positives and 80 hard negatives, each dev and test speaker 120 positives, and a dev-only run makes no test clone; in small mode the draw gives 5, 1 and 0 speakers; with Common Voice on and cloning off, no clone is made; a failed Common Voice download (stub) in a run with `WW_HEAD` set makes no clone, builds and scores no supplementary stream, and the run still ends in `ALLDONE`, and in a run without `WW_HEAD` it ends the run in `FAILED`; the key is read only from the environment and is never printed. (Verified at `6ffca25`, CI `tests.yml` run `49213587948` green on 3.11 & 3.13, `365 passed` locally.)
    - [x] The licence rows are in `THIRD_PARTY.md` before the commit of any run. (`THIRD_PARTY.md` rows added at `6ffca25` before smoke launch.)
    - [x] No reference clip, clone or speaker id is in the repo or leaves `$WW_SAVE`; the docs hold counts only. (`0` of `202` `client_id` strings in smoke JSONs; counts only committed.)
  - **Cloning stopped at the smoke:**
    - [x] The reason, and the seconds per clip if the smoke measured them, are written here, and so is whether the Common Voice download worked. R3 does not run (T27, step 2, says what T27 builds). (`clone_s_per_clip: 3.175 > 3.0` s/clip limit; Common Voice `202` speakers worked cleanly; R3 skipped; see Smoke record above.)
  - **R3 ran:**
    - [ ] The smoke measured ≤ 3.0 s per clip within its time limit, and the number is written here.
    - [ ] R3 ends in `ALLDONE` with no test key and with R0's dev `shards_sha256`; its dev numbers and the keep-or-drop choice are written here.
- **Not in scope:** publishing any clone or clip.
- **Test command:** local, `.venv/bin/python -m pytest -q tests/test_clone.py tests/test_run_all.py`; the smoke and R3, the run checks of T25.
- **Colab T4:**
  - smoke ≈ 0.3 h ‡ (time limit 36 min);
  - R3 ≈ 5.7 h ‡: 3.6 h of synthesis (8,600 clips × 1.5 s ‡), 0.7 h ‡ of features, 0.9 h ‡ of training and dev, and 0.5 h ‡ of setup. The 1,200 test clones (0.5 h ‡) are in T27, and only if R3 won.
- **Gate:** GPU (D3, O1 and block 2 approved on 2026-12-14)
- **Depends on:** T25, D3, O1, D4 block 2

## T27. Final: best dev recipe, test #2, export, bench (done)

- **Goal:** the v2 result, from test #2.
- **Runs only after:** the owner approved block 2 (D4).
- **Files:** none in the repo during the run. The results go to `$WW_SAVE`; T28 commits the small text files.
- **Steps:**
  1. Before the run, write here the recipe that T25 (and T26, if R3 ran) chose on dev with its variables, T26's case, the save folder of the chosen run, and the sha256 of its `head.pt` and `<name>.onnx`. Dated note (2026-12-05), T25's part: R0, with none of T25's variables (`WW_MUSAN_TRAIN` and `WW_MINE` unset), the save folder `r0-2026-12-04`, `head.pt` `661e14c79bd6c7ec2f52411c8fb34c9c1469e0cfec969383a2d05a51b00db480` and `jabuti.onnx` `e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d` (T24; T25's record). T26's case is not written yet. **Dated note (2026-12-14, written before T27 ran):** T26's case is **Cloning stopped at the smoke** (`clone_s_per_clip: 3.175 > 3.0`, Common Voice worked cleanly; D3 fallback). Therefore the chosen dev recipe stays **R0** (`WW_MUSAN_TRAIN`, `WW_MINE`, `WW_CLONE` unset), save folder `r0-2026-12-04` (`head.pt` `661e14c79bd6c7ec2f52411c8fb34c9c1469e0cfec969383a2d05a51b00db480`, `jabuti.onnx` `e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d`), and T27 runs with `WW_CV=1` and `WW_CLONE` unset, `WW_CACHE`, `WW_HEAD` and `WW_TEST_CACHE` set to R0's save folder, building the Common Voice dev and test supplementary streams and scoring R0's head on R0's test shards + Common Voice supplementary streams. (Owner approved T27 in block 2 / D4 on 2026-12-14.)
      - **Step 1b. Clean chain (only if T29 passed; written here before the run).** On the T4 runtime, before `run_all.sh` (step 2):
        1. Copy `DRV/clean-chain/` and check `SHA256SUMS`.
        2. Make a second checkout of the same SHA in a scratch folder. `ww.path` anchors `work/` at the folder of `ww.py`, so the gate must run from that checkout. Never untar into the run folder: its `work/` belongs to the cache restore of step 2.
        3. In the second checkout, untar only `work/stream_val*` from the chosen run's `work.tar` (the glob catches the manifest `stream_val.json`, which `stream_shard_files` needs, and the shards).
        4. There, run `clean_chain.py devgate <chosen head.pt> DRV/clean-chain/clean/val_emb_clean.npy`, after `sha256sum -c` of that file against its line in `SHA256SUMS`. It must print the same `pick()` and the same counts at it on both sets. If it does not, write "T27 runs on the upstream files" here and skip the next sub-step.
        5. Copy the four clean files into the run folder's `models/` under their upstream names, before `run_all.sh` starts (`fetch` skips files that exist). Delete the second checkout.
        If T29 failed or did not run, this step is skipped and T27 does not change. Dated note (2026-12-05): T29 failed (no clean chain, T29's step 2 record), so this step is skipped. Dated note (2026-12-14): T29 step 4 confirmed final Fail ("no clean chain"); T27 runs on the upstream feature files.
  2. A full run without `WW_DEV_ONLY`, as T07, with the chosen run's variables as written in step 1 (`WW_MINE` and `WW_MINE_HEAD` too, if R2 won, so `cache_drop:` stays empty), with `WW_CACHE` and `WW_HEAD` set to the chosen run's save folder, and with `WW_TEST_CACHE` set to R0's (T22): for the base recipe (the chosen run's cached files and head) it mines, trains and rebuilds nothing, and it scores R0's test base stream. Its supplementary streams follow T26's recorded case, one case per run, and the head of `WW_HEAD` scores them all; each one built here is at most 28 h long (T26's dated note of 2026-12-05, from T24's F-b):
     - **T26 skipped before any work:** none, and T27 tries no Common Voice download.
     - **Cloning stopped at the smoke, or R3 ran and lost:** Common Voice on, cloning off. T27 tries the Common Voice download itself, whatever T26's smoke recorded about it, and makes no clone, since no kept recipe uses one. If the download works, T27 builds the Common Voice dev and test streams.
     - **R3 won:** R3's variables turn on cloning and Common Voice. R3's cache holds the dev clones and the dev Common Voice clips. T27 downloads Common Voice again (`data/` is not cached, T22); if the download works, `gen` makes only the 1,200 test clones (R3 is dev-only), and T27 builds the test streams.
     - **In the last two cases, if T27's Common Voice download fails,** the run goes on and still ends in `ALLDONE`: it makes no clone, builds no supplementary stream and scores none, the ones restored from R3's cache included, and it scores the base streams as in the first case. The failure is written here, and T27's Common Voice and clone rows read `not run`, with the reason.
  3. TFLite as T08: `export_tflite.py mel`, `head`, then `check out/check.wav --reference out/reference.json`. Then `python ww.py bench` again, for the TFLite sizes, and copy `out/bench.json`, `export.log`, `out/reference.json` and the three `.tflite` files (`models/melspectrogram_1760.tflite`, `models/embedding_model.tflite` and `out/<name>_head.tflite`) to `$WW_SAVE`: these commands run after `ALLDONE`, so `save()` never sees them (T08 step 3).
- **Record (2026-12-14). Finished in `ALLDONE` with matching TFLite triggers (`disparos iguais: sim`).** [run: `results/jabuti-v2/final/{report.json,run_info.txt,stage.txt,bench.json,wake.json}`, plus `export.log`, `reference.json`, `pip_freeze.txt`, `gpu_stack.txt`, `work.tar`, `test.tar`, and the three `.tflite` files stored in `MyDrive/ww-v2/final-2026-12-14/` (`30` main + `7` operator files, `0` Drive API mismatches) and local handover scratch.]
  - **Runtime:** same Colab T4 standard runtime as T26 smoke (`Tesla T4`, driver `580.82.07`, 2 vCPUs `Intel(R) Xeon(R) CPU @ 2.00GHz`, AVX, `12.7 GiB`, Python `3.13.18`, `torch 2.14.1+cu130`, `onnxruntime 1.32.0`, `openwakeword 0.6.0`, `kokoro 0.9.4`, `piper-tts 1.8.0`), booted `2026-12-14T09:15:51Z`, unmounted and deleted `2026-12-14T12:41:30Z` (`12,339.3 s` = **`3.43 h` T4** covering T26 smoke + T27 + step 3 export + 2nd bench + Drive sync; `list_runtimes` empty after). Memory log (`199` lines, `09:23:20Z → 12:41:24Z`): lowest `MemAvailable 4,984,500 kB`.
  - **Code:** `bbaf5831235ac845d320854521fbfee7401d7aa4` (`origin/main`; CI `tests.yml` run `49263763588` `success` on Python 3.11 & 3.13).
  - **Command & timing:** `WW_CV=1 WW_CACHE=<local>/r0_cache WW_HEAD=<local>/r0_cache WW_TEST_CACHE=<local>/r0_cache WW_SAVE=<local>/save_t27_final bash colab/run_all.sh` (all other `WW_*` and `GEN_PARTS` unset), `10:25:59Z → 12:24:24Z ALLDONE` (`1h 58m 25s` = `1.97 h`), run once, exit `0`. Stages (`stage.txt`): `setup` `10:25:59`, `cache` `10:26:24`, `test_cache` `10:26:44`, `data` `10:28:04`, `drop` `10:28:24`, `gen` `10:28:45`, `feats` `10:29:02`, `pack` `10:29:04`, `head` `10:30:43`, `eval` `10:31:10` (`5,185 s` streaming + Common Voice streams), `pack` `12:21:51`, `bench` `12:23:34`, `sample` `12:24:19`, `ALLDONE` `12:24:24`.
  - **Cache, checkpoint & shard integrity (`run_info.txt`, `report.json`, `wake.json`):** `cache: restored 15de2adf16982f07961e522007732b7d7a1d2da141d7f551fe6114d6f30a282d`, `test_cache: restored a9a8030467d110aa90a728e59b7d7e8fa47b69c94a5fab88f5ffb00229cf1f3a` (equal to T24 `test.tar`), `cache_drop:` empty, `head: 661e14c79bd6c7ec2f52411c8fb34c9c1469e0cfec969383a2d05a51b00db480`, `onnx: e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d`, `threshold_from_val: 0.99`, `patience_from_val: 3`, dev & test `shards_sha256` equal to R0 bit-for-bit, 5 test voices × `n=120` each.
  - **T26 case & Common Voice:** T26 case = **Cloning stopped at the smoke** (`WW_CV=1`, `WW_CLONE` unset). T27's own Common Voice download succeeded (`202` speakers, `128,110,866 B`, sha256 `4665cae7...95cd`), `0` of `202` `client_id` strings in any JSON; `val.common_voice` (`74` speakers, `2.074 h`, `5` alarms, `2.411 FA/h` `[0.783, 5.625]`), `test.common_voice` (`78` speakers, `2.809 h`, batch `5` alarms `1.780 FA/h` `[0.578, 4.154]`, streaming_official `6` alarms `2.136 FA/h` `[0.784, 4.649]`).
  - **Feature chain:** T29 step 4 ended in final Fail ("no clean chain"); all T27 numbers (R0 stored embeddings, official streaming, bench, TFLite export, and Common Voice supplementary streams) and `wake.json` use the upstream openWakeWord v0.5.1 feature files (`melspectrogram.onnx` `ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f`, `embedding_model.onnx` `70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f`).
  - **Target table (T27 final, upstream chain):** FA/h test base stream `1.386` `[0.981, 1.902]` on `27.42` listening h → **Fail**; Recall on 5 test voices `84.3%` (`506/600`, `[81.2%, 87.0%]`) → **Fail**; Worst voice `piper:jeff` `38.3%` (`46/120`, `[30.1%, 47.3%]`) → **Reported (below Goal)**; Hard negatives `1.0%` → **Goal**; Size `213,889` params, `jabuti.onnx 856,923 B` → **Pass**; CPU latency 1 thread (`7,474` blocks) `p50 4.12 ms`, `p95 6.31 ms`, `mean 4.65 ms`, `RTF 0.0582` → **Goal (both marks)**; Real voice (`O2`) → **`not run`** (phone run: **`not run`**).
  - **Step 3 TFLite export & 2nd `bench`:** `export.log` (`mel 7.629e-06`, `embedding 3.433e-05`, `cabeça: tflite [0.9999492] onnx [0.9999492]`, `streaming 1.693e-05`, triggers `[36.96, 54.4, 62.0, 69.2]`, `disparos iguais: sim`); 2nd `bench.json` in `$WW_SAVE` lists exact byte sizes matching `stat -c %s` across all 6 files (`jabuti.onnx 856923`, `melspectrogram.onnx 1087958`, `embedding_model.onnx 1326578`, `jabuti_head.tflite 861880`, `melspectrogram_1760.tflite 1092516`, `embedding_model.tflite 1330312`); `wake.json` SHA-256s match `final/` files in `$WW_SAVE`.
  - **E1 & Drive:** `pip_freeze.txt` (`749` lines, 3 benign URL lines checked, no tokens), `gpu_stack.txt` (`Tesla T4, 580.82.07`, `torch_cuda 13.0 cudnn 92900`); Drive `MyDrive/ww-v2/final-2026-12-14/` holds `30` main + `7` operator files (`work.tar` `3,914,434,560 B` `cbd628e08ccd1157c7f8e1e51df69223e52a7495d744d0f9118cc5597ffeb25b`, `test.tar` `3,928,371,200 B` `e7e8f62ce0dc0c3fec72517790789c55d52c00b93dae78734b693cc874211766`), `0` Drive API mismatches. Nothing was changed after test #2.
- **Acceptance:**
  - [x] The run ends in `ALLDONE`, and `export.log` has `disparos iguais: sim`.
  - [x] The test scored the chosen checkpoint: `report.json`'s `head_sha256` and `onnx_sha256` and `run_info.txt`'s `head:` and `onnx:` equal the values of step 1, `threshold_from_val` and `patience_from_val` equal the chosen run's, and `cache_drop:` is empty.
  - [x] The test set is R0's: `test_cache: restored <sha256>` equals the `test.tar` sha256 written in T24; the test and dev `shards_sha256` equal R0's; the test's `recall_by_voice` has the five test voices, with `n` 120 each.
  - [x] The supplementary streams are those of T26's case in step 2, and the case is written here, with whether T27's own Common Voice download worked when the case tries one.
  - [x] The target table is filled for this run: pass, goal or fail on each row that has a tier, and the real-voice row filled from O2 or `not run`.
  - [x] The `bench.json` in `$WW_SAVE` lists the bytes of the three `.tflite` files, and each equals `stat -c %s` of that file in `$WW_SAVE`.
  - [x] The sha256 values in `wake.json` match the files in `$WW_SAVE`.
  - [ ] If T29 passed: the gate result of step 1b is written before the run. After `ALLDONE`, `ls -l` of the package's `resources/models` shows links to `models/`, and `sha256sum models/*.onnx` equals the clean `SHA256SUMS` (if the package held its own files, the record says which files the official pass used). The `wake.json` sha256 values equal the clean `SHA256SUMS`. `export.log` has `disparos iguais: sim`, now on the clean pair. *(T29 ended in final Fail "no clean chain"; T27 ran on the upstream feature files.)*
  - [x] The record says which chain each number used. The official streaming and the bench use the clean files if step 1b ran. The batch curves of the base streams read R0's stored embeddings, which come from the upstream files. A supplementary stream that T27 builds (Common Voice, clones) stores embeddings from the files in `models/` at that time.
  - [x] The command, date, machine and SHA are written here. Nothing was changed after the test numbers were seen; a result below pass is reported as it is.
- **Not in scope:** re-tuning after the test; a third test run.
- **Test command:** `tail -1 stage.txt`, `grep 'disparos iguais' export.log`, `grep -E '^(head|onnx|cache|cache_drop|test_cache):' run_info.txt`, `sha256sum` of the three files that `wake.json` names, compared with its `sha256` values, and `stat -c '%n %s' "$WW_SAVE"/*.tflite`, compared with `bench.json` in `$WW_SAVE`.
- **Colab T4:** ≈ 2.1 h (+ 0.5 h ‡ if R3 won), from the parts:
  - setup and data ≈ 0.16 h † (T07: 39 s + 8m43s; `data/` is not cached);
  - MUSAN download and cut ≈ 0.3 h ‡;
  - the two cache unpacks ≈ 0.1 h ‡;
  - `gen`, `feats`, `mine` and `train` for the base recipe (the chosen run's cached files and head): none (the cache and `WW_HEAD` skip them), and the base streams are restored, not built; the only `gen` work in T27 is the 1,200 test clones, in the R3-won case alone (last line);
  - the dev and test batch curves ≈ 0.05 h ‡ (T07 logged no time for them apart);
  - `bench`, `sample` and the second `bench` ≈ 0.1 h ‡;
  - the three cache packs (`work.tar` twice, `test.tar` once, T22) ≈ 0.1 h ‡;
  - `openwakeword.Model` pass ≈ 1.23 h: 1.196 h † + 0.033 h ‡ of windows, as T24; dated note (2026-12-05): R0's `Model` pass took 4,849 s on the same 28.09 h test stream [run], so ≈ 1.35 h, and T27 ≈ 2.2 h;
  - export ≈ 0.02 h † (T08's 64 s);
  - the clean-chain gate and the copy of its files (step 1b), only if T29 passed: ≈ 0.1 h ‡;
  - by T26's case (step 2): only if R3 won and the download worked, the 1,200 test clones ≈ 0.5 h ‡ (× 1.5 s ‡), a part no other case has; whenever Common Voice runs, about 3 min † per hour of dev stream built here and 6 min † per hour of test stream (T24's rates; T26 sets the hours), outside the totals. The Common Voice download is outside them too, and it is not measured yet: the first run that downloads it writes its duration apart, in its task.
- **Gate:** GPU, DONO (block 2)
- **Depends on:** T25, T26 (done or skipped), D4 block 2

## T28. RESULTS, README, claims audit, leak checks (done)

- **Goal:** the v2 result is in the docs, and every number is backed by its run.
- **Files:**
  - `RESULTS.md`: a "jabuti v2" section with the target table, the R0 and final test numbers (with R0's training pool next to them: 46 MLS files from 3 readers, T24 F-a), the dev numbers of every run, and each choice (R2's row says that its mining rule selected no window, so its training repeated R0's; not that mining was tried and lost: T25's record); and, in one line, T29's outcome (dated note, 2026-12-05): no clean chain, with C2 and C5's numbers from T29's step 2 record, so every number and the committed `wake.json` use the upstream feature files;
  - `README.md`: what to expect, the "not run" list, the new variables and outputs;
  - `THIRD_PARTY.md`: the rows from T21 and T26; and, if T29 passed, a row for the clean files (Apache 2.0, the source row, the archive's size and sha256, "converted; see T29"). Its line 3 and the row for the upstream files say that the upstream files computed the training features and R0's test, and that the published chain is the clean one;
  - `README.md`, the paragraph on the feature models: the same rewording, if T29 passed;
  - `results/jabuti-v2/r0/` and `results/jabuti-v2/final/`: `report.json`, `run_info.txt`, `stage.txt`, `bench.json`, `wake.json`, copied as the runs wrote them (the final `wake.json` carries the clean sha256 values if T27's step 1b ran; the names stay, so the allow-list of `tests/test_results.py` does not change). No `split.json`, reader list, Common Voice id or other private record of a run;
  - `tests/test_results.py` (new);
  - this plan's records.
- **Record (2026-12-14).** [local verification on `ptbr-wakeword-trainer` `main`, after publishing `results/jabuti-v2/{r0,final}/{report.json,run_info.txt,stage.txt,bench.json,wake.json}`, `tests/test_results.py`, `RESULTS.md`, `README.md`, `THIRD_PARTY.md`, and this plan update.]
  - **Checks & tests:** `tests/test_results.py` (`7 passed`) validates all 6 committed JSONs (`r0/{bench,report,wake}.json`, `final/{bench,report,wake}.json`) against closed allow-lists and rejects unknown strings/keys and integer lists. Binary check (`git ls-files` + untracked) = `0`. Claims audit (`README.md`, `RESULTS.md`, `THIRD_PARTY.md`) verified every reported metric against `results/jabuti-v2/` and `docs/PLAN.md`, kept `O2` (`ww.py real`) and phone runs as `not run`, and cited the upstream openWakeWord v0.5.1 feature chain (T29 final Fail). T12 checks 1–4 across tracked + new files gave `0` new hits (`tracked: 0, 6, 2, 33`; `new: 0, 0, 0, 0`; only allowed third-party source URL `openslr.org/17` in the edited `THIRD_PARTY.md` MUSAN row; `0` emails, `0` machine paths, `0` tokens, `0` Common Voice speaker IDs). Check 5 (private term list outside git) stays with the reviewer/orchestrator per T12. Full suite `.venv/bin/python -m pytest -q` passed (`372 passed`) before commit, and CI (`tests.yml`) ran on the pushed tip.
- **Acceptance:**
  - [x] Every number has its command, date and machine; what did not run says "not run".
  - [x] The "not run" list is updated: real people stay "not run" unless O2 ran (and then counts only); a phone run stays "not run".
  - [x] No model file, clone or Common Voice clip is committed (`git ls-files`).
  - [x] `RESULTS.md` names the chain (upstream or clean files) behind each number, as T27's record says. If T29 passed, `THIRD_PARTY.md`, the README and `wake.json` say the same.
  - [x] `tests/test_results.py` reads every committed `results/jabuti-v2/*/*.json` and fails on any string, key or value, that is not on its allow-list (the report keys, the source names, the voice names of `ww.py`, `clone_<split>_<i>`, the file names in `wake.json`, sha256 values and the `phrase`), and on any list of integers (a reader list would be one). It is green, so the committed JSON holds counts and those labels only.
  - [x] Claims audit as in T11. Checks 1–4 of T12 on `HEAD` give no hit outside the allowed cases, and the reviewer runs check 5.
  - [x] `.venv/bin/python -m pytest -q` is green, and CI is green on the pushed tip.
- **Not in scope:** real-voice numbers if O2 has not run.
- **Test command:** `.venv/bin/python -m pytest -q`; checks 1–4 as T18's c7 runs them, against the last commit before T28; `git ls-files | grep -cE '\.(onnx|pt|tflite|wav|mp3|opus|flac|npz|npy)$'` (expected `0`, as on `480d65c`).
- **Gate:** none. Whoever pushes decides when (AGENTS.md).
- **Depends on:** T27

## T29. Clean feature chain: build, check, and use in T27 (step 2: no clean chain)

- **Dated note (2026-12-04, W1).** This text replaces the T29 text of 2026-12-01 and amends the v2 out-of-scope line on the clean chain. T29 now builds the clean files and checks them, and if every check passes, T27's official test pass runs on them (T27, step 1b). Runs touched: T27 only. R0–R3 do not change. The decisions behind it, with their origin:
  - **T29 in the queue.** The owner's own decision, in the owner's words: "T29 sim".
  - **BLOQUEIO-T29-1** (may training use features computed by the upstream files?). The owner answered "sim". Training may use features computed by the upstream files, if T29 shows that the clean files give the same features and the same dev results. So R0 does not wait for T29 and does not change.
  - **T29's new scope, and T27's official pass on the clean files.** The planner's recommendation, applied under the owner's authorization, as in D2 and D3. The owner did not pick an option.
  - **Release, BLOQUEIO-1, option A** (publish only the head under Apache 2.0, without the two upstream feature files). The planner's recommendation, applied under the owner's authorization. Option C (the head plus the clean files, Apache 2.0 throughout) goes to the owner at D5, if T29 and T27's gate pass. D5 and the publication task (T30) are not in this plan yet: the release stays the owner's act, and W5 holds. Dated note (2026-12-05): T29's step 2 failed, so option C is off and the release stays option A: when the publication task (T30) is written, it ships the head only, under Apache 2.0, and names the two upstream feature files with their source and licence (`THIRD_PARTY.md`, line 8), without shipping them.
  - **T29's CPU runtime** (step 2, up to 2 h, outside blocks 1 and 2; D4). The owner was told on 2026-12-04 that step 2 uses up to 2 h of CPU runtime, counted apart from the T4 hours, and answered "sim". The planner's recommendation, applied under the owner's authorization.
  - **T29's CPU runtime raised to 3 h (dated note, 2026-12-05).** The owner's own decision, in the owner's words: "ready 3h". It replaces the 2 h of the line above for step 2's runtime of 2026-12-05. The operator's brief counted the 3 h from the time the runtime was found to its delete.
  - **C5's element rule, changed before step 2 ran (2026-12-04).** The reviewer's note: one float16 step alone was stricter than C1 and C2 near zero, where the step shrinks and float32 noise does not (the step is 9.5e-07 at 0.001 and 0.0078 at 13: `np.spacing` on float16, numpy 2.5.5, local VM, 2026-12-04). The planner's rule: one step plus 1e-4 (C5 below), and an element miss with the same pick and counts goes back as a BLOQUEIO, as a C1 or C2 miss does. No run had used the old rule.
- **Goal:** the two shared feature models, rebuilt only from sources that allow commercial use, as drop-in files, with proof that a trained head gives the same numbers on them.
- **Why this changes what T29 was.** The 2026-12-01 text gave two numbers and a note: no file was kept, nothing reached `wake.json`, and no trained head was scored on the clean chain. A release that is open all the way down needs the files themselves, a check of the trained head on the dev set, and a test number measured on the files that get published. If the checks pass, no retraining is needed: the features are the same numbers at float32 and storage precision.
- **Files:** `clean_chain.py` (new, next to `diag.py`) and `tests/test_clean_chain.py` (new). `ww.py`, `export_tflite.py` and `colab/run_all.sh` do not change, so step 1 can run beside T25. `wake.json` changes only in its sha256 values, which T27 writes by itself.
- **Source** (the planner's web read and a local run, both 2026-12-04):
  - Embedding weights: the speech-embedding model that the bullet of `THIRD_PARTY.md` under "What the sources say" cites (line 35 at `0f306f4`), TensorFlow1, version 1. Its official page lists Apache 2.0 [planner's web read]. The archive: 1,336,273 bytes, sha256 `0f626c42009c1eb916401b7b2800229a211e43100115bc591b9afbf1b60da27f`, and no licence or NOTICE file inside it. Any other size or hash: stop with BLOQUEIO (`build` checks it).
  - **Address.** In `THIRD_PARTY.md`, in the bullet that already cites the model page. `build` takes it with the `https` scheme in front, or a file already downloaded. The old hub address in T15's record answers with this archive when `?tf-hub-format=compressed` is added (T15 saw 404 without it) [run: `curl -L` with a browser-like user agent, then `sha256sum`, local VM, 2026-12-04]. The same run on the new site's download address got 404 for a plain GET. From a Colab runtime: not run.
  - **Mel recipe and layer layout:** the openWakeWord conversion notebook (Apache 2.0 code), cells 15 and 18–19.
  - **What the archive holds** [run: a pure-Python decoder of the checkpoint index, written for the occasion and not committed, local VM, 2026-12-04]: 20 convolution kernels (the input kernel is `ZeroMeanConv2d`, then `Conv` to `Conv_18`) and 19 normalization layers (`BatchNorm` to `BatchNorm_18`, each with `beta`, `gamma`, `moving_mean` and `moving_variance`); the last convolution has none. The names and shapes are in `tests/test_clean_chain.py`, so a change in the archive fails a test.
- **Licence reading** (the planner's, 2026-12-04; not legal advice):
  - Apache 2.0 allows commercial use and the publication of a derived model, with no limit on the field of use. Verdict: not a BLOQUEIO.
  - Residuals, none of them a block: (1) the archive has no licence file, so the licence comes from the official page, and the release's attribution must cite the page and the archive's sha256; (2) the page lists no training data, which is the same kind of residual as the voice model's in the release plan; (3) Apache §4(b): each converted file must carry a notice that it was changed (converted from version 1, the mel front end split out, the input kernel centred, exported to ONNX and TFLite); (4) **R-NC:** the training features of R0–R3 are computed with the upstream files. If C1–C5 pass, those numbers equal the clean chain's. Whether training on them binds the head under the upstream non-commercial licence is a reading question that no source settles, and it stays open. The owner's "sim" to BLOQUEIO-T29-1 answers only whether training may use those features.
- **Clean-room rule.** The upstream `melspectrogram` and `embedding_model` files are used only as black boxes: run them, read their outputs, and read their input names from the session metadata. No weight, filter, window or constant is read out of them, and `clean_chain.py` has none of the accesses that a test searches for.
- **Behavior:**
  - `mel_ref(x)`: the mel in numpy, float64, written from the recipe. Input: int16 sample values as floats, as openWakeWord passes them. Steps: frames of 512 samples every 160, with no centring; a periodic raised-cosine window of 400, zero-padded to 512 in the middle; power spectrum; 32 triangular mel filters from 60 to 3800 Hz, on a mel scale that is linear below 1 kHz and logarithmic above, each filter scaled by 2 ÷ its width in Hz; `10·log10(max(·, 1e-10))`; then the floor `max(·, max − 80)` over each call's whole output. The floor depends on the loudest value of each call, so it is applied per input chunk. C1 settles whether the upstream file has it.
  - `build <dir> <archive or address>`: checks the archive, extracts it, reads the variables with `tf.train.load_checkpoint` by name (no hub package, no Keras), centres the input kernel (`w − mean(w, axes 0 and 1)`, notebook cell 19), and folds each normalization into a scale and a shift (epsilon 1e-3, the notebook's default, cell 18). It writes:
    - `melspectrogram.onnx` (input `input`, `[batch, samples]`) and `embedding_model.onnx` (input `input_1`, `[batch, 76, 32, 1]`), from torch modules that use the same arrays, with `torch.onnx.export` (`dynamo=False`);
    - `melspectrogram.tflite` (input `[1, 1760]`) and `embedding_model.tflite`, from plain TensorFlow operations on the same arrays, with `tf.lite.TFLiteConverter`;
    - `SHA256SUMS` and `versions.txt` (Python, numpy, torch, onnx, onnxruntime, TensorFlow, LiteRT).
    The four files have the upstream names, input names and shapes, so they drop in.
  - `check <wav> <dir> <head.onnx> <report.json>` prints C1–C4. `report.json` is R0's, and gives the head's threshold and patience. `devcheck <dir> <head.pt> <out.npy> [--upstream]`, run in a run folder with a restored `work/`, prints C5 and saves the clean dev embeddings (float16). With `--upstream` it makes the same pass with the upstream pair, as the control. `devgate <head.pt> <clean.npy>` prints C5 for another head from the saved embeddings, without computing them again.
- **Checks.** Each prints its numbers, on lines that start with `C1` to `C5`. The record writes them with the command, the date and the machine.
  - **C1, mel:** the maximum absolute difference between the clean ONNX and the upstream file, before `x/10 + 2`, ≤ 1e-4 under each of the three chunkings that the pipeline uses: 15-s cuts (`_windows_job_com_tempos`), 120-s chunks with 4 s of warm-up (`stream_embeddings`), and the last 1760 samples at each 80-ms step (the streaming path). `mel_ref` against the clean ONNX is reported only.
  - **C2, embedding:** on the same mel input (the upstream mel of the wav, after `x/10 + 2`, windows of 76 frames every 8 frames), the clean ONNX against the upstream file: ≤ 1e-4.
  - **C3, the whole chain:** the embeddings from the clean pair against the upstream pair, through `AudioFeatures`, under the 15-s and the 120-s chunkings. Reported only (it adds up C1 and C2). The 80-ms path is C4's.
  - **C4, a head in streaming:** `openwakeword.Model` with the clean ONNX paths against the upstream files, on the same wav and head. After 26 warm-up blocks the scores differ by ≤ 1e-4, and `export_tflite.compare_triggers` gives the same triggers at the head's `threshold_from_val` and `patience_from_val`. The clean TFLite pair, streamed with `export_tflite.stream_tflite` (the head runs as its ONNX file), against the clean ONNX `Model`: the same triggers (as T08).
  - **C5, the dev base stream:** in a run folder with R0's `work.tar` restored and the package's resource links pointing at the clean ONNX pair (`devcheck` makes them), `ww.stream_embeddings_shards` recomputes the dev base embeddings. Cast to float16, as the shards store them, each element is compared with the shards' `emb`. **Element rule:** the two float16 values differ by at most one float16 step of the larger of the two, plus 1e-4. So two float32 values at most 1e-4 apart always pass, and a pass means the float32 values behind them were at most 1e-4 plus two steps apart. One step alone would be stricter than C1 and C2 near zero, where the step shrinks and float32 noise does not. A NaN counts as over. The count of elements that differ, the count over the rule and the largest difference are reported. The `times` are equal. With R0's `head.pt`, `ww.curves` on the two sets gives the same `pick()` (threshold and patience), and that pick exists (two curves with no valid point do not pass), and the same recall, alarm counts and hard negatives at that point. The number of other curve points that differ is reported. The line `C5 pass` or `C5 FAIL` comes from the times, the pick and the counts; the line `C5 elementos` says `pass` or `acima` for the element rule. On any miss `devcheck` exits 1, and `devcheck --upstream clean/ <head.pt> val_emb_upstream.npy` makes the same pass with the upstream pair against the same shards before anything is written (but see the Colab line: T29's runtime limit). Its output file is its own, never `clean/val_emb_clean.npy`, which T27's gate reads. A miss that the upstream pair shows too comes from the machine or the storage, not from the chain, and goes back as a BLOQUEIO with both numbers.
  - **Pass** = C4 and C5 pass, together with the archive check and the clean-room test, C1 and C2 are ≤ 1e-4, and C5's elements pass their rule. Then T27 step 1b runs. **C1 or C2 over 1e-4, or C5's elements over their rule, while C4 and C5 pass:** BLOQUEIO with the numbers (for C5's elements, with the control pass's numbers too, or without them when it did not fit: Colab line); nothing is written as pass or fail until the answer. **Fail** = C4 or C5 fails (for C5, only after the control pass, or after the owner's answer when it did not fit: Colab line): "no clean chain" is written here with the numbers, T27 runs on the upstream files, and no clean file is used anywhere.
- **Wav:** 180 s from R0's dev base shard 0: `python -c "import ww, export_tflite as ex; ex.sample('clean/check_dev.wav', src=ww.stream_shard_path('val', 0))"`. Never a test shard (protocol). Dated note (2026-12-05): the command makes a sample of at most 180 s, and in step 2 it made 71.1 s with 10 utterances [run], as T24's `sample` made 70.8 s.
- **Steps:**
  1. **Local, done in the commits that add the two files and their tests (2026-12-04):** `clean_chain.py` and its test. The numpy part has tests (the mel and its floor, the DFT kernel, the window, the mel scale, the filter area, the network constants, the kernel centring, the archive size and hash in both outcomes, the names and shapes of the archive's variables, the three chunkings, the float16 step with its 1e-4 floor and NaN, the curve comparison, and, with fake torch and stubs, the devgate to C5 decision, `devcheck` and the package links). **Not run:** `build` and `check`, and `devcheck` and `devgate` with real torch and real shards: the code that uses torch, TensorFlow and onnxruntime; the first run is step 2. At the time of those commits they are not pushed, and CI has not run on them. T24's runtimes keep the SHA written for block D, even if this push lands first.
  2. **Colab, any time after R0's `work.tar` passed its Drive check and before T27**: a CPU runtime with AVX, with the owner steps of T24 (flow B, CPU), the T24 rules for every block (bundle, pings, Drive check, handover folder), and this task's SHA.
     1. Toolchain first, 30 min at most: `colab/setup.sh`, then TensorFlow (as T08) and torch; `build` on a scratch folder. If it fails: stop, delete the runtime, BLOQUEIO with the error. A fix is an `F-xx`: a local test first, then step 2 again.
     2. `build clean/ <the archive address in THIRD_PARTY.md, with the https scheme in front>`.
     3. Restore R0's `work.tar` from the Drive, check its sha256 against T24's, and untar it. Take R0's `head.pt`, `<name>.onnx` and `report.json` from R0's save folder.
     4. The wav, then `check`, into `clean_check.log`.
     5. `devcheck`, into `clean_devcheck.log`, and `clean/val_emb_clean.npy`. Then add the sha256 line of `val_emb_clean.npy` to `clean/SHA256SUMS`.
     6. Copy `clean/` (without `clean/src` and the archive), the two logs, `versions.txt` and `memlog.txt` to `DRV/clean-chain/`, run the Drive check, and delete the runtime.
  3. Write C1–C5, pass or "no clean chain", and the runtime hours here.
- **Step 2 record (2026-12-05). Fail: no clean chain.** [run: step 2's handover files (the operator's log, the three logs of `check` and `devcheck`, `SHA256SUMS`, `versions.txt`, `memlog.txt`, the ping digest and the Drive table), kept outside the repo]
  - **Verdict:** C4 and C5 fail, and the control pass passes, so by the rule above this is a **Fail**: "no clean chain". T27 runs on the upstream files, and no clean file is used anywhere. It is not a BLOQUEIO: that case needs C4 and C5 to pass.
  - **Runtime:** one Colab CPU runtime (no accelerator, standard shape), flow B: Intel Xeon 2.20 GHz with AVX and AVX2, 2 vCPUs, 12.7 GiB, Python 3.13.18, numpy 2.4.6, torch 2.14.1+cpu, onnx 1.23.2, onnxruntime 1.32.0, TensorFlow 2.21.0, ai-edge-litert 2.4.1 (`versions.txt`). Booted at 09:15:40Z on 2026-12-05; the owner's marker matched (written at 09:56:05Z); the operator found the runtime between 10:04:20Z and 10:04:29Z (the marker was read at 10:04:36Z) and attached; deleted at 12:17:48Z, and the list of runtimes was empty after. No restart.
  - **Code:** `45f344b` (`origin/main`; `tests.yml` run 47499877442 concluded `success` on it, Python 3.11 and 3.13), sent as an incremental bundle `09fbbe3..45f344b` (755 B, sha256 `b70956b459f44987df19afe000ea2aa424ed7fb97d16161e1bdd70f56b425afc` on both sides) onto a clone of the public repo; the tree `b1cfbeac833f7a6acc863d58806dd0eda8fbfb3e` is the same on both sides.
  - **Steps 2.1–2.3:** the toolchain took 1 min 21 s (`setup.sh` printed `deps ok`), and `build` on a scratch folder worked. `build clean/ <the archive address>` (10:10:00Z → 10:10:16Z) printed `origem ok 1336273 0f626c42009c1eb916401b7b2800229a211e43100115bc591b9afbf1b60da27f`, so the archive matched. `clean/SHA256SUMS`: `melspectrogram.onnx` `55eab3c56ec5d507363a6d070f49b1fa728a85f429e31760dbf2c8267fad3117`, `embedding_model.onnx` `8ed3bd402d9a0d9491f71fd79d3bf5538c870e316eaaf0ad5fb808dd125342bc`, `melspectrogram.tflite` `a32cdf2ad32097139c6e67f6ec354418c41cd92d5fd0b07fbb8298ac2e3a3c09`, `embedding_model.tflite` `5cbd1e95ece1df1452c563896e80a4c8562eb64aa0dc80f279386e5d4c8b8cfb` (the scratch build gave the same bytes). R0's `work.tar` was restored in 2 min 24 s, and its sha256 equals T24's (`15de2adf…282d`); `ls work | grep -c _test` = 0. R0's `head.pt`, `jabuti.onnx` and `report.json` equal T24's sha256 values.
  - **Session metadata:** the clean ONNX pair has the upstream input names (`input`, `input_1`) and the same input shapes; the outputs have the same rank and sizes. The clean embedding names its output `output`, the upstream one `conv2d_19`. No upstream TFLite file was on the runtime, so the TFLite names were not compared.
  - **Step 2.4,** `python clean_chain.py check clean/check_dev.wav clean/ <R0's jabuti.onnx> <R0's report.json>` (10:13:30Z → 10:14:11Z, exit 0), on the wav of the line above (71.1 s, 5 positive and 5 hard-negative utterances):
    - C1, mel: 1.526e-05 (15-s cuts), 1.526e-05 (120-s chunks), 2.289e-05 (80-ms steps): pass. `mel_ref` against the clean ONNX, report only: 1.720e-04.
    - C2, embedding on the same input: 2.913e+01, over 1e-4.
    - C3, report only: 2.913e+01 (15-s cuts), 2.567e+01 (120-s chunks).
    - C4: the scores of the clean and the upstream `Model` differ by up to 9.934e-01 after 26 warm-up blocks, at threshold 0.99 and patience 3, with the same triggers on both sides (36.96, 40.4, 47.68, 51.52 and 66.16 s). The clean TFLite pair against the clean `Model`: 8.404e-06, the same triggers. **C4 FAIL** (the scores).
  - **Step 2.5,** `python clean_chain.py devcheck clean/ <R0's head.pt> clean/val_emb_clean.npy` (10:16:00Z → 11:18:31Z, exit 1): 66,057,214 of 66,138,624 elements differ, 65,893,849 over the element rule, largest difference 3.783e+01; the times are equal. The pick: stored (threshold 0.99, patience 3, recall 0.92, FA/h 0.404, 4 alarms in real speech, 2 in TTS sentences, hard negatives 0.0175), clean (0.995, 3, 0.865, 0.404, 5, 1, 0.015): not the same pick, not the same counts; 72 other curve points differ. **C5 FAIL**, and C5's elements `acima`. `val_emb_clean.npy`: 132,277,376 B, `a5532426ed78115d0f5b47eb72557d092d3d8fdc228e84106e191381db6f0b9f`, added to `clean/SHA256SUMS`.
  - **Control pass,** `python clean_chain.py devcheck --upstream clean/ <R0's head.pt> val_emb_upstream.npy` (11:18:57Z → 12:13:23Z, exit 0): 167,248 elements differ, 0 over the rule, largest difference 6.250e-02; the times are equal; the same pick and the same counts as stored; 0 other curve points differ. **C5 pass.** So the upstream pair gives back the stored shards on this machine, and the C5 miss comes from the clean files, not from the machine or the storage. The 3 h limit left room for it (the dated note above; the Colab line).
  - **What the numbers locate** (the planner's reading, 2026-12-05; nothing ran for it). C1 passes and C2 does not, on the same input, so the miss is in the embedding file, not the mel file. The clean TFLite and the clean ONNX `Model` agree (8.404e-06), so it is in what both are built from (the arrays from `load_arrays` and the layer table), not in either export. The layer table, the activations, the floor, the epsilon, the padding, the pooling and the centring of the input kernel match the conversion notebook's cells 18–19 [read: the notebook at `368c037`, 2026-12-05]. What differs is how the weights reach the layers: `load_arrays` reads them by variable name (`ZeroMeanConv2d`, `Conv`, `Conv_1`…; `BatchNorm_k` for layer k), while the notebook copies them by position (`set_weights(get_weights())`). A layer that gets another array of the same shape passes the shape check of `load_arrays` and gives an embedding that is wrong but still works in part, as C5's clean pick does (recall 0.865 against 0.92). Not verified, and nothing that ran tells which side has such a mismatch, if either: how the archive wires its variables to its layers, the order in which it lists them, and whether the released upstream file was made by the notebook's recorded run (its input is `input_1`; that run names it `input_2`). The archive could not be read again on the local development VM on 2026-12-05: the download returned a challenge page instead of the archive.
  - **No F-xx:** no code fix is known.
  - **Drive:** `MyDrive/ww-v2/clean-chain/` holds 23 files: `clean/` (the four files, `SHA256SUMS`, `versions.txt`, `check_dev.wav` and `val_emb_clean.npy`), `clean_check.log`, `clean_devcheck.log`, `clean_devcheck_upstream.log`, `versions.txt`, `memlog.txt` and `operator/` (10 files: `setup.log`, `tf_install.log`, `toolchain.log`, `clean_build.log`, `build_restore.log`, `wav.log`, `check.log`, `devcheck.log`, `control.log` and `pings.txt`). Every file has the local size and sha256 as its Drive `size` and `sha256Checksum` [run: a Drive API listing after the delete]; `operator/tf_install.log` is empty (0 B, no checksum). No clean file is used anywhere (the verdict above).
  - **Pings and memory:** 170 pings, 10:05:50Z → 12:14:34Z, largest gap 195 s, the mount there at each. The lowest `MemAvailable` was 1,960,484 kB, at 11:12:18Z, in `devcheck`. One more ping, at about 12:16Z, timed out and is not confirmed.
  - **Hours:** 3.04 h of CPU runtime from boot to delete, the convention of block D's record and of the T4 rows; 2.22 h from found to delete, the count the operator's brief used for the owner's 3 h. 0.81 h passed between the boot and the attach, on the owner's side (the Colab line assumed about 0.15 h); from boot, the runtime went about 2 min past 3 h, all of it in that wait. Stages: toolchain 1 min 21 s, `build` 16 s, restore 2 min 24 s, wav 5 s, `check` 41 s, `devcheck` 62 min 31 s, control pass 54 min 26 s, copies 4 s + 1 s, unmount and delete about 3 s. `devcheck` took 62 min 31 s and the control pass 54 min 26 s, the whole commands with the curves, against the Colab line's ≈ 0.82 h ‡ per pass. CPU runtime so far: block D 2.23 h + step 2 3.04 h = 5.27 h, apart from the T4 hours.
  - **Deviations** (none breaks a rule of this task):
    - the wav is 71.1 s, not 180 s (the wav line's dated note); C4 fails on the scores, and C5 does not read the wav, so the verdict does not depend on it;
    - the bundle was incremental, onto a clone of the public repo, as in T24's S3; its integrity is the SHA, the tree and the bundle's sha256;
    - the first copy to the Drive ran while the control pass ran, and the second copy and the Drive check covered all 23 files after it; `memlog.txt` was copied again at 12:16:02Z: at the second copy the memory log was still writing, so the Drive check found an older file; the operator's stop of the log also killed the first retry of the copy, and the last Drive check matched the new copy;
    - the control's `val_emb_upstream.npy` (sha256 `177b7e14…a8be`) stayed on the runtime and went with it: the copy list has no line for it, and its numbers are in its log;
    - the clean TFLite pair was compared with the clean `Model` only, as C4 says, and the embedding's output name differs (session metadata above).
  - **Secrets:** no handover, runtime or Drive file holds a token (checked).
- **Step 4 (dated note, 2026-12-05; runs only after the owner's yes to its CPU runtime): find where C2 fails.** The planner's recommendation. The owner approved it on 2026-12-05, in the owner's words "passo 4 sim", as proposed here: ≈ 0.4–1.0 h of CPU runtime, one flow B runtime, after T25's runtime no longer exists.
  - **Why:** step 2's numbers place the miss in how the weights reach the layers, on the clean side or in the upstream file's making (step 2's record), but no source read on the local development VM can tell which: the archive did not download there, and running a model there is not allowed (AGENTS.md).
  - **Runtime:** a CPU runtime with the owner steps of T24 (flow B, CPU) and the T24 rules for every block (bundle, pings, Drive check, handover folder), at `origin/main`. Toolchain as step 2.1. It reads only the archive (checked by `build`'s size and sha256), the upstream ONNX pair as black boxes, and `DRV/clean-chain/clean/check_dev.wav` (sha256 `4627b407f13e49d59ad5aa7739dfcffa4dd96bc1822de75ed09bef2db9b64d80`), from R0's dev shard. No `work.tar`, no shard, no test file. Limit: 1 h from boot. If the limit comes before item 2 ends, the operator stops the script, copies what it printed, runs the Drive check and deletes the runtime; nothing is decided, and it goes back as a BLOQUEIO with the partial output. Never at the same time as another runtime of this plan (two at once have never run).
  - **What it prints,** from a script written for the occasion and kept in the handover folder with its sha256 (not committed, as the checkpoint decoder of 2026-12-04):
    1. **The source's wiring:** load the archive's graph with `tf.compat.v1` and list, in graph order, each convolution with the variable it reads, its padding and strides; each normalization with its four variables and its epsilon; each activation, maximum and pooling op with its constants; and the order of the graph's variable and trainable-variable collections (the order the notebook's `set_weights(get_weights())` used).
    2. **The source's own numbers:** for 32 windows of 12,400 samples of the wav, scaled to ±1 as notebook cell 4 does, the archive's log-mel tensor that feeds the first convolution and its final embedding. On that log-mel: the clean embedding (`torch_embedding` on `load_arrays`, no export) against the archive's embedding, and the upstream embedding ONNX against it. Then a third number: the clean layers with the archive's arrays copied by position, as the notebook's `set_weights(get_weights())` does (the archive's variables in the order the hub layer lists them, trainable ones first ‡, and also in the order of the archive's global collection that item 1 printed, whether or not the shapes fit the first order; an order whose shapes do not fit is written as such), against the upstream ONNX. Each order tried is written.
  - **What it decides:**
    - **On and off:** on = at most 1e-3 from the reference, off = over 1e-1. A faithful copy can land just over 1e-4 (the notebook's cell 24 measured 1.06e-4 for its own copy), and C2 was 29, so a number between the two lines is "any other result".
    - **clean off, upstream on** (the clean embedding off from the archive's, the upstream one on): a bug in `clean_chain.py`. The wiring of item 1 shows where. The fix is an F-xx with a local test that pins that wiring (the variable read by each layer, written into the test as the archive's names and shapes are), then step 2 once more at the new SHA, before T27, with the owner's yes to its CPU runtime (≈ 1.5–2.1 h from boot, ≈ 2.4–3.0 h with a control pass [derived: step 2's 2.22 h from found, less the control pass's 0.91 h, plus 0.15–0.81 h to attach]).
    - **clean on, upstream off, the copy by position on** (that one on against the upstream file): the upstream file is the notebook's copy by position, which differs from the archive's own wiring. The notebook and the archive are Apache 2.0, so the fix is an F-xx that builds by position, with a local test that pins that order, then step 2 once more as above.
    - **clean on, upstream off, the copy by position off under every order item 2 scored with fitting shapes, and the order of the global collection had them (not only under the ‡ guess):** the upstream file is neither the archive's function nor the notebook's copy, so no drop-in clean file can come from the Apache 2.0 sources. The Fail is final, and the finding, with its numbers, is written here and in RESULTS (T28).
    - **any other result, or the graph does not load:** write the numbers and stop; BLOQUEIO to the planner.
  - **Rules:** step 2's Fail stays in this record. A fix may use only what item 1 and the notebook show; no array, constant or name is read out of the upstream files, and every variant tried is written here. Step 2 runs at most once more; its result is written next to the first, the last one written before T27 is the one T27 follows, and a second Fail is final. If that second step 2 passes, the dated notes of 2026-12-05 in T27 step 1b, T28's `RESULTS.md` line and T29's release note get a new dated note before T27; until then they hold.
  - **Colab:** 0 h of T4. ≈ 0.4–1.0 h of CPU runtime from boot ‡: the attach 0.15–0.81 h [run: block D; step 2], the toolchain 1 min 21 s [run: step 2], the script and the copies ≈ 0.2 h ‡. Outside blocks 1 and 2: the owner's approval (D4).
  - **Published (2026-12-05):** T29 step 2's record (no clean chain), its carry into T27, T28 and the release note, and step 4's text were published as `92b81dc` on `origin/main`; CI run 47525445941 passed on Python 3.11 and 3.13. Step 4 has not run.
- **Step 4 record (2026-12-14). Fail (final): no clean chain.** [run: step 4's handover files (`t29_step4.py` sha256 `0e7edacf35e830a764177989e6b93431ced669abdbc154553ce2437b13b93f22`, `step4.log` `54241c60ba328f5c5f216963a3ee38459b2ebeade0541f47108816628f4a91e1`, `cv26_stats.txt` `e91539eb0a0f07cf6a5e161ea9d07a0f0b3a99e59cf630aee9c6a19f734f0d8f`, `versions.txt` `3f76efe42fd72b08938fd78f1f34d511cd0ec92b881248b43f7eded04b52623c`, `memlog.txt` `6eb641a4344bef870b9406f11251f58cca502b44cf9ba1cf7bdb50b34b1cac56`, and `SHA256SUMS`) in `MyDrive/ww-v2/clean-chain/step4/` and local scratch]
  - **Runtime:** one Colab CPU runtime, flow B: Python 3.13.18, numpy 2.4.6, torch 2.14.1+cpu, onnx 1.23.2, onnxruntime 1.32.0, tensorflow 2.21.0, tensorflow-hub 0.16.1, tf-keras 2.21.0, openwakeword 0.6.0, soundfile 0.14.0, scipy 1.16.3; code `057c933`. Runtime deleted after the Drive check; `list_runtimes` empty.
  - **Inputs verified:** archive `1,336,273 B`, sha256 `0f626c42009c1eb916401b7b2800229a211e43100115bc591b9afbf1b60da27f`; `check_dev.wav` `2,274,926 B`, sha256 `4627b407f13e49d59ad5aa7739dfcffa4dd96bc1822de75ed09bef2db9b64d80` (`1,137,441` samples, `71.090 s`). All 6 files in `MyDrive/ww-v2/clean-chain/step4/` matched by Drive `size` and `sha256Checksum`, and locally by `sha256sum -c SHA256SUMS`.
  - **Item 1 (source wiring):** `tags=[]` (`default` signature, 892 ops under `embeddings_apply_default/`, 96 global variables in layer order `ZeroMeanConv2d`, `BatchNorm`, `Conv`..`Conv_18`, `BatchNorm_1`..`BatchNorm_18`, epsilon `1e-3`, `Mul(0.2)` + `Maximum` + `Maximum(-0.4)`); `tags=['train']` has 58 trainable + 38 non-trainable = 96.
  - **Item 2 (32 windows × 12,400 samples on archive log-mel `ExpandDims:0` `(32, 76, 32, 1)`):**
    - `clean torch_embedding` vs archive TF1: `max_diff = 4.577637e-05`, `mean_diff = 7.285072e-06` (**ON**, `<= 1e-3`).
    - `upstream ONNX` vs archive TF1: `max_diff = 1.530969e+01`, `mean_diff = 1.961900e+00` (**OFF**, `> 1e-1`).
    - `clean torch_embedding` vs `upstream ONNX`: `max_diff = 1.530967e+01` (**OFF**, `> 1e-1`).
    - Copy-by-position: `hub.KerasLayer(trainable=False).get_weights()`, `hub.KerasLayer(trainable=True).get_weights()`, and `global_variables(tags=[])` all have `len=96`, `shape_mismatches=0` vs `kmodel.weights` — with zero-mean k0: `0.000000e+00` (**ON**) vs archive and `1.530969e+01` (**OFF**) vs upstream ONNX (without zero-mean: `3.441029e+01` OFF vs upstream ONNX, `3.236265e+01` OFF vs archive). `trainable_first(tags=['train'] trainable + non_trainable)` has `shape_mismatches=74` vs `kmodel.weights` and `shape_mismatches=0` vs `kmodel(trainable_weights + non_trainable_weights)`, giving the same `0.000000e+00` (**ON**) vs archive and `1.530969e+01` (**OFF**) / `3.441029e+01` (**OFF**) vs upstream ONNX.
  - **Verdict (step 4 case 3):** **"no clean chain" is final.** The upstream `embedding_model.onnx` is neither the archive's graph nor a copy by position of its weights; T27 runs on the upstream feature files.
  - **Hours:** `0.352 h` (`1,268.8 s`) of CPU runtime from boot, counted apart from T4 hours.
- **Acceptance:**
  - [x] `tests/test_clean_chain.py` passes locally and in CI (numpy only), including the clean-room test and the archive constants. (`45f344b`: `35 passed` locally, Python 3.12.3, 2026-12-05; CI run 47499877442 passed on Python 3.11 and 3.13.)
  - [x] The archive matched its size and sha256 in the runtime. (`origem ok`, step 2's record.)
  - [ ] The four clean files have the upstream input names and the same input and output shapes (session metadata), and `SHA256SUMS` lists them. (Step 2: yes for the ONNX pair, and `SHA256SUMS` lists the four; the TFLite pair was not compared, as no upstream TFLite file was on the runtime. Not needed after the Fail.)
  - [x] C1, C2 and C4 are written with their numbers, and each passes or fails by the rule above. (C1 pass, C2 over, C4 FAIL.)
  - [x] C5 is written: the element counts and the largest difference, the pick on both sets, and the counts at the pick. (C5 FAIL; the control pass passes.)
  - [x] No test shard, test clip or test report key was opened (`check` and `devcheck` read `val` only). (R0's `work.tar` holds no `_test` file, and `test.tar` was not copied; `check` read only `threshold_from_val` and `patience_from_val` from `report.json`.)
  - [x] The CPU runtime hours are written, apart from the T4 hours. (3.04 h from boot; 2.22 h from found.)
  - [x] Pass or "no clean chain" is written here before T27 starts, and it is not changed after T27. (No clean chain, 2026-12-05.)
- **Not in scope:** retraining; any change to `ww.py`, `export_tflite.py` or `colab/run_all.sh`; reading arrays out of the upstream files; the test; publishing any file (AGENTS.md); the publication task and D5.
- **Test command:** local, `.venv/bin/python -m pytest -q tests/test_clean_chain.py`; on Colab, `grep -E '^C[1-5]' clean_check.log clean_devcheck.log`.
- **Colab:** 0 h of T4. About 1.2–1.6 h ‡ of a CPU runtime, counted apart as block D's are: setup and toolchain 0.2–0.4, build 0.1, the `work.tar` restore 0.1–0.2, the wav and `check` 0.15, `devcheck` ≈ 0.62 † (12.47 h of dev stream × 2.97 min per stream hour, T24's rate on a T4 runtime's CPU; the CPU runtime's `nproc` is not run), curves 0.05–0.15, copies 0.05. A C5 miss adds the control pass, ≈ 0.62 h † more. Dated note (2026-12-05): R0's dev stream is 15.31 h, not 12.47 h, and R0 built it at 192 s per stream hour on a T4 runtime's CPU [run], so `devcheck` and the control pass each take ≈ 0.82 h ‡ at most, not 0.62 h. Step 2 ≈ 1.6–2.0 h ‡ from boot (with about 0.15 h from boot to attach [run: block D]), and ≈ 2.4–2.8 h ‡ with the control pass, which does not fit in the 2 h the owner approved (T29's dated note). So on any C5 miss (`C5 FAIL` or C5's elements), the operator runs the control pass only if T29's approved runtime limit still has room for it (≈ 0.82 h ‡, plus the copies, the Drive check and the delete, ≈ 0.1 h ‡); otherwise it stops before the control pass and asks the owner (BLOQUEIO, with the main pass's numbers), and nothing is written as pass, fail or "no clean chain" until the answer. Outside blocks 1 and 2: needs the owner's approval (D4).
- **Gate:** DONO (the CPU runtime spend)
- **Depends on:** step 1, none; step 2, T24 (R0's `work.tar` on the Drive)

## v2 risks

- **Test leakage.** v1's test stream was already seen. Mitigation: T19 freezes the targets first, choices use dev only, and the test runs twice by plan.
- **Colab CPU.** `feats` took 2h00m42s in T07, and that run did not record `nproc`. Mitigation: the T22 cache, and a runtime with more cores (`run_info.txt` records `nproc` since T14).
- **RAM.** Longer streams: shards of ≤ 8.5 h (T21). The MLS part of R1's speech features grows about 3.7 times (about 137 h against about 37 h ‡); the FLEURS train and LibriSpeech parts do not grow. Dated note (2026-12-05): void, since R1 adds no MLS file (T25); R0's memory finding is T24's F-b.
- **Few MLS readers** in the FA sets (42 train readers in all). Mitigation: the speaker count next to the hours, and Common Voice after O1.
- **The repo is public.** The v2 docs name no other project of the owner. Checks 1–4 run before every push, and the reviewer runs check 5.
- **Upstream licence.** If openWakeWord changes its README licence or answers its licence issues (#313, #338, #346, #348, #357), T15 is read again.
- **Cloning model:** retired upstream, and every clone is watermarked (D3).
- **Training features from the upstream files (R-NC).** R0–R3 compute their features with the upstream files. T29 can show that the clean files give the same numbers, but whether training on the upstream files binds the head under their non-commercial licence is a reading question that no source settles. The owner answered "sim" to the question of whether training may use those features (BLOQUEIO-T29-1, T29), which does not settle the licence reading.

## v2 out of scope

- Re-tuning after a test number is seen; a third test run.
- Publishing any model, clone or dataset (AGENTS.md).
- Real recordings in the repo; any phone run.
- int8 quantization; switching to the clean feature chain, except T27's official pass on the clean files when T29 passes (dated note of 2026-12-04, T29).
- A new word (D2); DiPCo.
