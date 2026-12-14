"""Audita os JSONs publicados em `results/jabuti-v2/` contra uma allow-list fechada (T28).

Falha em qualquer chave ou valor `str` fora dos rótulos esperados e em qualquer lista com inteiros
(como uma lista de leitores ou IDs numéricos vazados).

Roda com `.venv/bin/python -m pytest -q tests/test_results.py`.
"""
import glob
import json
import os
import re

import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(RAIZ, "results", "jabuti-v2")

# Vozes válidas derivadas do código (nunca dos JSONs lidos).
import sys  # noqa: E402

sys.path.insert(0, RAIZ)
import ww  # noqa: E402

ALLOWED_VOICES = frozenset(
    [f"kokoro:{v}" for split in ww.KOKORO.values() for v in split]
    + [f"piper:{v}" for v in ww.PIPER]
)
ALLOWED_SOURCES = frozenset({"fleurs", "mls", "musan", "tts", "common_voice"})
ALLOWED_MODEL_FILES = frozenset(
    {
        "jabuti.onnx",
        "melspectrogram.onnx",
        "embedding_model.onnx",
        "jabuti_head.tflite",
        "melspectrogram_1760.tflite",
        "embedding_model.tflite",
    }
)
ALLOWED_KEYS = frozenset(
    {
        # report.json
        "threshold_from_val",
        "patience_from_val",
        "val_at_pick",
        "recall_at_fa",
        "val_curves",
        "shards_sha256",
        "head_sha256",
        "onnx_sha256",
        "splits",
        "test_streaming_official",
        "test_curves_batch",
        "extra_streams",
        "val",
        "test",
        "fa<=0.5",
        "fa<=1.0",
        "thr",
        "patience",
        "recall",
        "recall_lo",
        "recall_hi",
        "recall_by_voice",
        "recall_by_voice_unavailable",
        "worst_voice",
        "fa_per_h",
        "fa_per_h_lo",
        "fa_per_h_hi",
        "listen_h",
        "fa_by_source",
        "fa_real_speech",
        "fa_tts_sentences",
        "hard_neg_fired",
        "n_pos",
        "n_hard_neg",
        "n_sent",
        "hours",
        "n",
        "hits",
        "lo",
        "hi",
        "alarms",
        "speakers",
        "batch",
        "streaming_official",
        # bench.json
        "blocks",
        "p50_ms",
        "p95_ms",
        "mean_ms",
        "rtf",
        "threads",
        "head_params",
        "bytes",
        # wake.json
        "format",
        "sample_rate",
        "block_samples",
        "head",
        "melspec",
        "embedding",
        "threshold",
        "warmup_blocks",
        "phrase",
        "sha256",
    }
)
ALLOWED_VALUES = frozenset({"openwakeword-onnx/1", "Jabuti"})

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SHARD_RE = re.compile(r"^stream_(val|test|fixture)_[0-9a-f]{12}_[0-9]+\.npz$")
CLONE_RE = re.compile(r"^clone_(val|test|fixture)_[0-9]+$")


def _is_allowed_key(key: str) -> bool:
    return (
        key in ALLOWED_KEYS
        or key in ALLOWED_SOURCES
        or key in ALLOWED_VOICES
        or key in ALLOWED_MODEL_FILES
        or bool(SHARD_RE.fullmatch(key))
        or bool(CLONE_RE.fullmatch(key))
    )


def _is_allowed_str_value(val: str) -> bool:
    return (
        val in ALLOWED_VALUES
        or val in ALLOWED_SOURCES
        or val in ALLOWED_VOICES
        or val in ALLOWED_MODEL_FILES
        or bool(SHA256_RE.fullmatch(val))
        or bool(CLONE_RE.fullmatch(val))
    )


def validate_result_json(obj, path: str = "$") -> None:
    """Valida recursivamente qualquer estrutura JSON de resultado v2."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"{path}: chave não-string {k!r}"
            assert _is_allowed_key(k), f"{path}: chave fora da allow-list: {k!r}"
            validate_result_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        assert not any(
            isinstance(x, int) and not isinstance(x, bool) for x in obj
        ), f"{path}: lista contém inteiro(s), proibido para evitar vazamento de IDs"
        for idx, item in enumerate(obj):
            validate_result_json(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        assert _is_allowed_str_value(obj), f"{path}: valor string fora da allow-list: {obj!r}"
    elif isinstance(obj, (int, float, bool)) or obj is None:
        pass
    else:
        raise AssertionError(f"{path}: tipo inesperado {type(obj).__name__}")


def test_committed_result_jsons_exist_and_match_allowlist():
    json_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*", "*.json")))
    rels = [os.path.relpath(p, RESULTS_DIR) for p in json_files]
    assert rels == [
        "final/bench.json",
        "final/report.json",
        "final/wake.json",
        "r0/bench.json",
        "r0/report.json",
        "r0/wake.json",
    ]
    for path in json_files:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        validate_result_json(data, os.path.relpath(path, RESULTS_DIR))


def test_committed_hashes_and_shards_match_r0():
    r0_rep = json.load(open(os.path.join(RESULTS_DIR, "r0", "report.json"), encoding="utf-8"))
    fn_rep = json.load(open(os.path.join(RESULTS_DIR, "final", "report.json"), encoding="utf-8"))
    fn_wake = json.load(open(os.path.join(RESULTS_DIR, "final", "wake.json"), encoding="utf-8"))

    assert fn_rep["shards_sha256"] == r0_rep["shards_sha256"]
    assert fn_rep["onnx_sha256"] == r0_rep["onnx_sha256"] == fn_wake["sha256"]["jabuti.onnx"]
    assert fn_rep["threshold_from_val"] == fn_wake["threshold"] == r0_rep["threshold_from_val"]
    assert fn_rep["patience_from_val"] == fn_wake["patience"] == r0_rep["patience_from_val"]


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"unexpected_key": 1},
        {"val_at_pick": {"worst_voice": "common_voice_speaker_1234"}},
        {"leaked_ids": [101, 202, 303]},
        {"splits": {"val": {"mls": [42]}}},
        {"splits": {"val": {"mls": {"client_id_abc": 1}}}},
    ],
)
def test_validate_result_json_rejects_disallowed_labels_and_int_lists(bad_payload):
    with pytest.raises(AssertionError):
        validate_result_json(bad_payload)
