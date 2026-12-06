"""Unit tests for the pure parts of ``quantrag.onnx_embedding`` and for ``choose_embedder``.

Neither onnxruntime nor the model is needed: pooling, the checksum check and the embedder choice
are plain Python.

Usage: .venv/bin/python -m pytest tests/test_onnx_embedding.py -v
"""

import hashlib
import math
from pathlib import Path

import pytest

from quantrag.onnx_embedding import checked, cls_normalized, file_sha256
from quantrag.search_args import choose_embedder, parse_args


def test_cls_vector_is_scaled_to_length_one() -> None:
    vector = cls_normalized([3.0, 4.0])
    assert vector == pytest.approx([0.6, 0.8])
    assert math.sqrt(sum(x * x for x in vector)) == pytest.approx(1.0)


def test_a_zero_vector_is_refused() -> None:
    with pytest.raises(ValueError):
        cls_normalized([0.0, 0.0, 0.0])


def test_checksum_of_a_file(tmp_path: Path) -> None:
    path = tmp_path / "model.onnx"
    path.write_bytes(b"weights")
    assert file_sha256(str(path)) == hashlib.sha256(b"weights").hexdigest()


def test_a_file_with_the_expected_checksum_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_bytes(b"{}")
    assert checked(str(path), hashlib.sha256(b"{}").hexdigest()) == str(path)


def test_a_changed_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "model.onnx"
    path.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="model.onnx"):
        checked(str(path), hashlib.sha256(b"weights").hexdigest())


def test_auto_prefers_sentence_transformers_when_installed() -> None:
    assert choose_embedder("auto", True) == "sentence-transformers"
    assert choose_embedder("auto", False) == "onnx"


def test_an_explicit_embedder_is_kept() -> None:
    assert choose_embedder("onnx", True) == "onnx"
    assert choose_embedder("sentence-transformers", False) == "sentence-transformers"


def test_embedder_flag_defaults_to_auto() -> None:
    assert parse_args(["what", "is", "risk"]).embedder == "auto"
    assert parse_args(["--embedder", "onnx", "what", "is", "risk"]).embedder == "onnx"


def test_an_unknown_embedder_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        parse_args(["--embedder", "torch", "what", "is", "risk"])
    assert exc.value.code == 2
