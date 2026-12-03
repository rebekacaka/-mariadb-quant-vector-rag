"""Unit tests for ``quantrag.vector_file``: the committed snapshot of passage vectors.

They check, without a database or the model, that a snapshot reads back byte for byte, that the
file is deterministic, and that the loader refuses a snapshot written for other passages, of
another size or of the wrong vector length, instead of attaching vectors to the wrong passages.

Usage: .venv/bin/python -m pytest tests/test_vector_file.py -v
"""

import gzip
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

from quantrag.vector_file import (DIMENSIONS, VECTOR_BYTES, read_snapshot, texts_digest,
                                  write_snapshot)

TEXTS = ["Value at risk > Introduction\n\nA risk measure.", "Yield curve > Shape\n\nUsually up."]


def vector(seed: float) -> bytes:
    return struct.pack(f"<{DIMENSIONS}f", *[seed + i / 1000 for i in range(DIMENSIONS)])


def paths(tmp_path: Path) -> Tuple[str, str]:
    return str(tmp_path / "v.f32.gz"), str(tmp_path / "v.json")


def test_round_trip_is_byte_exact(tmp_path: Path) -> None:
    vectors = [vector(0.1), vector(-0.2)]
    write_snapshot(vectors, TEXTS, *paths(tmp_path))
    assert read_snapshot(TEXTS, *paths(tmp_path)) == vectors


def test_same_vectors_give_the_same_file(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    write_snapshot([vector(0.3), vector(0.4)], TEXTS, *paths(first))
    write_snapshot([vector(0.3), vector(0.4)], TEXTS, *paths(second))
    for name in ("v.f32.gz", "v.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_other_passage_texts_are_refused(tmp_path: Path) -> None:
    write_snapshot([vector(0.1), vector(0.2)], TEXTS, *paths(tmp_path))
    with pytest.raises(ValueError, match="other passage texts"):
        read_snapshot([TEXTS[0], TEXTS[1] + " changed"], *paths(tmp_path))


def test_a_different_passage_count_is_refused(tmp_path: Path) -> None:
    write_snapshot([vector(0.1), vector(0.2)], TEXTS, *paths(tmp_path))
    with pytest.raises(ValueError, match="2 vectors, the corpus has 3"):
        read_snapshot(TEXTS + ["Third"], *paths(tmp_path))


def test_a_truncated_vector_file_is_refused(tmp_path: Path) -> None:
    vectors_path, manifest_path = paths(tmp_path)
    write_snapshot([vector(0.1), vector(0.2)], TEXTS, vectors_path, manifest_path)
    with gzip.open(vectors_path, "wb") as f:
        f.write(vector(0.1) + vector(0.2)[:-4])
    with pytest.raises(ValueError, match="bytes, expected"):
        read_snapshot(TEXTS, vectors_path, manifest_path)


def test_writing_a_vector_of_the_wrong_length_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=f"expected {VECTOR_BYTES}"):
        write_snapshot([vector(0.1), b"\x00" * 8], TEXTS, *paths(tmp_path))


def test_moving_text_between_passages_changes_the_digest() -> None:
    assert texts_digest(["ab", "c"]) != texts_digest(["a", "bc"])


def test_manifest_records_model_and_count(tmp_path: Path) -> None:
    write_snapshot([vector(0.1), vector(0.2)], TEXTS, *paths(tmp_path))
    manifest = json.loads(Path(paths(tmp_path)[1]).read_text(encoding="utf-8"))
    keys: List[str] = sorted(manifest)
    assert keys == ["count", "dimensions", "format", "model", "texts_sha256"]
    assert manifest["count"] == 2 and manifest["dimensions"] == DIMENSIONS


def test_ingest_imports_without_the_model() -> None:
    # `make setup-sql` runs quantrag.ingest with PyMySQL only: importing it must not load the model code
    code = ("import sys, quantrag.ingest; "
            "print(any(m in sys.modules for m in ('sentence_transformers', 'torch')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
