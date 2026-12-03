"""Read and write the committed snapshot of passage vectors, so the corpus loads without the model.

Embedding 5,103 passages needs PyTorch and the embedding model, a large download and most of the
time ``make setup`` takes. Someone who only wants the SQL tutorial does not need either: the
vectors are fixed once the corpus and the chunking are fixed. So the vectors that are in our
database are committed as a snapshot, and ``python -m quantrag.ingest --vectors`` loads them
instead of computing them (``make setup-sql``).

The snapshot is two files:

- ``data_quant/chunk_vectors.f32.gz``: every passage's vector, in load order (articles in the order
  of ``data_quant/pages.jsonl``, passages in order within each article), each as 384 little-endian
  32-bit floats, 1,536 bytes. That is exactly MariaDB's binary ``VECTOR(384)`` value, so a vector
  is bound as it is, with no conversion through text and no rounding. gzip with a fixed timestamp,
  so the same vectors always give the same file.
- ``data_quant/chunk_vectors.json``: the model, the dimensions, the number of vectors, and a
  SHA-256 digest of the passage texts they belong to. The loader chunks the articles itself and
  refuses the snapshot if the digest or the count differs, so vectors can never be attached to the
  wrong passages, for example after a change to the chunking.

This module holds only the file format and the checks, without a database or the model, so it is
unit tested (``tests/test_vector_file.py``). ``scripts/export_vectors.py`` writes the snapshot from
the database; ``quantrag.ingest`` reads it.

Usage: imported by quantrag.ingest and scripts/export_vectors.py; no command of its own.
"""

import gzip
import hashlib
import json
from typing import Any, Dict, Iterable, List, Sequence

DIMENSIONS = 384
FLOAT_BYTES = 4
VECTOR_BYTES = DIMENSIONS * FLOAT_BYTES          # 1,536 bytes per passage
MODEL_NAME = "BAAI/bge-small-en-v1.5"
VECTORS_FILE = "data_quant/chunk_vectors.f32.gz"
MANIFEST_FILE = "data_quant/chunk_vectors.json"


def texts_digest(texts: Iterable[str]) -> str:
    """SHA-256 over the passage texts in order; each is prefixed by its byte length, so moving text
    from one passage to the next changes the digest."""
    digest = hashlib.sha256()
    for text in texts:
        data = text.encode("utf-8")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


def manifest_for(texts: Sequence[str]) -> Dict[str, Any]:
    return {"model": MODEL_NAME, "dimensions": DIMENSIONS, "count": len(texts),
            "format": "float32 little-endian, gzip", "texts_sha256": texts_digest(texts)}


def write_snapshot(vectors: Sequence[bytes], texts: Sequence[str],
                   vectors_path: str = VECTORS_FILE, manifest_path: str = MANIFEST_FILE) -> None:
    if len(vectors) != len(texts):
        raise ValueError(f"{len(vectors)} vectors for {len(texts)} passages")
    for number, vector in enumerate(vectors):
        if len(vector) != VECTOR_BYTES:
            raise ValueError(f"vector {number} has {len(vector)} bytes, expected {VECTOR_BYTES}")
    # mtime=0: the gzip header carries no time, so the same vectors give a byte-identical file
    with open(vectors_path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        for vector in vectors:
            f.write(vector)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_for(texts), f, indent=2)
        f.write("\n")


def read_snapshot(texts: Sequence[str], vectors_path: str = VECTORS_FILE,
                  manifest_path: str = MANIFEST_FILE) -> List[bytes]:
    """The vectors for ``texts`` (the passages as the loader cut them), after checking that the
    snapshot was written for exactly these passages. Raises ValueError saying what differs."""
    with open(manifest_path, encoding="utf-8") as f:
        manifest: Dict[str, Any] = json.load(f)
    if manifest.get("dimensions") != DIMENSIONS:
        raise ValueError(f"snapshot has {manifest.get('dimensions')} dimensions, expected {DIMENSIONS}")
    if manifest.get("count") != len(texts):
        raise ValueError(f"snapshot has {manifest.get('count')} vectors, the corpus has "
                         f"{len(texts)} passages")
    if manifest.get("texts_sha256") != texts_digest(texts):
        raise ValueError("snapshot was written for other passage texts (chunking or corpus "
                         "changed); load without --vectors to embed them")
    with gzip.open(vectors_path, "rb") as f:
        data = f.read()
    if len(data) != len(texts) * VECTOR_BYTES:
        raise ValueError(f"vector file has {len(data)} bytes, expected {len(texts) * VECTOR_BYTES}")
    return [data[i:i + VECTOR_BYTES] for i in range(0, len(data), VECTOR_BYTES)]
