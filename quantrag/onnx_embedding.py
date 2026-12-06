"""Embed a question with the same model, without PyTorch: its ONNX export run by onnxruntime.

``quantrag.embedding`` runs ``BAAI/bge-small-en-v1.5`` through sentence-transformers, which needs
PyTorch. The model's own repository also publishes the same network exported to ONNX
(``onnx/model.onnx``), which the small ``onnxruntime`` library can run on a CPU, with the model's
tokenizer read by the ``tokenizers`` library. That is enough to turn a typed question into the
384 numbers a search needs, so ``make search-light`` works in the light environment of
``make setup-sql``, with no PyTorch.

The steps are the ones sentence-transformers performs for this model (its ``1_Pooling`` and
``sentence_bert_config`` files): tokenize with truncation at 512 tokens, run the network, take the
vector of the first token (``[CLS]`` pooling), and scale it to length 1. ``make onnx-check``
(``quantrag.onnx_check``) compares the result with sentence-transformers for the 60 questions.

Both files are downloaded once into the Hugging Face cache from a fixed revision of the model
repository (the one our sentence-transformers cache holds), and their SHA-256 is checked, so a
changed upload cannot silently change the vectors.

Pure parts (pooling, the checksum check) have unit tests in ``tests/test_onnx_embedding.py``;
onnxruntime, tokenizers and huggingface_hub are imported only when the model is loaded.

Usage: imported by quantrag.search (``--embedder onnx``) and quantrag.onnx_check; no command of its own.
"""

import hashlib
import math
from dataclasses import dataclass
from typing import Any, List, Sequence

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
ONNX_FILE = "onnx/model.onnx"
ONNX_SHA256 = "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"
TOKENIZER_FILE = "tokenizer.json"
TOKENIZER_SHA256 = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
MAX_TOKENS = 512


@dataclass(frozen=True)
class OnnxEmbedder:
    tokenizer: Any          # tokenizers.Tokenizer
    session: Any            # onnxruntime.InferenceSession
    input_names: List[str]


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path: str, expected: str) -> str:
    """``path`` if its SHA-256 is ``expected``; otherwise ValueError naming the file."""
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {expected}")
    return path


def cls_normalized(first_token: Sequence[float]) -> List[float]:
    """The ``[CLS]`` vector scaled to length 1 (cosine distance then compares direction only)."""
    length = math.sqrt(sum(float(x) * float(x) for x in first_token))
    if length == 0:
        raise ValueError("the model returned a zero vector")
    return [float(x) / length for x in first_token]


def load_embedder() -> OnnxEmbedder:
    # imported here so the rest of the project, and its unit tests, never need these libraries
    import onnxruntime  # type: ignore[import-untyped]
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    onnx_path = checked(hf_hub_download(MODEL_NAME, ONNX_FILE, revision=MODEL_REVISION), ONNX_SHA256)
    tokenizer_path = checked(hf_hub_download(MODEL_NAME, TOKENIZER_FILE, revision=MODEL_REVISION),
                             TOKENIZER_SHA256)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    session = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    return OnnxEmbedder(tokenizer, session, [i.name for i in session.get_inputs()])


def embed_onnx(embedder: OnnxEmbedder, texts: Sequence[str]) -> List[List[float]]:
    """One text at a time, so no padding is needed and each result is exactly that text's vector."""
    import numpy as np

    vectors: List[List[float]] = []
    for text in texts:
        encoding = embedder.tokenizer.encode(text)
        feed = {"input_ids": np.array([encoding.ids], dtype=np.int64),
                "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
                "token_type_ids": np.array([encoding.type_ids], dtype=np.int64)}
        hidden = embedder.session.run(None, {k: v for k, v in feed.items() if k in embedder.input_names})
        vectors.append(cls_normalized(hidden[0][0][0]))
    return vectors
