"""Turn text into vectors with the embedding model ``BAAI/bge-small-en-v1.5``.

An embedding is a list of numbers that a model computes from a text; texts with similar meaning
get vectors that point in similar directions. This model gives 384 numbers per text, which is
why the database column is ``VECTOR(384)``. It runs locally on a CPU, needs no API key, and reads
at most 512 tokens of a text: anything longer is cut off without a warning.

- ``load_model()`` loads the model, downloading it to the Hugging Face cache on first use.
- ``embed(model, texts)`` encodes a list of texts in one batch. ``normalize_embeddings=True``
  scales every vector to length 1, so cosine distance compares direction only.
- ``to_vector_text(vector)`` writes a vector as ``"[0.1,-0.2,...]"``, the text format that
  MariaDB's ``VEC_FromText()`` converts into the binary VECTOR type.

Questions are embedded with an instruction prefix (``quantrag.search.QUERY_PREFIX``) and passages
without one, as the model card recommends for retrieval.

sentence-transformers (and with it PyTorch) is imported only inside ``load_model()``, so this
module, and ``quantrag.search``, can be imported where PyTorch is not installed. There
``quantrag.onnx_embedding`` computes the same vectors (``make search-light``).

Usage: .venv/bin/python -m quantrag.embedding   (prints 384 and the token limit: the model works)
"""

from typing import TYPE_CHECKING, Iterable, List

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_model() -> "SentenceTransformer":
    # imported here, not at the top: importing it loads PyTorch, which the light setup lacks
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def embed(model: "SentenceTransformer", texts: List[str]) -> np.ndarray:
    return model.encode(texts, normalize_embeddings=True)


def to_vector_text(vector: Iterable[float]) -> str:
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


if __name__ == "__main__":
    model = load_model()
    vectors = embed(model, ["What is implied volatility?"])
    print(len(vectors[0]))          # expected: 384
    print(model.max_seq_length)