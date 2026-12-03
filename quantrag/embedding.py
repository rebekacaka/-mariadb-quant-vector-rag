from typing import Iterable, List

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def embed(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    return model.encode(texts, normalize_embeddings=True)


def to_vector_text(vector: Iterable[float]) -> str:
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


if __name__ == "__main__":
    model = load_model()
    vectors = embed(model, ["What is implied volatility?"])
    print(len(vectors[0]))          # expected: 384
    print(model.max_seq_length)