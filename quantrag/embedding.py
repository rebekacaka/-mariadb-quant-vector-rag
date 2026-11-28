from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_model():
    return SentenceTransformer(MODEL_NAME)


def embed(model, texts):
    return model.encode(texts, normalize_embeddings=True)


def to_vector_text(vector):
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


if __name__ == "__main__":
    model = load_model()
    vectors = embed(model, ["What is implied volatility?"])
    print(len(vectors[0]))          # expected: 384
    print(model.max_seq_length)