import json
import numpy as np
from sentence_transformers import SentenceTransformer

vectors = np.load("vectors.npy")          # shape (17886, 384)
texts = json.load(open("texts.json"))
model = SentenceTransformer("all-MiniLM-L6-v2")


def search(query_vec, k=5):
    scores = vectors @ query_vec          # score all 17,886 documents at once
    top = np.argsort(scores)[::-1][:k]    # sort best-to-worst, keep the first k
    return top


query = "problems with my car engine"
q = model.encode([query], normalize_embeddings=True)[0]

for i in search(q):
    print(texts[i][:150].replace("\n", " "))
    print("---")