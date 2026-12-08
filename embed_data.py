from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
import numpy as np
import json

data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
texts = [t.strip()[:500] for t in data.data if len(t.strip()) > 50]
print(len(texts), "documents")

model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.enco99de(
    texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
)

np.save("vectors.npy", vectors)
json.dump(texts, open("texts.json", "w"))
print("Saved", vectors.shape)