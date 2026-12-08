import time
import numpy as np

vectors = np.load("vectors.npy")

# Pick 200 random documents to use as test queries
rng = np.random.default_rng(0)
query_ids = rng.choice(len(vectors), size=200, replace=False)
queries = vectors[query_ids]


def search(query_vec, k=10):
    scores = vectors @ query_vec
    return np.argsort(scores)[::-1][:k]


search(queries[0])  # warm-up run, not timed

start = time.perf_counter()
for q in queries:
    search(q)
elapsed = time.perf_counter() - start

print(f"Average per query: {elapsed / len(queries) * 1000:.3f} ms")