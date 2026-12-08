import time
import numpy as np
from hnsw import HNSW

vectors = np.load("vectors.npy")

# Hold out 200 documents as test queries (they are NOT put in the index)
rng = np.random.default_rng(0)
ids = rng.permutation(len(vectors))
query_ids, index_ids = ids[:200], ids[200:]
queries = vectors[query_ids]
data = np.ascontiguousarray(vectors[index_ids])
K = 10

# Exact answers from brute force
# Exact answers from brute force (fast version: no full sort)
def brute_search(q, k=K):
    scores = data @ q
    return np.argpartition(scores, -k)[-k:]

start = time.perf_counter()
bf_results = [brute_search(q) for q in queries]
brute_ms = (time.perf_counter() - start) / len(queries) * 1000
truth = [set(r.tolist()) for r in bf_results]
print(f"Brute force: {brute_ms:.3f} ms/query")

index = HNSW(M=16, ef_construction=100)
t0 = time.perf_counter()
index.build(data)
print(f"Build time: {time.perf_counter() - t0:.1f} s")

for ef in [10, 20, 50, 100, 200]:
    start = time.perf_counter()
    results = [index.search(q, k=K, ef=ef) for q in queries]
    ms = (time.perf_counter() - start) / len(queries) * 1000
    hits = sum(len(t & set(r)) for t, r in zip(truth, results))
    recall = hits / (K * len(queries))
    print(f"ef={ef:<4} recall@{K}={recall:.3f}   {ms:.3f} ms/query")

print(f"\nBrute force baseline: {brute_ms:.3f} ms/query")