import csv
import time
import h5py
import numpy as np
from hnsw import HNSW

K = 10
N_QUERIES = 200
SIZES = [20_000, 50_000, 100_000, 200_000]
EFS = [10, 20, 50, 100, 200]

f = h5py.File("glove-100-angular.hdf5", "r")
train = f["train"][:].astype(np.float32)
test = f["test"][:N_QUERIES].astype(np.float32)


def normalize(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


train = normalize(train)
queries = normalize(test)

rng = np.random.default_rng(0)
order = rng.permutation(len(train))


def best_time_ms(fn, repeats=3):
    """Run fn a few times and keep the fastest, to reduce timing noise."""
    best = None
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        t = (time.perf_counter() - start) / len(queries) * 1000
        best = t if best is None else min(best, t)
    return best


def save_csv(rows):
    with open("scale_results.csv", "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["n", "method", "ef", "recall", "ms_per_query"])
        w.writerows(rows)


rows = []
for n in SIZES:
    data = np.ascontiguousarray(train[order[:n]])
    print(f"\n=== N = {n} ===", flush=True)

    def brute(q):
        return np.argpartition(data @ q, -K)[-K:]

    brute_ms = best_time_ms(lambda: [brute(q) for q in queries])
    truth = [set(brute(q).tolist()) for q in queries]
    print(f"brute force: {brute_ms:.3f} ms/query", flush=True)
    rows.append([n, "brute", "", 1.0, brute_ms])

    index = HNSW(M=16, ef_construction=100)
    t0 = time.perf_counter()
    index.build(data)
    print(f"build: {time.perf_counter() - t0:.1f} s", flush=True)

    for ef in EFS:
        ms = best_time_ms(lambda: [index.search(q, k=K, ef=ef) for q in queries])
        results = [index.search(q, k=K, ef=ef) for q in queries]
        hits = sum(len(t & set(r)) for t, r in zip(truth, results))
        recall = hits / (K * len(queries))
        print(
            f"ef={ef:<4} recall={recall:.3f}  {ms:.3f} ms/query  "
            f"({brute_ms / ms:.2f}x vs brute)",
            flush=True,
        )
        rows.append([n, "hnsw", ef, recall, ms])

    save_csv(rows)  # saved after every size, so partial results are kept

print("\nDone. Results saved to scale_results.csv")