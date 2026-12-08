import time
import h5py
import hnswlib
import numpy as np

K = 10
N = 200_000
N_QUERIES = 200
EFS = [10, 20, 50, 100, 200]

f = h5py.File("glove-100-angular.hdf5", "r")
train = f["train"][:].astype(np.float32)
test = f["test"][:N_QUERIES].astype(np.float32)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


train, queries = normalize(train), normalize(test)

# Same random subset as scale_benchmark.py
order = np.random.default_rng(0).permutation(len(train))
data = np.ascontiguousarray(train[order[:N]])

truth = [set(np.argpartition(data @ q, -K)[-K:].tolist()) for q in queries] 
print("exact answers computed, building hnswlib index...", flush=True)

index = hnswlib.Index(space="cosine", dim=data.shape[1])
index.init_index(max_elements=N, ef_construction=100, M=16)
index.set_num_threads(1)  # one thread, so the comparison with your code is fair
t0 = time.perf_counter()
index.add_items(data)
print(f"hnswlib build: {time.perf_counter() - t0:.1f} s", flush=True)

for ef in EFS:
    index.set_ef(ef)
    start = time.perf_counter()
    results = [index.knn_query(q[None, :], k=K)[0][0] for q in queries]
    ms = (time.perf_counter() - start) / len(queries) * 1000
    hits = sum(len(t & set(r.tolist())) for t, r in zip(truth, results))
    print(f"ef={ef:<4} recall={hits / (K * len(queries)):.3f}  {ms:.3f} ms/query")

    print("loading data...", flush=True)
f = h5py.File("glove-100-angular.hdf5", "r")