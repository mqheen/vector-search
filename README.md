# HNSW vector search: when does approximate search beat brute force?

I built an HNSW (Hierarchical Navigable Small World) index in Python/NumPy and
benchmarked it against exact brute-force search and the `hnswlib` reference
library. The goal was to find out where approximate search starts paying off,
and what it costs in accuracy.

![Scale benchmark](scale_chart.png)

## What's in here

| File | Purpose |
|---|---|
| `hnsw.py` | HNSW index: layer assignment, insertion, layered greedy search |
| `search.py`, `brute_force.py`, `benchmark_brute.py` | Meaning-based search with sentence embeddings; exact brute-force baseline |
| `embed_data.py` | Embeds 20 Newsgroups posts (all-MiniLM-L6-v2, 384-d) |
| `benchmark_hnsw.py` | HNSW vs brute force on the newsgroup embeddings |
| `scale_benchmark.py` | Same comparison on GloVe-100 at 20K, 50K, 100K, 200K vectors |
| `compare_hnswlib.py` | Runs `hnswlib` on identical data and settings |
| `make_chart.py` | Produces `scale_chart.png` from `scale_results.csv` |

## Setup

- Metric: cosine similarity (vectors normalized, so dot product).
- Recall@10: the fraction of the true top 10 (from exact search) that HNSW returns.
- Queries are held out and never inserted into the index. 200 queries per run.
- HNSW parameters: M=16, ef_construction=100; `ef` (search width) varied 10-200.
- Timing: seconds per query on one laptop (MacBook Air, Apple Silicon, Python 3.9).
  My implementation's timings are the best of 3 passes; `hnswlib` timings
  (single thread) come from one pass, so treat that comparison as approximate.

## Results

### 1. Small collection (17,686 newsgroup posts, 384-d)

Exact brute force (NumPy, `argpartition`): **0.67 ms/query.**

| ef | HNSW recall@10 | HNSW ms/query |
|---|---|---|
| 10 | 0.882 | 0.50 |
| 20 | 0.934 | 0.64 |
| 50 | 0.979 | 1.03 |
| 100 | 0.990 | 1.69 |
| 200 | 0.996 | 3.09 |

At this size, brute force wins. A single NumPy matrix multiply is very fast, and
my pure-Python HNSW only matched it at ef=20 (93% recall).

### 2. Scaling up (GloVe-100, 20K to 200K vectors)

Brute force time grows with collection size (about **6.5 ms/query at 200K**),
while HNSW query time stays nearly flat (see chart, left). Exact numbers for
every size and setting are in `scale_results.csv`. Using ef=50 as an example:

| Vectors | Brute force ms | HNSW ms | HNSW recall@10 |
|---|---|---|---|
| 20,000 | 0.57 | 0.79 | 0.823 |
| 50,000 | 2.45 | 0.86 | 0.754 |
| 100,000 | 2.90 | 0.90 | 0.666 |
| 200,000 | 6.47 | 0.92 | 0.611 |

HNSW overtakes brute force somewhere between 20K and 50K vectors at ef=50.
The exact crossover is uncertain, because the brute-force timings are not
perfectly smooth (the 50K measurement may be noisy). Note also that at a fixed
ef, recall falls as the collection grows: larger collections need a larger ef
to keep accuracy.

### 3. Accuracy at 200K vectors: mine vs `hnswlib`

Brute force is exact (recall 1.0) at about 6.5 ms/query.

| ef | My HNSW recall | My HNSW ms | hnswlib recall | hnswlib ms |
|---|---|---|---|---|
| 10 | 0.376 | 0.29 | 0.531 | 0.11 |
| 20 | 0.493 | 0.46 | 0.641 | 0.17 |
| 50 | 0.611 | 0.92 | 0.763 | 0.37 |
| 100 | 0.712 | 1.62 | 0.845 | 0.39 |
| 200 | 0.793 | 2.90 | 0.901 | 0.74 |

GloVe is a hard dataset for approximate search (even `hnswlib` reaches only
0.90 recall at ef=200), but my implementation trails `hnswlib` by 11-15 points
of recall at every setting.

## Takeaways

- Brute force is the right choice for small collections; HNSW pays off as the
  collection grows, and raising `ef` trades speed for recall.
- A speed number means little without recall. HNSW at 200K looked "22x faster"
  than brute force at ef=10, but it only found 38% of the true neighbors.
- Baselines matter. My first brute-force baseline sorted every score, which made
  HNSW look 2-3x faster than it really was; switching to `argpartition`
  reversed the result on the small collection.

## Open question / next step

My index picks each node's neighbors by simply taking the closest ones, whereas
`hnswlib` uses the neighbor-selection heuristic from the HNSW paper. I suspect
this explains the recall gap, but I haven't tested it yet.

## Reproduce

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python embed_data.py            # embed the newsgroup posts
python benchmark_hnsw.py        # experiment 1

curl -L -O http://ann-benchmarks.com/glove-100-angular.hdf5
python scale_benchmark.py       # experiment 2 (slow: the 200K index takes ~7 min to build)
python compare_hnswlib.py       # experiment 3
python make_chart.py
```