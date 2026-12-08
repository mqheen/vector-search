import csv
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("scale_results.csv")))
for r in rows:
    r["n"] = int(r["n"])
    r["recall"] = float(r["recall"])
    r["ms"] = float(r["ms_per_query"])

sizes = sorted({r["n"] for r in rows})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Left: how query time grows as the collection grows
ax = axes[0]
brute = [next(r["ms"] for r in rows if r["n"] == n and r["method"] == "brute") for n in sizes]
ax.plot(sizes, brute, "o-", label="Brute force (exact)")
for ef in ("20", "50", "100"):
    ys = [
        next(r["ms"] for r in rows
             if r["n"] == n and r["method"] == "hnsw" and r["ef"] == ef)
        for n in sizes
    ]
    ax.plot(sizes, ys, "o-", label=f"HNSW ef={ef}")
ax.set_xlabel("Number of vectors")
ax.set_ylabel("Time per query (ms)")
ax.set_title("Query time vs collection size")
ax.legend()
ax.grid(alpha=0.3)

# Right: the accuracy/speed tradeoff at the largest size
ax = axes[1]
big = max(sizes)
hn = sorted(
    [r for r in rows if r["n"] == big and r["method"] == "hnsw"],
    key=lambda r: r["ms"],
)
ax.plot([r["ms"] for r in hn], [r["recall"] for r in hn], "o-", label="HNSW (varying ef)")
for r in hn:
    ax.annotate(f"ef={r['ef']}", (r["ms"], r["recall"]),
                textcoords="offset points", xytext=(5, -12), fontsize=8)
bf = next(r for r in rows if r["n"] == big and r["method"] == "brute")
ax.plot(bf["ms"], 1.0, "s", markersize=9, label="Brute force (exact)")
# hnswlib reference results, measured with compare_hnswlib.py at 200,000 vectors
if big == 200_000:
    ref = [(0.107, 0.531, 10), (0.173, 0.641, 20), (0.372, 0.763, 50),
           (0.391, 0.845, 100), (0.736, 0.901, 200)]
    ax.plot([r[0] for r in ref], [r[1] for r in ref], "^--", label="hnswlib (reference)")

ax.set_xlabel("Time per query (ms)")
ax.set_ylabel("Recall@10")
ax.set_title(f"Accuracy vs speed at {big:,} vectors")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("scale_chart.png", dpi=150)
print("Saved scale_chart.png")