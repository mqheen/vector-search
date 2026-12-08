import heapq
import math
import random
import numpy as np


class HNSW:
    def __init__(self, M=16, ef_construction=100, seed=42):
        self.M = M                        # max links per node on upper layers
        self.M0 = 2 * M                   # max links per node on the bottom layer
        self.ef_construction = ef_construction
        self.level_mult = 1.0 / math.log(M)
        self.rng = random.Random(seed)

    def _search_layer(self, q, entry_points, ef, layer):
        """Walk one layer, return the ef closest nodes found as (distance, node)."""
        visited = set(entry_points)
        candidates = []   # min-heap: closest unexplored node first
        results = []      # max-heap (negated): worst of the current best at the top
        for ep in entry_points:
            d = 1.0 - float(self.vectors[ep] @ q)
            heapq.heappush(candidates, (d, ep))
            heapq.heappush(results, (-d, ep))

        while candidates:
            d, node = heapq.heappop(candidates)
            if d > -results[0][0]:
                break  # nothing left to explore can beat our current best
            neighbors = [n for n in self.layers[layer][node] if n not in visited]
            if not neighbors:
                continue
            visited.update(neighbors)
            dists = (1.0 - self.vectors[neighbors] @ q).tolist()
            for n, nd in zip(neighbors, dists):
                if len(results) < ef or nd < -results[0][0]:
                    heapq.heappush(candidates, (nd, n))
                    heapq.heappush(results, (-nd, n))
                    if len(results) > ef:
                        heapq.heappop(results)

        return sorted((-negd, n) for negd, n in results)

    def _insert(self, node):
        q = self.vectors[node]
        # Coin flip: how many layers does this node appear in?
        level = int(-math.log(1.0 - self.rng.random()) * self.level_mult)
        while len(self.layers) <= level:
            self.layers.append({})

        if self.entry_point is None:
            for l in range(level + 1):
                self.layers[l][node] = []
            self.entry_point = node
            self.max_level = level
            return

        # Step 1: from the top, hop greedily down to the layer just above ours
        ep = [self.entry_point]
        for l in range(self.max_level, level, -1):
            ep = [self._search_layer(q, ep, 1, l)[0][1]]

        # Step 2: on each layer from ours down to 0, find neighbors and link up
        for l in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(q, ep, self.ef_construction, l)
            max_links = self.M0 if l == 0 else self.M
            neighbors = [n for _, n in found[:max_links]]
            self.layers[l][node] = neighbors
            for n in neighbors:
                self.layers[l][n].append(node)
                if len(self.layers[l][n]) > max_links:
                    nb = self.layers[l][n]
                    d = 1.0 - self.vectors[nb] @ self.vectors[n]
                    keep = np.argsort(d)[:max_links]
                    self.layers[l][n] = [nb[i] for i in keep]
            ep = [n for _, n in found]

        # If this node reached a new highest layer, it becomes the entry point
        if level > self.max_level:
            for l in range(self.max_level + 1, level + 1):
                self.layers[l][node] = []
            self.max_level = level
            self.entry_point = node

    def build(self, vectors):
        self.vectors = vectors
        self.layers = []
        self.entry_point = None
        self.max_level = -1
        for i in range(len(vectors)):
            self._insert(i)
            if i % 2000 == 0:
                print(f"  inserted {i} / {len(vectors)}")

    def search(self, q, k=10, ef=50):
        ep = [self.entry_point]
        for l in range(self.max_level, 0, -1):
            ep = [self._search_layer(q, ep, 1, l)[0][1]]
        found = self._search_layer(q, ep, max(ef, k), 0)
        return [n for _, n in found[:k]]