"""Shortest Path Blitz — exact-integer multi-source Dijkstra.

Reads one case from a file, writes one answer per query to a file.
File locations: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR when set,
else /input and /output. Never reads stdin, never prints answers.
Python 3.13 stdlib only. All arithmetic is exact Python int.

Design: Dijkstra (heapq) once per distinct source, stopping as soon as
that source's targets are all settled; queries are grouped by source
and then by target, so repeated query pairs cost nothing extra.
Distances live in one array guarded by a per-source stamp (no fresh
[inf]*n list per source, which the rules warn is slower in proportion).
Parallel edges are kept as-is — relaxation keeps the lightest, so
first/middle/last order is irrelevant. Zero-weight edges, zero cycles,
self-loops, s == t (answered 0 when the source settles) and unreachable
targets (left at the default -1) all fall out of plain Dijkstra.
"""

import gc
import os
from heapq import heappop, heappush


def main():
    # Short-lived, allocation-heavy run: generational collection only
    # costs time here (no output effect; deterministic either way).
    gc.disable()
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"

    in_name = None
    for name in os.listdir(in_dir):
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        in_name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, in_name), "rb") as f:
        data = f.read()

    nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    q = nums[2]

    # Adjacency: adj[u] is a list of (v, w) tuples.
    adj = [[] for _ in range(n)]
    for u, v, w in zip(nums[3:3 + 3 * m:3],
                       nums[4:3 + 3 * m:3],
                       nums[5:3 + 3 * m:3]):
        adj[u].append((v, w))

    # Group query indices by source. ans defaults to -1 (unreachable).
    ans = [-1] * q
    by_source = {}
    i = 3 + 3 * m
    for qi in range(q):
        s = nums[i]
        t = nums[i + 1]
        i += 2
        lst = by_source.get(s)
        if lst is None:
            by_source[s] = [(t, qi)]
        else:
            lst.append((t, qi))

    dist = [0] * n
    seen = [0] * n
    # want[v] == stamp marks v as a still-unsettled target of this source.
    want = [0] * n
    stamp = 0
    push = heappush
    pop = heappop

    for s, queries in by_source.items():
        # target -> [query indices asking for it from this source]
        tmap = {}
        for t, qi in queries:
            lst = tmap.get(t)
            if lst is None:
                tmap[t] = [qi]
            else:
                lst.append(qi)
        remaining = len(tmap)

        stamp += 1
        for t in tmap:
            want[t] = stamp
        dist[s] = 0
        seen[s] = stamp
        heap = [(0, s)]
        while heap:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            if want[u] == stamp:
                for qi in tmap[u]:
                    ans[qi] = d
                want[u] = 0
                remaining -= 1
                if remaining == 0:
                    break
            for v, w in adj[u]:
                nd = d + w
                if seen[v] != stamp or nd < dist[v]:
                    dist[v] = nd
                    seen[v] = stamp
                    push(heap, (nd, v))

    out_name = in_name[:-3] + ".out" if in_name.endswith(".in") else in_name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


if __name__ == "__main__":
    main()
