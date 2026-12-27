"""Minimum set cover: fewest subsets covering {0..U-1}, or -1.

Exact branch and bound over int bitmasks. Reductions: duplicate/dominated
(subset) sets removed. Upper bound: greedy + redundant-set removal.
Lower bounds: ceil(uncovered / largest set) and a packing bound (elements
no single set can cover two of). Branches on the uncovered element with
the fewest covering sets, largest new coverage first. (Measured on hard
random U=40/M=64 batches: memoisation and per-node candidate dominance
cost more than they prune, so they are deliberately absent.)
"""
import sys

sys.setrecursionlimit(10000)


def solve_one(U, masks):
    full = (1 << U) - 1
    masks = [m for m in set(masks) if m]
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    if full == 0:
        return 0
    # Keep only maximal sets: a subset of another set is never better.
    masks.sort(key=int.bit_count, reverse=True)
    maximal = []
    for m in masks:
        if not any(m | big == big for big in maximal):
            maximal.append(m)
    masks = maximal
    max_size = masks[0].bit_count()

    # Greedy upper bound, then drop redundant sets from that cover.
    uncovered = full
    cover = []
    while uncovered:
        best = max(masks, key=lambda m: (m & uncovered).bit_count())
        cover.append(best)
        uncovered &= ~best
    for m in list(cover):
        rest = 0
        for other in cover:
            if other is not m:
                rest |= other
        if rest == full:
            cover.remove(m)
    best = [len(cover)]

    covering = [[m for m in masks if (m >> e) & 1] for e in range(U)]
    # co[e]: elements some set covers together with e (packing bound).
    co = []
    for e in range(U):
        u = 0
        for m in covering[e]:
            u |= m
        co.append(u)

    def dfs(uncovered, depth):
        if not uncovered:
            if depth < best[0]:
                best[0] = depth
            return
        if depth + 1 >= best[0]:
            return
        # Lower bounds.
        lb = -(-uncovered.bit_count() // max_size)
        if depth + lb >= best[0]:
            return
        packing = 0
        rest = uncovered
        while rest:
            bit = rest & -rest
            packing += 1
            rest &= ~co[bit.bit_length() - 1]
        if depth + packing >= best[0]:
            return
        # Uncovered element with fewest covering sets.
        chosen = None
        rest = uncovered
        while rest:
            bit = rest & -rest
            cands = covering[bit.bit_length() - 1]
            if chosen is None or len(cands) < len(chosen):
                chosen = cands
                if len(cands) <= 1:
                    break
            rest ^= bit
        # Largest new coverage first so the bound tightens early.
        for m in sorted(chosen, key=lambda m: -(m & uncovered).bit_count()):
            dfs(uncovered & ~m, depth + 1)

    dfs(full, 0)
    return best[0]


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    out = []
    for _ in range(t):
        U = next(it)
        M = next(it)
        masks = []
        for _ in range(M):
            k = next(it)
            mask = 0
            for _ in range(k):
                mask |= 1 << next(it)
            masks.append(mask)
        out.append(str(solve_one(U, masks)))
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))


if __name__ == "__main__":
    main()
