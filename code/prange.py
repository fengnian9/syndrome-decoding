#!/usr/bin/env python3
"""教科书版 Prange：随机取 m 列作枢轴，解方程，检查重量。慢，但正确。

用法：python prange.py instances/SD_100_0 [种子] [最大迭代次数]
"""
import random
import sys

import sd


def solve_square(cols, s, m):
    """解 A x = s，返回 x；奇异返回 None。A 的第 i 行第 j 列 = cols[j] 的第 i 位。"""
    rows = []
    for i in range(m):
        rows.append(sum(((cols[j] >> i) & 1) << j for j in range(m)))
    rhs = [(s >> i) & 1 for i in range(m)]
    for k in range(m):
        piv = next((i for i in range(k, m) if (rows[i] >> k) & 1), None)
        if piv is None:
            return None
        rows[k], rows[piv] = rows[piv], rows[k]
        rhs[k], rhs[piv] = rhs[piv], rhs[k]
        for i in range(m):
            if i != k and (rows[i] >> k) & 1:
                rows[i] ^= rows[k]
                rhs[i] ^= rhs[k]
    return sum(1 << k for k in range(m) if rhs[k])


def solve(inst, rng_seed=0, max_iter=None):
    """返回 (e, 迭代次数)。"""
    n, m, w = inst["n"], inst["n"] - inst["k"], inst["w"]
    cols, s = inst["cols"], inst["s"]
    rng = random.Random(rng_seed)
    it = 0
    while max_iter is None or it < max_iter:
        it += 1
        J = rng.sample(range(n), m)
        x = solve_square([cols[j] for j in J], s, m)
        if x is None:
            continue
        e = sum(1 << J[i] for i in range(m) if (x >> i) & 1)
        if bin(e).count("1") <= w:
            return e, it
    return None, it


def main():
    inst = sd.load(sys.argv[1])
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 200000
    e, it = solve(inst, seed, limit)
    ok, msg = sd.verify(inst, e)
    print("n=%d w=%d iters=%d %s (%s)" % (inst["n"], inst["w"], it, "OK" if ok else "FAIL", msg))


if __name__ == "__main__":
    main()
