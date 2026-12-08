#!/usr/bin/env python3
"""伴随式译码：实例生成、读写、校验、跑分。

实例格式与 decodingchallenge.org 一致：H = [I_{n-k} | M^T]，
文件中给出 M 的 n-k 列（每列 n-k 位）与伴随式 s。
"""
import argparse
import importlib.util
import math
import os
import random
import sys
import time


def dGV(n, k):
    """满足 sum_{j<d} C(n,j) >= 2^(n-k) 的最小 d。"""
    aux, b, d = 2 ** (n - k), 1, 0
    while aux >= 0:
        aux -= b
        d += 1
        b = b * (n - d + 1) / d
    return d


def target_weight(n, k):
    return math.ceil(1.05 * dGV(n, k))


def gen(n, k, w, seed):
    """返回 {n,k,w,seed,cols,s}。cols[j] 是 H 的第 j 列，(n-k) 位整数。"""
    m = n - k
    rnd = random.Random(seed)
    M = [[rnd.randint(0, 1) for _ in range(m)] for _ in range(k)]
    cols = [1 << i for i in range(m)]
    for j in range(k):
        c = 0
        for i in range(m):
            if M[j][i]:
                c |= 1 << i
        cols.append(c)
    s = 0
    for i in range(m):
        if rnd.randint(0, 1):
            s |= 1 << i
    return {"n": n, "k": k, "w": w, "seed": seed, "cols": cols, "s": s}


def save(path, inst):
    n, k, m = inst["n"], inst["k"], inst["n"] - inst["k"]
    out = ["# n", str(n), "# seed", str(inst["seed"]), "# w", str(inst["w"])]
    if k != n // 2:
        out += ["# k", str(k)]
    out.append("# H^transpose")
    for j in range(k):
        c = inst["cols"][m + j]
        out.append("".join("1" if (c >> i) & 1 else "0" for i in range(m)))
    out += ["# s^transpose", "".join("1" if (inst["s"] >> i) & 1 else "0" for i in range(m))]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def load(path):
    scal, rows, key = {}, [], None
    for ln in (x.strip() for x in open(path, encoding="utf-8")):
        if not ln:
            continue
        if ln.startswith("#"):
            key = ln.lstrip("#").split()[0].lower()
            continue
        if key in ("n", "seed", "w", "k"):
            scal[key] = int(ln)
            key = None
        else:
            rows.append(ln)
    n = scal["n"]
    k = scal.get("k", n // 2)
    m = n - k
    if len(rows) < k + 1:
        raise ValueError("0/1 行数不足：需要 %d 行" % (k + 1))
    cols = [1 << i for i in range(m)]
    for row in rows[:k]:
        if len(row) != m:
            raise ValueError("M 的行长应为 %d，实际 %d" % (m, len(row)))
        c = 0
        for i, ch in enumerate(row):
            if ch == "1":
                c |= 1 << i
        cols.append(c)
    sbits = rows[k]
    if len(sbits) != m:
        raise ValueError("伴随式长度应为 %d" % m)
    s = 0
    for i, ch in enumerate(sbits):
        if ch == "1":
            s |= 1 << i
    return {"n": n, "k": k, "w": scal["w"], "seed": scal.get("seed", 0), "cols": cols, "s": s}


def syndrome(cols, e):
    """H e^T。"""
    acc, i = 0, 0
    while e:
        if e & 1:
            acc ^= cols[i]
        e >>= 1
        i += 1
    return acc


def weight(e):
    return bin(e).count("1")


def verify(inst, e):
    """返回 (ok, msg)。判定：位宽、伴随式、重量。"""
    if e is None or e < 0 or e.bit_length() > inst["n"]:
        return False, "向量超出 n 位"
    if weight(e) > inst["w"]:
        return False, "重量 %d 超过 w=%d" % (weight(e), inst["w"])
    if syndrome(inst["cols"], e) != inst["s"]:
        return False, "伴随式不匹配"
    return True, "ok"


def fmt(e, n):
    """写成 0/1 串，第 j 个字符是第 j 位，每行 50 字符。"""
    bits = "".join("1" if (e >> i) & 1 else "0" for i in range(n))
    return "\n".join(bits[i:i + 50] for i in range(0, n, 50))


def parse(text):
    bits = "".join(ch for ch in text if ch in "01")
    return sum(1 << i for i, ch in enumerate(bits) if ch == "1")


def log2_iters(n, k, w):
    """接受任一合法解时的期望迭代数（口径 B）。"""
    m = n - k
    return m - math.log2(sum(math.comb(m, j) for j in range(min(w, m) + 1)))


def expected_iters(n, k, w):
    return 2 ** log2_iters(n, k, w)


def log2_classical(n, k, w):
    """只承认恢复原错误时的期望迭代数（口径 A）。"""
    p = 1.0
    for i in range(w):
        p *= (n - k - i) / (n - i)
    return -math.log2(p)


# ------------------------------------------------------------------ 跑分


def bench(solver_path, items, repeat, out):
    """items: [(path, inst)]；写 CSV，返回行数。"""
    spec = importlib.util.spec_from_file_location("solver", solver_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    head = ["n", "w", "seed", "iterations", "seconds", "weight", "accepted",
            "log2_expected", "log2_classical"]
    rows = []
    for path, inst in items:
        for r in range(repeat):
            t0 = time.perf_counter()
            e, it = mod.solve(inst, rng_seed=r)
            dt = time.perf_counter() - t0
            ok, _ = verify(inst, e)
            rows.append([inst["n"], inst["w"], inst["seed"], it, "%.4f" % dt,
                         weight(e) if ok else -1, int(ok),
                         "%.2f" % log2_iters(inst["n"], inst["k"], inst["w"]),
                         "%.2f" % log2_classical(inst["n"], inst["k"], inst["w"])])
            print("n=%-4d rep%d  iters=%-8d %.3fs  %s"
                  % (inst["n"], r, it, dt, "ACCEPT" if ok else "REJECT"))
    with open(out, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for row in rows:
            f.write(",".join(str(x) for x in row) + "\n")
    print("已写出 %s（%d 行）" % (out, len(rows)))
    return len(rows)


# ------------------------------------------------------------------- 命令行


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sd.py", description="伴随式译码工具")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("gen", help="生成实例")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--w", type=int, default=None)
    p.add_argument("--out", default="instances")

    p = sp.add_parser("show", help="显示参数与期望迭代数")
    p.add_argument("inst")

    p = sp.add_parser("verify", help="校验一个解")
    p.add_argument("inst")
    p.add_argument("solution")

    p = sp.add_parser("bench", help="跑分并写 CSV")
    p.add_argument("--solver", required=True)
    p.add_argument("--instances", nargs="+", required=True)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--out", default="results.csv")

    sp.add_parser("info", help="n=60..400 的期望迭代数")

    a = ap.parse_args(argv)

    if a.cmd == "gen":
        k = a.k if a.k is not None else a.n // 2
        w = a.w if a.w is not None else target_weight(a.n, k)
        inst = gen(a.n, k, w, a.seed)
        os.makedirs(a.out, exist_ok=True)
        path = os.path.join(a.out, "SD_%d_%d" % (a.n, a.seed))
        save(path, inst)
        print("%s  n=%d k=%d w=%d  期望迭代数 2^%.1f（口径 A：2^%.1f）"
              % (path, a.n, k, w, log2_iters(a.n, k, w), log2_classical(a.n, k, w)))
        return 0

    if a.cmd == "show":
        i = load(a.inst)
        print("n=%d k=%d m=%d w=%d seed=%d" % (i["n"], i["k"], i["n"] - i["k"], i["w"], i["seed"]))
        print("期望迭代数 2^%.1f（口径 A：2^%.1f）"
              % (log2_iters(i["n"], i["k"], i["w"]), log2_classical(i["n"], i["k"], i["w"])))
        return 0

    if a.cmd == "verify":
        i = load(a.inst)
        e = parse(open(a.solution, encoding="utf-8").read())
        ok, msg = verify(i, e)
        print("wt=%d  %s  (%s)" % (weight(e), "ACCEPT" if ok else "REJECT", msg))
        return 0 if ok else 1

    if a.cmd == "bench":
        items = [(p, load(p)) for p in a.instances]
        bench(a.solver, items, a.repeat, a.out)
        return 0

    if a.cmd == "info":
        print("    n     w   口径B   口径A")
        for n in range(60, 401, 20):
            k = n // 2
            w = target_weight(n, k)
            print("%5d %5d   2^%5.1f  2^%5.1f"
                  % (n, w, log2_iters(n, k, w), log2_classical(n, k, w)))
        return 0


if __name__ == "__main__":
    sys.exit(main())
