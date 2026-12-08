// One work-group searches one random sequence of information sets.
uint advance(uint x) {
    x ^= x << 13;
    x ^= x >> 17;
    return x ^ (x << 5);
}
int at(ulong4 x, int i) { return (x[i >> 6] >> (i & 63)) & 1; }

__kernel void search(__global const ulong4 *input, __global const int2 *pairs,
                     __global int *output, int w, int left, int right,
                     uint seed, int rounds) {
    const int m = MATRIX_ROWS;
    int t = get_local_id(0), group = get_group_id(0);
    __local ulong4 c[272];
    __local int basis[256], outside[272], table[BUCKETS];
    if (t <= m) c[t] = input[t];
    if (t < EXTRA) c[m+1+t] = (ulong4)(1UL << t, 0, 0, 0);
    basis[t] = t;
    outside[t] = m + t;
    uint state = (seed + 0x9e3779b9U * (group + 1)) | 1U;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int round = 0; round < rounds; ++round) {
        for (int step = 0; step < (round ? 7 : m); ++step) {
            state = advance(state);
            int r = state % m;
            state = advance(state);
            int j = state % m;
            ulong4 pivot = c[j];
            ulong4 delta = pivot;
            delta[r >> 6] ^= 1UL << (r & 63);
            int swap = at(pivot, r);
            barrier(CLK_LOCAL_MEM_FENCE);
            if (swap) {
                if (t <= m && t != j && at(c[t], r)) c[t] ^= delta;
                if (!t) {
                    int tmp = basis[r];
                    basis[r] = outside[j];
                    outside[j] = tmp;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (t < EXTRA) outside[m+1+t] = basis[t];
        for (int k = t; k < BUCKETS; k += 256) table[k] = -1;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = t; k < left; k += 256) {
            int2 p = pairs[k];
            uint key = (c[p.x].s0 ^ c[p.y].s0) & (BUCKETS - 1);
            atomic_xchg(&table[key], p.x | (p.y << 9));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = t; k < right; k += 256) {
            int2 p = pairs[left+k];
            ulong4 target = c[m] ^ c[p.x] ^ c[p.y];
            int match = table[target.s0 & (BUCKETS - 1)];
            if (match < 0) continue;
            int a = match & 511, b = match >> 9;
            ulong4 e = target ^ c[a] ^ c[b];
            uint4 weights = popcount(as_uint8(e)).lo + popcount(as_uint8(e)).hi;
            if (4 + weights.x + weights.y + weights.z + weights.w > w) continue;
            if (atomic_cmpxchg(&output[0], 0, 1) == 0) {
                for (int i = 0; i < m; ++i) output[1 + basis[i]] = at(e, i);
                output[1 + outside[a]] = output[1 + outside[b]] = 1;
                output[1 + outside[p.x]] = output[1 + outside[p.y]] = 1;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
