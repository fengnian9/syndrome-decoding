"""OpenCL 1.2 Stern search on Windows. Arguments: INSTANCE SEED GROUPS SECONDS."""
import ctypes as C
import itertools
from pathlib import Path
import random
import sys
import time

import sd


def check(code):
    if code:
        raise RuntimeError(f"OpenCL error {code}")


def shuffled_system(inst, rng):
    """Express all columns and the syndrome in a new, randomly ordered basis."""
    m = inst["n"] - inst["k"]
    pivots = [None] * m
    basis, outside, coords = [], [], []
    order = list(range(inst["n"]))
    rng.shuffle(order)
    for index in order + [inst["n"]]:
        value = inst["s"] if index == inst["n"] else inst["cols"][index]
        mask = 0
        while value:
            row = value.bit_length() - 1
            if pivots[row] is None:
                pivots[row] = (value, mask ^ (1 << len(basis)))
                basis.append(index)
                break
            col, representation = pivots[row]
            value ^= col
            mask ^= representation
        else:
            coords.append(mask)
            if index < inst["n"]:
                outside.append(index)
    return coords, basis + outside


def search(path, seed, groups, seconds, extend_window=False, shuffle_basis=False):
    inst = sd.load(path)
    n, m, w = inst["n"], inst["n"] - inst["k"], inst["w"]
    if n != 2 * m or not 5 <= m <= 255 or min(groups, seconds) < 1:
        raise ValueError("Expected a rate-1/2 instance and positive search budget")
    api = C.WinDLL("OpenCL.dll")
    ptr, size, num, flag = C.c_void_p, C.c_size_t, C.c_uint, C.c_uint64
    ref = C.byref

    def bind(name, result, *args):
        fn = getattr(api, "cl" + name)
        fn.restype, fn.argtypes = result, args
        return fn

    platform, device, status = ptr(), ptr(), C.c_int()
    check(bind("GetPlatformIDs", num, num, ptr, ptr)(1, ref(platform), None))
    check(bind("GetDeviceIDs", num, ptr, flag, num, ptr, ptr)(platform, 4, 1, ref(device), None))

    def create(name, types, *args):
        obj = bind(name, ptr, *types, ptr)(*args, ref(status))
        check(status.value)
        return ptr(obj)

    ctx = create("CreateContext", (ptr, num, ptr, ptr, ptr), None, 1, ref(device), None, None)
    queue = create("CreateCommandQueue", (ptr, ptr, flag), ctx, device, 0)
    source = C.c_char_p(Path(__file__).with_suffix(".cl").read_bytes())
    program = create("CreateProgramWithSource", (ptr,num,ptr,ptr), ctx,1,ref(source),None)
    buckets = min(8192, 1 << (m * m // 8).bit_length())
    extra = min(m, buckets.bit_length() - 1) if extend_window else 0
    options = f"-DMATRIX_ROWS={m} -DBUCKETS={buckets} -DEXTRA={extra}".encode()
    code = bind("BuildProgram", num, ptr,num,ptr,C.c_char_p,ptr,ptr)(program,1,ref(device),options,None,None)
    if code:
        log = C.create_string_buffer(12000)
        bind("GetProgramBuildInfo",num,ptr,ptr,num,size,ptr,ptr)(program,device,0x1183,len(log),log,None)
        raise RuntimeError(log.value.decode(errors="replace"))
    kernel = create("CreateKernel", (ptr,C.c_char_p), program,b"search")

    def buffer(values):
        return create("CreateBuffer", (ptr,flag,size,ptr),ctx,33,C.sizeof(values),values)

    cols = inst["cols"][m:] + [inst["s"]]
    words = [(col >> (64 * j)) & ((1 << 64) - 1) for col in cols for j in range(4)]
    # Matching the window forces these basis coordinates of the residual to zero.
    # Their unit columns can therefore also participate in either pair list.
    window_columns = list(range(m + 1, m + 1 + extra))
    left = list(itertools.combinations(list(range(m//2)) + window_columns[::2], 2))
    right = list(itertools.combinations(list(range(m//2, m)) + window_columns[1::2], 2))
    pairs = [i for pair in left + right for i in pair]
    output = (C.c_int * (n+1))()
    answer = buffer(output)
    set_arg = bind("SetKernelArg",num,ptr,num,size,ptr)
    def arg(i, value):
        check(set_arg(kernel,i,C.sizeof(value),ref(value)))
    matrix = buffer((flag * len(words))(*words))
    for i, value in enumerate([matrix,
                               buffer((C.c_int * len(pairs))(*pairs)), answer,
                               C.c_int(w),C.c_int(len(left)),C.c_int(len(right))]):
        arg(i, value)
    launch = bind("EnqueueNDRangeKernel",num,ptr,ptr,num,ptr,ptr,ptr,num,ptr,ptr)
    read = bind("EnqueueReadBuffer",num,ptr,ptr,num,size,size,ptr,num,ptr,ptr)
    write = bind("EnqueueWriteBuffer",num,ptr,ptr,num,size,size,ptr,num,ptr,ptr)
    rng = random.Random(seed)
    order = list(range(n))
    batches = 0
    rounds = 32
    arg(7, C.c_int(rounds))
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        if shuffle_basis and batches % 128 == 0:
            columns, order = shuffled_system(inst, rng)
            packed = (flag * len(words))(*(col >> shift for col in columns for shift in (0, 64, 128, 192)))
            check(write(queue,matrix,1,0,C.sizeof(packed),packed,0,None,None))
        arg(6, num(rng.getrandbits(32)))
        check(launch(queue,kernel,1,None,ref(size(groups*256)),ref(size(256)),0,None,None))
        check(read(queue,answer,1,0,C.sizeof(output),output,0,None,None))
        batches += 1
        if output[0]:
            solution = ["0"] * n
            for index, value in zip(order, output[1:]):
                solution[index] = str(value)
            bits = "".join(solution)
            if not sd.verify(inst, sd.parse(bits))[0]:
                raise ValueError("GPU returned an invalid solution")
            print(bits)
            break
    print(f"gpu_seed={seed} groups={groups} extra={extra} shuffle={int(shuffle_basis)} rounds={groups*rounds*batches} "
          f"seconds={time.perf_counter()-start:.4f}", file=sys.stderr)
    return 0 if output[0] else 1


if __name__ == "__main__":
    sys.exit(search(sys.argv[1], *map(int, sys.argv[2:5]), extend_window="--extend-window" in sys.argv[5:],
                    shuffle_basis="--shuffle-basis" in sys.argv[5:]))
