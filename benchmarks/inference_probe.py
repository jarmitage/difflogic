"""Inference runtime probe: compare the existing difflogic inference paths on macOS.

- torch_eval:  difflogic python implementation, eval mode (hard gates, float)
- mlx_eval:    difflogic_mlx eval mode (hard gates, float, Apple GPU)
- compiled_c:  CompiledLogicNet -> unrolled C -> .so via ctypes (bit-parallel,
               64 samples per word)

All three run the same discretized network on the same inputs; class
predictions must agree exactly (parity oracle) before timings mean anything.

Usage: uv run python -m benchmarks.inference_probe [--model mnist_s] [--batch 8192]
"""

import argparse
import statistics
import time

import numpy as np
import torch
import mlx.core as mx

from difflogic import CompiledLogicNet
from benchmarks.zoo import ZOO, build_torch, build_mlx

SEED = 42


def timeit(fn, repeats=10, warmup=2):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='mnist_s', choices=[k for k, s in ZOO.items() if s.group_k])
    ap.add_argument('--batch', type=int, default=8192)
    ap.add_argument('--opt-level', type=int, default=1)
    args = ap.parse_args()

    spec = ZOO[args.model]
    tm = build_torch(spec, 'cpu', SEED)
    mm = build_mlx(spec, SEED, from_torch=tm)
    tm.eval(), mm.eval()

    rng = np.random.default_rng(SEED)
    x_bool = rng.random((args.batch, spec.layer_dims[0][0])) > 0.5
    x_f32 = x_bool.astype(np.float32)
    xt, xm = torch.from_numpy(x_f32), mx.array(x_f32)

    # --- parity oracle: all three paths must predict the same classes ---
    with torch.no_grad():
        pred_torch = tm(xt).argmax(-1).numpy()
    pred_mlx = np.array(mx.argmax(mm(xm), axis=-1))

    print(f'compiling C runtime ({spec.num_gates:,} gates, -O{args.opt_level}) ...')
    t0 = time.perf_counter()
    cn = CompiledLogicNet(tm, num_bits=64, cpu_compiler='gcc')
    cn.compile(opt_level=args.opt_level)
    compile_s = time.perf_counter() - t0
    pred_c = cn(torch.from_numpy(x_bool)).argmax(-1).numpy()

    assert (pred_torch == pred_mlx).all(), 'torch vs mlx prediction mismatch'
    assert (pred_torch == pred_c).all(), 'torch vs compiled-C prediction mismatch'
    print(f'parity oracle OK: {args.batch} predictions identical across all 3 runtimes\n')

    # --- timings ---
    def run_torch():
        with torch.no_grad():
            return tm(xt)

    def run_mlx():
        mx.eval(mm(xm))

    def run_c():
        return cn(torch.from_numpy(x_bool))

    r = {
        'torch_eval (float, cpu)': timeit(run_torch),
        'mlx_eval (float, gpu)': timeit(run_mlx),
        'compiled_c (bit-packed, cpu)': timeit(run_c),
    }

    print(f"{args.model}: {spec.num_gates:,} gates, batch {args.batch} "
          f"(C compile: {compile_s:.1f}s, one-off)")
    base = r['torch_eval (float, cpu)']
    for k, v in r.items():
        per_sample_us = v / args.batch * 1e6
        print(f"  {k:32s} {v*1e3:9.2f} ms/batch  {per_sample_us:8.2f} us/sample  "
              f"{base/v:6.1f}x vs torch")


if __name__ == '__main__':
    main()
