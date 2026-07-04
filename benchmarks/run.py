"""Difflogic training benchmark harness.

Measures how long it takes to train the model zoo (see zoo.py) on each backend:

- torch_cpu:     difflogic PyTorch reference implementation on CPU
- torch_mps:     same, on Apple GPU via torch MPS
- mlx:           difflogic_mlx (4-basis form), eager
- mlx_compiled:  difflogic_mlx with an mx.compile'd train step

Two measurements per (model, backend):
- throughput: median step time over N timed steps after warmup -> projected
  epoch time for the spec's dataset/batch size
- convergence (real tasks only): fixed-epoch training from an identical
  initialization (MLX mirrors the torch init), identical data order; records
  the loss curve with cumulative wall-clock so time-to-common-target can be
  compared post hoc, plus the final discretized (hard-gate) loss.

Each run writes a manifest + results.json + summary.md into
benchmarks/artifacts/<timestamp>/.

Usage:  uv run python -m benchmarks.run [--quick] [--models ...] [--backends ...]
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import mlx.core as mx
import mlx.nn as mnn
import mlx.optimizers as mopt

from benchmarks.zoo import ZOO, build_torch, build_mlx, make_dataset

SEED = 42
BACKENDS = ['torch_cpu', 'torch_mps', 'mlx', 'mlx_compiled']
CONVERGENCE_EPOCHS = {'identity8': 300, 'bytebeat16': 50}
ARTIFACTS_ROOT = Path(__file__).parent / 'artifacts'


# ----------------------------------------------------------------------------
# runners
# ----------------------------------------------------------------------------

class TorchRunner:
    def __init__(self, spec, device):
        self.spec = spec
        self.device = device
        # build on cpu then move so every backend starts from the same init
        # (cuda/mps RNG streams differ from cpu for the same seed)
        self.model = build_torch(spec, 'cpu', SEED).to(device)
        for m in self.model.modules():
            if hasattr(m, 'indices'):  # LogicLayer connections are plain attrs, not buffers
                m.indices = tuple(i.to(device) for i in m.indices)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=spec.lr)
        self.model.train()

    def load_data(self, X, y):
        self.X = torch.from_numpy(X).to(self.device)
        self.y = torch.from_numpy(y).to(self.device)

    def step(self, idx):
        Xb, yb = self.X[idx], self.y[idx]
        pred = self.model(Xb)
        if self.spec.loss == 'mse':
            loss = F.mse_loss(pred, yb)
        else:
            loss = F.cross_entropy(pred, yb)
        loss.backward()
        self.opt.step()
        self.opt.zero_grad()
        return loss

    def batch_indices(self, perm):
        return torch.from_numpy(perm).to(self.device)

    def sync(self):
        if self.device == 'mps':
            torch.mps.synchronize()

    def loss_to_float(self, loss):
        return float(loss.detach().cpu())

    def eval_hard_loss(self):
        self.model.eval()
        with torch.no_grad():
            pred = self.model(self.X)
            loss = F.mse_loss(pred, self.y) if self.spec.loss == 'mse' \
                else F.cross_entropy(pred, self.y)
        self.model.train()
        return float(loss.cpu())


class MlxRunner:
    def __init__(self, spec, compiled, torch_model=None):
        self.spec = spec
        self.model = build_mlx(spec, SEED, from_torch=torch_model)
        # bias_correction=True matches torch.optim.Adam (mlx defaults to False)
        self.opt = mopt.Adam(learning_rate=spec.lr, bias_correction=True)
        self.model.train()

        def loss_fn(model, Xb, yb):
            pred = model(Xb)
            if spec.loss == 'mse':
                return mx.mean((pred - yb) ** 2)
            return mnn.losses.cross_entropy(pred, yb).mean()

        lvg = mnn.value_and_grad(self.model, loss_fn)
        self.loss_fn = loss_fn

        def _step(Xb, yb):
            loss, grads = lvg(self.model, Xb, yb)
            self.opt.update(self.model, grads)
            return loss

        if compiled:
            self.state = [self.model.state, self.opt.state]
            self._step = mx.compile(_step, inputs=self.state, outputs=self.state)
        else:
            self.state = [self.model.state, self.opt.state]
            self._step = _step

    def load_data(self, X, y):
        self.X = mx.array(X)
        self.y = mx.array(y)

    def step(self, idx):
        Xb = mx.take(self.X, idx, axis=0)
        yb = mx.take(self.y, idx, axis=0)
        loss = self._step(Xb, yb)
        mx.eval(self.state, loss)
        return loss

    def batch_indices(self, perm):
        return mx.array(perm)

    def sync(self):
        mx.eval(self.state)

    def loss_to_float(self, loss):
        return float(loss)

    def eval_hard_loss(self):
        self.model.eval()
        loss = float(self.loss_fn(self.model, self.X, self.y))
        self.model.train()
        return loss


def make_runner(spec, backend, torch_model=None):
    if backend == 'torch_cpu':
        return TorchRunner(spec, 'cpu')
    if backend == 'torch_mps':
        return TorchRunner(spec, 'mps')
    if backend == 'mlx':
        return MlxRunner(spec, compiled=False, torch_model=torch_model)
    if backend == 'mlx_compiled':
        return MlxRunner(spec, compiled=True, torch_model=torch_model)
    raise ValueError(backend)


# ----------------------------------------------------------------------------
# measurements
# ----------------------------------------------------------------------------

def measure_throughput(spec, backend, quick):
    runner = make_runner(spec, backend)
    rng = np.random.default_rng(SEED)
    X, y = make_dataset(spec, rng)
    runner.load_data(X, y)

    n = len(X)
    bs = min(spec.batch_size, n)
    steps_per_epoch = n // bs
    idx = runner.batch_indices(rng.permutation(n)[:bs].astype(np.int64))

    # first step includes compile/graph warmup; use it to scale the trial count
    t0 = time.perf_counter()
    loss = runner.step(idx)
    runner.sync()
    first_step_s = time.perf_counter() - t0

    warmup, timed = (2, 5) if (first_step_s > 0.5 or quick) else (5, 20)
    for _ in range(warmup):
        runner.step(idx)
    runner.sync()

    times = []
    for _ in range(timed):
        t0 = time.perf_counter()
        runner.step(idx)
        runner.sync()
        times.append(time.perf_counter() - t0)

    step_s = statistics.median(times)
    return {
        'model': spec.name, 'backend': backend, 'kind': 'throughput',
        'num_gates': spec.num_gates, 'batch_size': bs, 'dataset_size': n,
        'steps_per_epoch': steps_per_epoch,
        'first_step_s': first_step_s, 'timed_steps': timed,
        'step_s_median': step_s, 'step_s_mean': statistics.mean(times),
        'steps_per_s': 1. / step_s, 'epoch_s': step_s * steps_per_epoch,
        'final_loss_sanity': runner.loss_to_float(loss),
    }


def measure_convergence(spec, backend, epochs):
    # identical init across backends: MLX mirrors the torch-cpu model
    torch_model = build_torch(spec, 'cpu', SEED) if backend.startswith('mlx') else None
    runner = make_runner(spec, backend, torch_model=torch_model)
    rng = np.random.default_rng(SEED)
    X, y = make_dataset(spec, rng)
    runner.load_data(X, y)

    n = len(X)
    bs = min(spec.batch_size, n)
    steps_per_epoch = n // bs

    # identical batch order across backends: shared rng seeded identically
    order_rng = np.random.default_rng(SEED + 1)

    curve = []           # (cumulative_train_s, epoch_mean_loss)
    total_s = 0.
    for _ in range(epochs):
        perm = order_rng.permutation(n)[:steps_per_epoch * bs].astype(np.int64)
        batches = perm.reshape(steps_per_epoch, bs)
        epoch_losses = []
        t0 = time.perf_counter()
        for step_idx in batches:
            loss = runner.step(runner.batch_indices(step_idx))
            epoch_losses.append(loss)
        runner.sync()
        total_s += time.perf_counter() - t0
        curve.append((total_s, float(np.mean([runner.loss_to_float(l) for l in epoch_losses]))))

    return {
        'model': spec.name, 'backend': backend, 'kind': 'convergence',
        'num_gates': spec.num_gates, 'batch_size': bs, 'dataset_size': n,
        'epochs': epochs, 'steps_per_epoch': steps_per_epoch,
        'train_s_total': total_s,
        'final_relaxed_loss': curve[-1][1],
        'final_hard_loss': runner.eval_hard_loss(),
        'curve': curve,
    }


def time_to_target(curve, target):
    for t, loss in curve:
        if loss <= target:
            return t
    return None


# ----------------------------------------------------------------------------
# manifest + reporting
# ----------------------------------------------------------------------------

def manifest():
    def sh(cmd):
        return subprocess.run(cmd, capture_output=True, text=True, shell=True).stdout.strip()
    return {
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'host': platform.node(),
        'os': f'{platform.system()} {platform.release()}',
        'chip': sh('sysctl -n machdep.cpu.brand_string'),
        'memory_gb': round(int(sh('sysctl -n hw.memsize') or 0) / 2**30),
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'mlx': mx.__version__,
        'mps_available': torch.backends.mps.is_available(),
        'git_rev': sh('git rev-parse --short HEAD'),
        'git_dirty': bool(sh('git status --porcelain')),
        'seed': SEED,
    }


def write_summary(path, mani, results):
    lines = ['# difflogic training benchmark', '',
             f"{mani['chip']}, {mani['memory_gb']} GB | torch {mani['torch']} | "
             f"mlx {mani['mlx']} | {mani['timestamp_utc']} | git {mani['git_rev']}"
             f"{' (dirty)' if mani['git_dirty'] else ''}", '',
             'torch backends run the difflogic reference `python` implementation '
             '(the CUDA extension is not available on macOS); mlx backends run the '
             'difflogic_mlx port, verified against that reference by tests/test_mlx_parity.py.', '']

    tp = [r for r in results if r['kind'] == 'throughput']
    for model in dict.fromkeys(r['model'] for r in tp):
        rows = [r for r in tp if r['model'] == model]
        lines += [f"## {model} ({rows[0]['num_gates']:,} gates, batch {rows[0]['batch_size']})", '',
                  '| backend | ms/step | steps/s | epoch (s) | vs torch_cpu |',
                  '|---|---|---|---|---|']
        base = next((r['step_s_median'] for r in rows if r['backend'] == 'torch_cpu'), None)
        for r in rows:
            speedup = f"{base / r['step_s_median']:.1f}x" if base else '-'
            lines.append(f"| {r['backend']} | {r['step_s_median']*1e3:.2f} | "
                         f"{r['steps_per_s']:.1f} | {r['epoch_s']:.2f} | {speedup} |")
        lines.append('')

    cv = [r for r in results if r['kind'] == 'convergence']
    for model in dict.fromkeys(r['model'] for r in cv):
        rows = [r for r in cv if r['model'] == model]
        target = max(r['final_relaxed_loss'] for r in rows)
        lines += [f"## {model} convergence ({rows[0]['epochs']} epochs, identical init + data order)", '',
                  f'common loss target (worst final loss): {target:.4f}', '',
                  '| backend | total train (s) | time to target (s) | final relaxed loss | final hard loss |',
                  '|---|---|---|---|---|']
        for r in rows:
            ttt = time_to_target(r['curve'], target)
            lines.append(f"| {r['backend']} | {r['train_s_total']:.1f} | "
                         f"{ttt:.1f} | {r['final_relaxed_loss']:.4f} | {r['final_hard_loss']:.4f} |")
        lines.append('')

    path.write_text('\n'.join(lines))


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=list(ZOO))
    ap.add_argument('--backends', nargs='+', default=BACKENDS)
    ap.add_argument('--quick', action='store_true',
                    help='fewer steps/epochs, skip mnist_m')
    ap.add_argument('--no-convergence', action='store_true')
    args = ap.parse_args()

    models = [m for m in args.models if not (args.quick and m == 'mnist_m')]
    mani = manifest()
    out_dir = ARTIFACTS_ROOT / time.strftime('%Y%m%d-%H%M%S')
    out_dir.mkdir(parents=True)
    print(f"artifacts: {out_dir}")
    print(json.dumps(mani, indent=2))

    results = []
    for name in models:
        spec = ZOO[name]
        for backend in args.backends:
            print(f"[throughput] {name} / {backend} ...", flush=True)
            try:
                r = measure_throughput(spec, backend, args.quick)
                print(f"  {r['step_s_median']*1e3:.2f} ms/step, epoch {r['epoch_s']:.2f}s")
            except Exception as e:
                r = {'model': name, 'backend': backend, 'kind': 'throughput', 'error': repr(e)}
                print(f"  ERROR: {e!r}")
            results.append(r)
            (out_dir / 'results.json').write_text(json.dumps({'manifest': mani, 'results': results}, indent=2))

    if not args.no_convergence:
        for name in models:
            spec = ZOO[name]
            if not spec.convergence:
                continue
            epochs = CONVERGENCE_EPOCHS[name] // (10 if args.quick else 1)
            for backend in args.backends:
                print(f"[convergence] {name} / {backend} ({epochs} epochs) ...", flush=True)
                try:
                    r = measure_convergence(spec, backend, epochs)
                    print(f"  {r['train_s_total']:.1f}s, final relaxed {r['final_relaxed_loss']:.4f}, "
                          f"hard {r['final_hard_loss']:.4f}")
                except Exception as e:
                    r = {'model': name, 'backend': backend, 'kind': 'convergence', 'error': repr(e)}
                    print(f"  ERROR: {e!r}")
                results.append(r)
                (out_dir / 'results.json').write_text(json.dumps({'manifest': mani, 'results': results}, indent=2))

    ok = [r for r in results if 'error' not in r]
    write_summary(out_dir / 'summary.md', mani, ok)
    print(f"\nwrote {out_dir / 'summary.md'}")
    errors = [r for r in results if 'error' in r]
    if errors:
        print(f"{len(errors)} measurement(s) errored — see results.json")


if __name__ == '__main__':
    main()
