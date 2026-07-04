# difflogic training benchmarks

Measures how long it takes to train difflogic models on this machine, comparing
the PyTorch reference implementation (CPU and MPS) against the `difflogic_mlx`
port (eager and `mx.compile`d). The CUDA implementation is not runnable on
macOS; torch numbers are the reference `implementation='python'` path.

```bash
uv run python -m benchmarks.run            # full suite
uv run python -m benchmarks.run --quick    # smoke run, skips mnist_m
uv run python -m benchmarks.run --models identity8 --backends mlx_compiled
```

## Model zoo (`zoo.py`)

Modeled on embedded-difflogic (GSoC'24) plus the difflogic README:

| model | architecture | task | measurement |
|---|---|---|---|
| `identity8` | 8→64→32→16→8, binary in/out | learn 8-bit identity (identity.ipynb) | throughput + convergence |
| `bytebeat16` | 16→32×6→16→8, binary in/out | learn a bytebeat formula, `t*(42&t>>10)&255` | throughput + convergence |
| `mnist_s` | 784→2000×3 → GroupSum(10) | synthetic-data classifier | throughput only |
| `mnist_m` | 784→16000×5 → GroupSum(10) (README model) | synthetic-data classifier | throughput only |

All datasets are generated (no downloads); runs are hermetic and seeded.

## Method

- **Throughput**: median step time over N timed steps after warmup (first step
  is measured separately — it includes `mx.compile` / graph warmup), projected
  to time-per-epoch for the spec's dataset and batch size. Device work is
  synchronized before each timestamp (`torch.mps.synchronize` / `mx.eval`).
- **Convergence** (real tasks only): fixed-epoch training where every backend
  starts from the *identical* initialization (weights and connection indices
  mirrored from the same torch CPU model) and sees the *identical* batch order.
  Records the loss curve with cumulative wall-clock, the final relaxed loss,
  and the final discretized (hard-gate) loss. Time-to-common-target is computed
  post hoc at the worst backend's final loss, so every backend is known to
  reach it.

The convergence run doubles as a training-equivalence oracle: with identical
init and data order, torch and MLX final losses agree to ~4 decimals; a
regression in the port shows up as trajectory divergence before it shows up in
speed. Two equivalence pitfalls are handled explicitly: torch RNG streams
differ across devices for the same seed (models are built on CPU and moved),
and `mlx.optimizers.Adam` defaults to `bias_correction=False` unlike torch
(set to `True`).

## Artifacts

Each run writes `benchmarks/artifacts/<timestamp>/` (untracked):

- `results.json` — manifest (chip, memory, OS, python/torch/mlx versions, git
  rev + dirty flag, seed) plus every measurement, written incrementally so a
  crashed run keeps its partial results
- `summary.md` — human-readable tables

Errors in one (model, backend) cell are recorded and skipped, never abort the
run.
