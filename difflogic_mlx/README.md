# difflogic_mlx

MLX port of the difflogic training path for Apple Silicon. Mirrors the
`difflogic` PyTorch API:

```python
import mlx.core as mx
from difflogic_mlx import LogicLayer, GroupSum
import mlx.nn as nn

model = nn.Sequential(
    LogicLayer(784, 16_000),
    LogicLayer(16_000, 16_000),
    GroupSum(k=10, tau=30),
)
```

## What is ported

- `LogicLayer` — training mode (softmax-weighted relaxed gates, differentiable)
  and eval mode (hard argmax gates), `grad_factor`, `connections='random'`.
- `GroupSum`.
- Gradients come from MLX autograd; no custom kernels.

## Export to the C runtime

`difflogic_mlx.export` closes the deployment loop — train in MLX, run anywhere
the C export runs (host, Bela, Pd/SC, WASM, PRU):

```python
from difflogic_mlx.export import to_torch, compile_logic_net

net = compile_logic_net(model)        # -> ready-to-call CompiledLogicNet (.so)
tm = to_torch(model)                  # -> torch difflogic model, for any exporter,
                                      #    incl. embedded-difflogic's no-GroupSum
                                      #    CompiledLogicNet and PRU/WASM toolchain
```

Verified by `tests/test_mlx_export.py`: an MLX-trained model's compiled-C
predictions are bit-identical to its MLX hard-gate eval. This module is the
only part of the package that imports torch.

## What is not ported

- `PackBitsTensor` / bit-packed GPU inference (`tensor_packbits`, `groupbitsum`,
  the bitwise `eval` kernel). Deployment goes through `CompiledLogicNet`'s C
  export, which is framework-independent; train here, export there.
- `connections='unique'`.

## How it works

Every relaxed 2-input logic op is affine in the basis `{1, a, b, a*b}`, so the
softmax-weighted mixture of all 16 ops collapses to one 4-coefficient affine
form per neuron (`functional.OP_COEFFS`). The forward pass is two gathers plus
elementwise math — the same identity the upstream CUDA `backward_w` kernel
exploits. This keeps the whole layer expressible in stock MLX ops, so
`mx.compile` can fuse it and autograd differentiates it.

Connection indices are stored as underscore attributes (`_idx_a`, `_idx_b`) so
MLX excludes them from `parameters()`.

## Verification

`tests/test_mlx_parity.py` asserts parity against the difflogic PyTorch
reference implementation (`implementation='python'`): forward in train and
eval mode, gradients w.r.t. weights and inputs, `grad_factor`, `GroupSum`, and
a stacked network end to end. The benchmark harness additionally checks
training-trajectory equivalence: from an identical init and batch order, torch
and MLX reach the same loss to ~4 decimals after hundreds of Adam steps
(note `bias_correction=True` is required on `mlx.optimizers.Adam` to match
torch). Run with:

```bash
uv sync
uv run pytest
```
