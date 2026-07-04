"""Model zoo for difflogic training benchmarks.

Models follow embedded-difflogic (GSoC'24 "Differentiable Logic for Interactive
Systems and Generative Music") plus the MNIST architecture from the difflogic
README:

- identity8:  8-bit identity function through binary encode/decode
              (identity.ipynb EightBitNet: 8 -> 64 -> 32 -> 16 -> 8)
- bytebeat16: bytebeat-style synthesis, 16-bit time in, 8-bit sample out
              (bytebeat.ipynb BinaryBytebeatNet: 16 -> 32 x6 -> 16 -> 8)
- mnist_s:    small MNIST-scale classifier (synthetic data, throughput only)
- mnist_m:    the difflogic README model, 784 -> 16k x5 -> GroupSum(10)
              (synthetic data, throughput only)

Every model is defined once as a spec and built for either framework. For
convergence runs, the MLX model is initialized from the torch model's weights
and connection indices so both start from the identical function.
"""

import numpy as np
import torch
import torch.nn as tnn
import mlx.core as mx
import mlx.nn as mnn

from difflogic import LogicLayer as TorchLogicLayer, GroupSum as TorchGroupSum
from difflogic_mlx import LogicLayer as MlxLogicLayer, GroupSum as MlxGroupSum


# ----------------------------------------------------------------------------
# encodings (from embedded-difflogic utils.py, vectorized)
# ----------------------------------------------------------------------------

class TorchBinaryInput(tnn.Module):
    def __init__(self, num_bits):
        super().__init__()
        self.register_buffer('masks', (1 << torch.arange(num_bits))[None, :])

    def forward(self, x):
        return ((x.long()[:, None] & self.masks) != 0).float()


class TorchBinaryOutput(tnn.Module):
    def __init__(self, num_bits):
        super().__init__()
        self.register_buffer('factors', 2. ** torch.arange(num_bits, dtype=torch.float32))

    def forward(self, x):
        return (x * self.factors).sum(-1)


class MlxBinaryInput(mnn.Module):
    def __init__(self, num_bits):
        super().__init__()
        self._masks = mx.left_shift(mx.array(1), mx.arange(num_bits))[None, :]

    def __call__(self, x):
        return ((x.astype(mx.int32)[:, None] & self._masks) != 0).astype(mx.float32)


class MlxBinaryOutput(mnn.Module):
    def __init__(self, num_bits):
        super().__init__()
        self._factors = 2. ** mx.arange(num_bits, dtype=mx.float32)

    def __call__(self, x):
        return (x * self._factors).sum(-1)


# ----------------------------------------------------------------------------
# specs
# ----------------------------------------------------------------------------

class Spec:
    def __init__(self, name, layer_dims, in_bits=None, out_bits=None,
                 group_k=None, group_tau=1., loss='mse', lr=0.1, batch_size=64,
                 dataset='', convergence=False):
        self.name = name
        self.layer_dims = layer_dims          # [(in, out), ...]
        self.in_bits = in_bits                # BinaryInput width (None = raw bits in)
        self.out_bits = out_bits              # BinaryOutput width (None = GroupSum head)
        self.group_k = group_k
        self.group_tau = group_tau
        self.loss = loss                      # 'mse' | 'ce'
        self.lr = lr
        self.batch_size = batch_size
        self.dataset = dataset
        self.convergence = convergence        # real task with a loss target vs throughput-only

    @property
    def num_gates(self):
        return sum(o for _, o in self.layer_dims)


def _chain(dims):
    return list(zip(dims[:-1], dims[1:]))


ZOO = {
    'identity8': Spec(
        'identity8', _chain([8, 64, 32, 16, 8]), in_bits=8, out_bits=8,
        loss='mse', lr=0.1, batch_size=64, dataset='identity8', convergence=True),
    'bytebeat16': Spec(
        'bytebeat16', _chain([16, 32, 32, 32, 32, 32, 32, 16, 8]), in_bits=16, out_bits=8,
        loss='mse', lr=0.1, batch_size=256, dataset='bytebeat16', convergence=True),
    'mnist_s': Spec(
        'mnist_s', _chain([784, 2000, 2000, 2000]), group_k=10, group_tau=10.,
        loss='ce', lr=0.01, batch_size=128, dataset='mnist_synth', convergence=False),
    'mnist_m': Spec(
        'mnist_m', _chain([784, 16000, 16000, 16000, 16000, 16000]), group_k=10, group_tau=30.,
        loss='ce', lr=0.01, batch_size=128, dataset='mnist_synth', convergence=False),
}


# ----------------------------------------------------------------------------
# datasets (hermetic: generated, no downloads)
# ----------------------------------------------------------------------------

def bytebeat_formula(t):
    # "crowd" by viznut: t*(42&t>>10), truncated to 8 bits
    return (t * (42 & (t >> 10))) & 255


def make_dataset(spec, rng):
    """Returns (X, y) as numpy arrays in the model's input/output domain."""
    if spec.dataset == 'identity8':
        X = np.arange(256, dtype=np.float32)
        return X, X.copy()
    if spec.dataset == 'bytebeat16':
        t = np.arange(2 ** 14, dtype=np.int64)
        y = bytebeat_formula(t).astype(np.float32)
        return t.astype(np.float32), y
    if spec.dataset == 'mnist_synth':
        n = 60_000
        X = (rng.random((n, 784)) > 0.5).astype(np.float32)
        y = rng.integers(0, 10, size=n).astype(np.int64)
        return X, y
    raise ValueError(spec.dataset)


# ----------------------------------------------------------------------------
# model builders
# ----------------------------------------------------------------------------

def build_torch(spec, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mods = []
    if spec.in_bits:
        mods.append(TorchBinaryInput(spec.in_bits))
    for i, o in spec.layer_dims:
        mods.append(TorchLogicLayer(i, o, device=device, implementation='python'))
    if spec.out_bits:
        mods.append(TorchBinaryOutput(spec.out_bits))
    else:
        mods.append(TorchGroupSum(k=spec.group_k, tau=spec.group_tau, device=device))
    return tnn.Sequential(*mods).to(device)


def build_mlx(spec, seed, from_torch=None):
    """Build the MLX model; if from_torch is given, mirror its weights/indices."""
    mx.random.seed(seed)
    np.random.seed(seed)
    mods = []
    if spec.in_bits:
        mods.append(MlxBinaryInput(spec.in_bits))
    for i, o in spec.layer_dims:
        mods.append(MlxLogicLayer(i, o))
    if spec.out_bits:
        mods.append(MlxBinaryOutput(spec.out_bits))
    else:
        mods.append(MlxGroupSum(k=spec.group_k, tau=spec.group_tau))
    model = mnn.Sequential(*mods)

    if from_torch is not None:
        t_layers = [m for m in from_torch if isinstance(m, TorchLogicLayer)]
        m_layers = [m for m in model.layers if isinstance(m, MlxLogicLayer)]
        assert len(t_layers) == len(m_layers)
        for tl, ml in zip(t_layers, m_layers):
            ml.weights = mx.array(tl.weights.detach().cpu().numpy())
            ml._idx_a = mx.array(tl.indices[0].cpu().numpy().astype(np.int32))
            ml._idx_b = mx.array(tl.indices[1].cpu().numpy().astype(np.int32))
    return model
