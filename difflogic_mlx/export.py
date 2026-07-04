"""Export MLX-trained difflogic models to the C runtime.

`to_torch` mirrors a difflogic_mlx model into the equivalent torch difflogic
model (same weights, same connections). That torch model is what every
existing exporter consumes:

- difflogic's `CompiledLogicNet` (GroupSum-headed classifiers -> unrolled C,
  bit-parallel inference; `compile_logic_net` below is a one-call wrapper)
- embedded-difflogic's tweaked `CompiledLogicNet` (nets without GroupSum,
  e.g. synthesis nets with binary outputs) and its PRU/WASM/Pd/SC toolchain

This module is the only part of difflogic_mlx that imports torch; keep it out
of __init__ so the core package stays torch-free.
"""

import numpy as np
import torch
import mlx.core as mx
import mlx.nn as mnn

from difflogic import LogicLayer as TorchLogicLayer, GroupSum as TorchGroupSum
from difflogic.compiled_model import CompiledLogicNet

from .difflogic import LogicLayer as MlxLogicLayer, GroupSum as MlxGroupSum


def _modules(model):
    if isinstance(model, mnn.Sequential):
        return list(model.layers)
    return list(model)


def to_torch(model) -> torch.nn.Sequential:
    """Mirror an MLX difflogic model into a torch difflogic model.

    Accepts an mlx.nn.Sequential (or iterable) of difflogic_mlx LogicLayer /
    GroupSum modules. Other module types (e.g. input/output encodings) are not
    part of the logic net and must be applied outside the exported model.
    """
    out = []
    for m in _modules(model):
        if isinstance(m, MlxLogicLayer):
            tl = TorchLogicLayer(m.in_dim, m.out_dim, device='cpu', implementation='python')
            with torch.no_grad():
                tl.weights.copy_(torch.from_numpy(np.array(m.weights)))
            tl.indices = (
                torch.from_numpy(np.array(m._idx_a, dtype=np.int64)),
                torch.from_numpy(np.array(m._idx_b, dtype=np.int64)),
            )
            out.append(tl)
        elif isinstance(m, MlxGroupSum):
            out.append(TorchGroupSum(k=m.k, tau=m.tau, device='cpu'))
        else:
            raise TypeError(
                'cannot export module of type {}; expected difflogic_mlx '
                'LogicLayer or GroupSum (encodings are host-side preprocessing '
                'and are not part of the logic net)'.format(type(m)))
    model_t = torch.nn.Sequential(*out)
    model_t.eval()
    return model_t


def compile_logic_net(model, num_bits=64, cpu_compiler='gcc', opt_level=1,
                      save_lib_path=None, verbose=False) -> CompiledLogicNet:
    """MLX model -> compiled bit-parallel C inference library, in one call.

    Requires a GroupSum-headed model (upstream CompiledLogicNet contract).
    Returns the ready-to-call CompiledLogicNet.
    """
    net = CompiledLogicNet(to_torch(model), num_bits=num_bits,
                           cpu_compiler=cpu_compiler, verbose=verbose)
    net.compile(opt_level=opt_level, save_lib_path=save_lib_path, verbose=verbose)
    return net
