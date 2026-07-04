"""Oracle tests for the MLX -> torch -> compiled-C export path."""

import numpy as np
import pytest
import torch
import mlx.core as mx
import mlx.nn as mnn
import mlx.optimizers as mopt

from difflogic_mlx import LogicLayer, GroupSum
from difflogic_mlx.export import to_torch, compile_logic_net


def make_model(seed=3):
    mx.random.seed(seed)
    np.random.seed(seed)
    return mnn.Sequential(
        LogicLayer(32, 128),
        LogicLayer(128, 64),
        LogicLayer(64, 40),
        GroupSum(k=4, tau=10.),
    )


def binary_batch(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((n, dim)) > 0.5).astype(np.float32)


def test_to_torch_eval_parity():
    mm = make_model()
    tm = to_torch(mm)
    mm.eval(), tm.eval()
    x = binary_batch(64, 32)
    ym = np.array(mm(mx.array(x)))
    with torch.no_grad():
        yt = tm(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(ym, yt, atol=1e-6)


def test_to_torch_train_parity():
    mm = make_model(seed=4)
    tm = to_torch(mm)
    mm.train(), tm.train()
    x = np.random.default_rng(1).random((16, 32)).astype(np.float32)
    ym = np.array(mm(mx.array(x)))
    yt = tm(torch.from_numpy(x)).detach().numpy()
    np.testing.assert_allclose(ym, yt, rtol=1e-4, atol=1e-5)


def test_export_rejects_non_logic_modules():
    from benchmarks.zoo import MlxBinaryInput
    with pytest.raises(TypeError):
        to_torch([MlxBinaryInput(8), LogicLayer(8, 16), GroupSum(k=4)])


def test_compiled_c_end_to_end_after_training():
    """Train in MLX, export to C, verify predictions match MLX hard-gate eval."""
    mm = make_model(seed=5)

    # brief training so the exported gate choices come from learned weights
    X = mx.array(binary_batch(256, 32, seed=2))
    y = mx.array(np.random.default_rng(3).integers(0, 4, size=256))
    opt = mopt.Adam(learning_rate=0.05, bias_correction=True)

    def loss_fn(model, Xb, yb):
        return mnn.losses.cross_entropy(model(Xb), yb).mean()

    lvg = mnn.value_and_grad(mm, loss_fn)
    mm.train()
    for _ in range(20):
        loss, grads = lvg(mm, X, y)
        opt.update(mm, grads)
        mx.eval(mm.state, opt.state)

    mm.eval()
    x = binary_batch(200, 32, seed=4)  # not a multiple of 64: exercises padding
    counts_mlx = np.array(mm(mx.array(x))) * 10.  # undo tau -> integer counts
    net = compile_logic_net(mm, opt_level=0)
    counts_c = net(torch.from_numpy(x.astype(bool))).numpy()

    np.testing.assert_array_equal(np.rint(counts_mlx).astype(np.int64), counts_c)
    assert (counts_mlx.argmax(-1) == counts_c.argmax(-1)).all()
