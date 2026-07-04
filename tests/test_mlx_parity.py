"""Parity oracle: difflogic_mlx vs the difflogic PyTorch reference implementation.

The PyTorch `implementation='python'` path is the numerical ground truth (it is
the documented reference for the CUDA kernels). Every test builds a torch layer,
mirrors its weights and connection indices into an MLX layer, and asserts the
outputs/gradients agree. This suite is the promotion gate: benchmarks are only
meaningful while it is green.
"""

import numpy as np
import pytest
import torch

import mlx.core as mx
import mlx.nn as mlx_nn

from difflogic import LogicLayer as TorchLogicLayer, GroupSum as TorchGroupSum
from difflogic_mlx import LogicLayer as MlxLogicLayer, GroupSum as MlxGroupSum


def make_layer_pair(in_dim, out_dim, seed, grad_factor=1.):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tl = TorchLogicLayer(in_dim, out_dim, device='cpu', implementation='python',
                         grad_factor=grad_factor)
    ml = MlxLogicLayer(in_dim, out_dim, grad_factor=grad_factor)
    # mirror parameters and connections so both compute the same function
    ml.weights = mx.array(tl.weights.detach().numpy())
    ml._idx_a = mx.array(tl.indices[0].numpy().astype(np.int32))
    ml._idx_b = mx.array(tl.indices[1].numpy().astype(np.int32))
    return tl, ml


SHAPES = [(8, 16), (64, 32), (784, 2000)]


@pytest.mark.parametrize('in_dim,out_dim', SHAPES)
def test_forward_train_parity(in_dim, out_dim):
    tl, ml = make_layer_pair(in_dim, out_dim, seed=in_dim)
    tl.train(), ml.train()
    x = np.random.rand(32, in_dim).astype(np.float32)
    yt = tl(torch.from_numpy(x)).detach().numpy()
    ym = np.array(ml(mx.array(x)))
    np.testing.assert_allclose(ym, yt, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('in_dim,out_dim', SHAPES)
def test_forward_eval_parity(in_dim, out_dim):
    tl, ml = make_layer_pair(in_dim, out_dim, seed=in_dim + 1)
    tl.eval(), ml.eval()
    x = (np.random.rand(32, in_dim) > 0.5).astype(np.float32)
    yt = tl(torch.from_numpy(x)).detach().numpy()
    ym = np.array(ml(mx.array(x)))
    # hard gates on binary inputs: results are exactly 0/1
    np.testing.assert_allclose(ym, yt, atol=1e-6)
    assert set(np.unique(ym)).issubset({0.0, 1.0})


@pytest.mark.parametrize('in_dim,out_dim', SHAPES)
def test_grad_parity(in_dim, out_dim):
    tl, ml = make_layer_pair(in_dim, out_dim, seed=in_dim + 2)
    tl.train(), ml.train()
    x = np.random.rand(32, in_dim).astype(np.float32)
    r = np.random.randn(32, out_dim).astype(np.float32)

    xt = torch.from_numpy(x).requires_grad_(True)
    loss_t = (tl(xt) * torch.from_numpy(r)).sum()
    loss_t.backward()
    grad_w_t = tl.weights.grad.numpy()
    grad_x_t = xt.grad.numpy()

    def loss_m(model, xm):
        return (model(xm) * mx.array(r)).sum()

    _, grads = mlx_nn.value_and_grad(ml, loss_m)(ml, mx.array(x))
    grad_w_m = np.array(grads['weights'])
    grad_x_m = np.array(mx.grad(lambda xm: loss_m(ml, xm))(mx.array(x)))

    np.testing.assert_allclose(grad_w_m, grad_w_t, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(grad_x_m, grad_x_t, rtol=1e-3, atol=1e-4)


def test_grad_factor_scales_input_gradient():
    tl, ml = make_layer_pair(16, 16, seed=7, grad_factor=2.)
    _, ml1 = make_layer_pair(16, 16, seed=7, grad_factor=1.)
    ml1.weights, ml1._idx_a, ml1._idx_b = ml.weights, ml._idx_a, ml._idx_b
    ml.train(), ml1.train()
    x = np.random.rand(8, 16).astype(np.float32)

    def loss(model, xm):
        return model(xm).sum()

    g2 = np.array(mx.grad(lambda xm: loss(ml, xm))(mx.array(x)))
    g1 = np.array(mx.grad(lambda xm: loss(ml1, xm))(mx.array(x)))
    np.testing.assert_allclose(g2, 2. * g1, rtol=1e-5, atol=1e-6)

    # forward must be an exact identity w.r.t. grad_factor
    ml.eval(), ml1.eval()
    y2 = np.array(ml(mx.array(x)))
    y1 = np.array(ml1(mx.array(x)))
    np.testing.assert_allclose(y2, y1, atol=1e-6)

    # and match torch's GradFactor behavior
    xt = torch.from_numpy(x).requires_grad_(True)
    tl.train()
    tl(xt).sum().backward()
    np.testing.assert_allclose(g2, xt.grad.numpy(), rtol=1e-3, atol=1e-4)


def test_groupsum_parity():
    tg = TorchGroupSum(k=10, tau=30., device='cpu')
    mg = MlxGroupSum(k=10, tau=30.)
    x = np.random.rand(32, 2000).astype(np.float32)
    yt = tg(torch.from_numpy(x)).numpy()
    ym = np.array(mg(mx.array(x)))
    np.testing.assert_allclose(ym, yt, rtol=1e-5, atol=1e-6)


def test_stacked_network_parity():
    """Multi-layer net + GroupSum: forward and weight grads agree end to end."""
    dims = [(32, 64), (64, 64), (64, 40)]
    pairs = [make_layer_pair(i, o, seed=100 + n) for n, (i, o) in enumerate(dims)]
    tls = [p[0] for p in pairs]
    mls = [p[1] for p in pairs]
    tg, mg = TorchGroupSum(k=4, tau=10., device='cpu'), MlxGroupSum(k=4, tau=10.)

    x = np.random.rand(16, 32).astype(np.float32)
    labels = np.random.randint(0, 4, size=(16,))

    for tl, ml in pairs:
        tl.train(), ml.train()

    xt = torch.from_numpy(x)
    ht = xt
    for tl in tls:
        ht = tl(ht)
    logits_t = tg(ht)
    loss_t = torch.nn.functional.cross_entropy(logits_t, torch.from_numpy(labels))
    loss_t.backward()

    class MlxNet(mlx_nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = mls
            self.gs = mg

        def __call__(self, xm):
            for l in self.layers:
                xm = l(xm)
            return self.gs(xm)

    net = MlxNet()

    def loss_m(model, xm):
        return mlx_nn.losses.cross_entropy(model(xm), mx.array(labels)).mean()

    loss_val, grads = mlx_nn.value_and_grad(net, loss_m)(net, mx.array(x))

    np.testing.assert_allclose(float(loss_val), float(loss_t), rtol=1e-4, atol=1e-5)
    for n, tl in enumerate(tls):
        np.testing.assert_allclose(
            np.array(grads['layers'][n]['weights']), tl.weights.grad.numpy(),
            rtol=1e-3, atol=1e-4)
