import numpy as np
import mlx.core as mx
import mlx.nn as nn

from .functional import OP_COEFFS, apply_coeffs


class LogicLayer(nn.Module):
    """MLX port of difflogic.LogicLayer (the differentiable logic gate layer).

    Training mode computes the softmax-weighted mixture of the 16 relaxed binary
    ops; eval mode uses the argmax gate. Connection indices are fixed
    (non-trainable) and stored as underscore attributes so MLX excludes them
    from parameters().
    """

    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            grad_factor: float = 1.,
            connections: str = 'random',
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.grad_factor = grad_factor
        self.weights = mx.random.normal((out_dim, 16))

        self.connections = connections
        assert self.connections in ['random'], self.connections
        a, b = self.get_connections(self.connections)
        self._idx_a = a
        self._idx_b = b

    def __call__(self, x):
        assert x.shape[-1] == self.in_dim, (x.shape, self.in_dim)
        if self.grad_factor != 1.:
            # identity forward, gradient scaled by grad_factor
            fx = self.grad_factor * x
            x = fx - mx.stop_gradient(fx - x)

        a = mx.take(x, self._idx_a, axis=-1)
        b = mx.take(x, self._idx_b, axis=-1)

        if self.training:
            c = mx.softmax(self.weights, axis=-1) @ OP_COEFFS
        else:
            c = OP_COEFFS[mx.argmax(self.weights, axis=-1)]
        return apply_coeffs(a, b, c)

    def get_connections(self, connections):
        assert self.out_dim * 2 >= self.in_dim, 'The number of neurons ({}) must not be smaller than half of the ' \
                                                'number of inputs ({}) because otherwise not all inputs could be ' \
                                                'used or considered.'.format(self.out_dim, self.in_dim)
        if connections == 'random':
            c = np.random.permutation(2 * self.out_dim) % self.in_dim
            c = np.random.permutation(self.in_dim)[c]
            c = c.reshape(2, self.out_dim)
            return mx.array(c[0], dtype=mx.int32), mx.array(c[1], dtype=mx.int32)
        else:
            raise ValueError(connections)

    def _extra_repr(self):
        return '{}, {}, {}'.format(self.in_dim, self.out_dim, 'train' if self.training else 'eval')


class GroupSum(nn.Module):
    """MLX port of difflogic.GroupSum: sum neuron groups into k outputs, divided by tau."""

    def __init__(self, k: int, tau: float = 1.):
        super().__init__()
        self.k = k
        self.tau = tau

    def __call__(self, x):
        assert x.shape[-1] % self.k == 0, (x.shape, self.k)
        return x.reshape(*x.shape[:-1], self.k, x.shape[-1] // self.k).sum(-1) / self.tau

    def _extra_repr(self):
        return 'k={}, tau={}'.format(self.k, self.tau)
