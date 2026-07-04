import mlx.core as mx

# | id | Operator             | AB=00 | AB=01 | AB=10 | AB=11 |
# |----|----------------------|-------|-------|-------|-------|
# | 0  | 0                    | 0     | 0     | 0     | 0     |
# | 1  | A and B              | 0     | 0     | 0     | 1     |
# | 2  | not(A implies B)     | 0     | 0     | 1     | 0     |
# | 3  | A                    | 0     | 0     | 1     | 1     |
# | 4  | not(B implies A)     | 0     | 1     | 0     | 0     |
# | 5  | B                    | 0     | 1     | 0     | 1     |
# | 6  | A xor B              | 0     | 1     | 1     | 0     |
# | 7  | A or B               | 0     | 1     | 1     | 1     |
# | 8  | not(A or B)          | 1     | 0     | 0     | 0     |
# | 9  | not(A xor B)         | 1     | 0     | 0     | 1     |
# | 10 | not(B)               | 1     | 0     | 1     | 0     |
# | 11 | B implies A          | 1     | 0     | 1     | 1     |
# | 12 | not(A)               | 1     | 1     | 0     | 0     |
# | 13 | A implies B          | 1     | 1     | 0     | 1     |
# | 14 | not(A and B)         | 1     | 1     | 1     | 0     |
# | 15 | 1                    | 1     | 1     | 1     | 1     |
#
# Every relaxed operator is affine in the basis {1, a, b, a*b}:
#   op_i(a, b) = c0 + c1*a + c2*b + c3*a*b
# so a weighted mixture of all 16 collapses to a single 4-coefficient affine form.
# (The CUDA backward_w kernel exploits the same fact: it accumulates only 4 partial
# sums and reconstructs all 16 weight gradients from them.)
OP_COEFFS = mx.array([
    [0, 0, 0, 0],     # 0:  0
    [0, 0, 0, 1],     # 1:  a and b
    [0, 1, 0, -1],    # 2:  not(a implies b)
    [0, 1, 0, 0],     # 3:  a
    [0, 0, 1, -1],    # 4:  not(b implies a)
    [0, 0, 1, 0],     # 5:  b
    [0, 1, 1, -2],    # 6:  a xor b
    [0, 1, 1, -1],    # 7:  a or b
    [1, -1, -1, 1],   # 8:  not(a or b)
    [1, -1, -1, 2],   # 9:  not(a xor b)
    [1, 0, -1, 0],    # 10: not(b)
    [1, 0, -1, 1],    # 11: b implies a
    [1, -1, 0, 0],    # 12: not(a)
    [1, -1, 0, 1],    # 13: a implies b
    [1, 0, 0, -1],    # 14: not(a and b)
    [1, 0, 0, 0],     # 15: 1
], dtype=mx.float32)


def apply_coeffs(a, b, c):
    """Evaluate the affine form c0 + c1*a + c2*b + c3*a*b.

    a, b: (..., out_dim) gathered inputs; c: (out_dim, 4) coefficients.
    """
    return c[..., 0] + c[..., 1] * a + c[..., 2] * b + c[..., 3] * (a * b)


def bin_op_s(a, b, w):
    """Weighted mixture of the 16 relaxed binary ops.

    a, b: (..., out_dim); w: (out_dim, 16) mixture weights (rows sum to 1).
    Numerically equal to sum_i w[..., i] * op_i(a, b).
    """
    return apply_coeffs(a, b, w @ OP_COEFFS)
