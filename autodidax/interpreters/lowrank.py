"""
Swap every matrix for a rank k approximation, and keep track of how wrong that is.

A matrix is stored as U diag(s) V^T, with orthonormal U (m, r) and V (n, r), and r <= k.
Then a product of n x n matrices costs O(n k^2), not O(n^3).

Each value also has an `error`: a bound on the Frobenius norm of (exact - approximation).
It covers everything that was cut off by lowering the rank, and what became of that later on.
It does not cover floating point rounding, see bounds.py for that.

What stays low rank by itself: matmul, transpose, scaling rows or columns. A sum of matrices
has the sum of their ranks, and an elementwise product has the product, so those are cut back
to k. Elementwise functions (exp, sin, ...) know nothing about rank. They need the full matrix.

Uses np.linalg, so this has to be the innermost interpreter: lowrank(grad(f)) works, but
grad(lowrank(f)) does not.
"""
from typing import NamedTuple, Optional

import numpy as np

from autodidax.core.array import ShapedArray, get_aval
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p, bind1,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, min_p, reduce_min_p, where_p)
from autodidax.core.tracer import Trace, Tracer, new_main
from autodidax.interpreters.bounds import ErrTrace, ErrTracer
from autodidax.interpreters.eval import impl_rules
from autodidax.tools.jvp import jvp

class Factors(NamedTuple):
    """U diag(s) V^T, with orthonormal columns, and s from large to small"""
    u: np.ndarray
    s: np.ndarray
    v: np.ndarray

class Approx:
    """Either an array, or the factors of a matrix. `error` bounds the Frobenius norm of what is missing."""
    def __init__(self, array=None, error=0., factors: Optional[Factors] = None):
        assert (array is None) != (factors is None)
        self._array, self.error, self.factors = array, float(error), factors

    @property
    def value(self) -> np.ndarray:
        """The full array. (This is what we try to avoid for large matrices.)"""
        if self.factors is None: return self._array
        u, s, v = self.factors
        return (u * s) @ v.T

    @property
    def aval(self):
        if self.factors is None: return get_aval(self._array)
        u, _, v = self.factors
        return ShapedArray((len(u), len(v)), u.dtype)

    @property
    def shape(self): return self.aval.shape

    @property
    def rank(self): return None if self.factors is None else len(self.factors.s)

    def __repr__(self):
        kind = "dense" if self.factors is None else f"rank {self.rank}"
        return f"Approx({self.aval.str_short()}, {kind}, error <= {self.error:.2g})"

class LowRankTracer(Tracer):
    def __init__(self, trace, approx: Approx):
        self._trace = trace
        self.approx = approx

    @property
    def aval(self):
        return self.approx.aval

class LowRankTrace(Trace):
    def pure(self, val):
        return LowRankTracer(self, compress(val, self.main.global_data))
    lift = pure

    def process_primitive(self, primitive, tracers, params):
        out = lowrank_rules[primitive](self.main.global_data, *(t.approx for t in tracers), **params)
        return [LowRankTracer(self, out)]

# --- to and from low rank

def compress(x, k, error=0.) -> Approx:
    """The best rank k approximation, for matrices of floats. Leaves other arrays alone."""
    if isinstance(x, Tracer):
        raise TypeError("lowrank needs concrete values. Try lowrank(grad(f)) instead of grad(lowrank(f))")
    x = np.asarray(x)
    if x.ndim != 2 or not np.issubdtype(x.dtype, np.floating) or x.size == 0:
        return Approx(x, error)
    if not np.all(np.isfinite(x)):
        return Approx(x, np.inf)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return truncate(Factors(u, s, vt.T), k, error)

def truncate(factors, k, error) -> Approx:
    u, s, v = factors
    return Approx(factors=Factors(u[:, :k], s[:k], v[:, :k]), error=error + np.linalg.norm(s[k:]))

def compress_product(a, b, k, error) -> Approx:
    """a @ b.T, for thin a and b. Never makes the full matrix."""
    (qa, ra), (qb, rb) = np.linalg.qr(a), np.linalg.qr(b)
    u, s, vt = np.linalg.svd(ra @ rb.T)
    r = len(s)
    return truncate(Factors(qa @ u[:, :r], s, qb @ vt[:r].T), k, error)

# --- norms of the approximation, that don't need the full matrix

def frobenius(x: Approx) -> float:
    return float(np.linalg.norm(np.ravel(x.value) if x.factors is None else x.factors.s))

def spectral(x: Approx) -> float:
    """the largest factor by which it can stretch a vector (or a bound on that)"""
    return frobenius(x) if x.factors is None else float(x.factors.s[0])

def largest(x: Approx) -> float:
    """a bound on the largest absolute value"""
    if x.factors is None: return float(np.max(np.abs(x.value), initial=0.))
    u, s, v = x.factors
    return float(np.max(np.linalg.norm(u * s, axis=1)) * np.max(np.linalg.norm(v, axis=1)))

def times(*xs) -> float:
    """infinity means unknown, but 0 times unknown is 0"""
    return 0. if 0. in xs else float(np.prod(xs))

def copies(x: Approx, shape) -> float:
    """Broadcasting makes this many copies of the error, so its norm grows by the square root"""
    return float(np.sqrt(np.prod(shape) / max(np.prod(x.shape), 1)))

# (k, *Approx) -> Approx
lowrank_rules = {}

def as_factors(x: Approx, shape):
    """
    (a, b) such that a @ b.T is x, broadcast to the shape of a matrix. Anything with fewer
    dims than a matrix has rank 1. Returns None for other arrays.
    """
    m, n = shape
    if x.factors is not None and x.shape == (m, n):
        return x.factors.u * x.factors.s, x.factors.v
    if len(x.shape) > 2 or not np.issubdtype(x.aval.dtype, np.floating): return None
    value = x.value if len(x.shape) == 2 else np.reshape(x.value, (1, -1))
    if value.shape[0] == 1: return np.ones((m, 1)), np.broadcast_to(value, (1, n)).T
    if value.shape[1] == 1: return np.broadcast_to(value, (m, 1)), np.ones((n, 1))
    return None

def binop_factors(x, y):
    shape = np.broadcast_shapes(x.shape, y.shape)
    # not if both are vectors or scalars
    if len(shape) != 2 or (x.factors is None and y.factors is None): return None
    factors = as_factors(x, shape), as_factors(y, shape)
    return None if None in [f if f is None else 0 for f in factors] else factors

def add_rule(k, x, y):
    shape = np.broadcast_shapes(x.shape, y.shape)
    error = times(x.error, copies(x, shape)) + times(y.error, copies(y, shape))
    factors = binop_factors(x, y)
    if factors is None:
        return compress(np.add(x.value, y.value), k, error)
    (a, b), (c, d) = factors
    return compress_product(np.hstack([a, c]), np.hstack([b, d]), k, error)
lowrank_rules[add_p] = add_rule

def mul_rule(k, x, y):
    # (x + e) * (y + f) = x y + e y + x f + e f
    shape = np.broadcast_shapes(x.shape, y.shape)
    e, f = times(x.error, copies(x, shape)), times(y.error, copies(y, shape))
    error = times(e, largest(y)) + times(largest(x), f) + times(e, f)
    factors = binop_factors(x, y)
    if factors is None:
        return compress(np.multiply(x.value, y.value), k, error)
    # (sum_i a_i b_i^T) * (sum_j c_j d_j^T) = sum_ij (a_i * c_j) (b_i * d_j)^T
    (a, b), (c, d) = factors
    khatri_rao = lambda p, q: (p[:, :, None] * q[:, None, :]).reshape(len(p), -1)
    return compress_product(khatri_rao(a, c), khatri_rao(b, d), k, error)
lowrank_rules[mul_p] = mul_rule

def matmul_rule(k, x, y):
    if x.factors is None and y.factors is None:
        # vectors, or stacks of matrices. with |x y| <= |x| |y| for Frobenius norms
        value = np.matmul(x.value, y.value)
        grow = lambda v, w: copies(v, (*np.broadcast_shapes(v.shape[:-2], w.shape[:-2]), *v.shape[-2:]))
        e, f = times(x.error, grow(x, y)), times(y.error, grow(y, x))
        return compress(value, k, times(e, frobenius(y)) + times(frobenius(x), f) + times(e, f))
    # |x y| <= (spectral norm of x) |y|
    error = times(x.error, spectral(y)) + times(spectral(x), y.error) + times(x.error, y.error)
    if x.factors is None or y.factors is None:
        if len(x.shape) == 1:
            u, s, v = y.factors
            return Approx(v @ (s * (u.T @ x.value)), error)
        if len(y.shape) == 1:
            u, s, v = x.factors
            return Approx(u @ (s * (v.T @ y.value)), error)
        return compress(np.matmul(x.value, y.value), k, error)
    (u, s, v), (a, t, b) = x.factors, y.factors
    core = (s[:, None] * (v.T @ a)) * t
    p, sigma, qt = np.linalg.svd(core, full_matrices=False)
    return truncate(Factors(u @ p, sigma, b @ qt.T), k, error)
lowrank_rules[matmul_p] = matmul_rule

def neg_rule(k, x):
    if x.factors is None: return Approx(np.negative(x.value), x.error)
    u, s, v = x.factors
    return Approx(factors=Factors(-u, s, v), error=x.error)
lowrank_rules[neg_p] = neg_rule

def transpose_rule(k, x, *, perm):
    if x.factors is None: return Approx(np.transpose(x.value, perm), x.error)
    u, s, v = x.factors
    return x if perm == (0, 1) else Approx(factors=Factors(v, s, u), error=x.error)
lowrank_rules[transpose_p] = transpose_rule

def reduce_sum_rule(k, x, *, axis):
    # |sum of n numbers| <= sqrt(n) |numbers|
    n = np.prod([x.shape[ax] for ax in axis], dtype=int)
    error = times(x.error, float(np.sqrt(n)))
    if x.factors is None or not axis:
        return compress(impl_rules[reduce_sum_p](x.value, axis=axis)[0], k, error)
    u, s, v = x.factors
    if len(axis) == 2: return Approx(u.sum(0) @ (s * v.sum(0)), error)
    return Approx(v @ (s * u.sum(0)) if axis == (0,) else u @ (s * v.sum(0)), error)
lowrank_rules[reduce_sum_p] = reduce_sum_rule

def broadcast_rule(k, x, *, shape, axes):
    error = times(x.error, copies(x, shape))
    return compress(impl_rules[broadcast_p](x.value, shape=shape, axes=axes)[0], k, error)
lowrank_rules[broadcast_p] = broadcast_rule

# --- elementwise functions, which need the full matrix

def largest_slope(f, x: Approx) -> float:
    """
    |f(x + e) - f(x)| <= |e| max |f'|, over all the values that x + e can have. To bound f',
    run two other interpreters: interval arithmetic of a jvp.
    """
    if x.error == 0: return 0.
    if not np.isfinite(x.error): return np.inf
    value = x.value
    with new_main(ErrTrace) as main:
        # a bound on the norm of the error is also a bound on each of its elements
        t = ErrTracer(ErrTrace(main), value, (value - x.error, value + x.error))
        _, slope = jvp(f, (t,), (np.ones_like(value),))
        bounds = slope.bounds if isinstance(slope, ErrTracer) else (slope, slope)
    slope = np.max(np.abs(bounds), initial=0.)
    return np.inf if np.isnan(slope) else float(slope)

def elementwise_rule(primitive):
    def rule(k, x):
        slope = largest_slope(lambda x: bind1(primitive, x), x)
        return compress(impl_rules[primitive](x.value)[0], k, times(x.error, slope))
    return rule
for p in [sin_p, cos_p, exp_p, log_p]:
    lowrank_rules[p] = elementwise_rule(p)

def div_rule(k, x, y):
    # times 1 / y, so it stays low rank if y is a scalar or a vector
    one = np.ones((), y.aval.dtype)
    slope = largest_slope(lambda y: bind1(div_p, one, y), y)
    return mul_rule(k, x, compress(np.divide(one, y.value), k, times(y.error, slope)))
lowrank_rules[div_p] = div_rule

def pow_rule(k, x, y):
    shape = np.broadcast_shapes(x.shape, y.shape)
    value, error = np.power(x.value, y.value), np.inf
    if y.error == 0:
        n = y.value  # not a tracer, so the jvp rule knows that it is constant
        error = times(x.error, copies(x, shape), largest_slope(lambda x: bind1(pow_p, x, n), x))
    elif x.error == 0:
        b = x.value
        error = times(y.error, copies(y, shape), largest_slope(lambda y: bind1(pow_p, b, y), y))
    return compress(value, k, error)
lowrank_rules[pow_p] = pow_rule

def compare_rule(op):
    def rule(k, x, y):
        # right, unless the numbers are so close that the error could change the answer
        x_value, y_value = x.value, y.value
        sure = x.error + y.error == 0 or np.all(np.abs(np.subtract(x_value, y_value)) > x.error + y.error)
        return Approx(op(x_value, y_value), 0. if sure else np.inf)
    return rule
lowrank_rules[greater_p] = compare_rule(np.greater)
lowrank_rules[less_p] = compare_rule(np.less)

def where_rule(k, cond, x, y):
    value = np.where(cond.value, x.value, y.value)
    error = times(x.error, copies(x, value.shape)) + times(y.error, copies(y, value.shape))
    return compress(value, k, error if cond.error == 0 else np.inf)
lowrank_rules[where_p] = where_rule

def min_rule(k, x, y):
    # changing x and y by e and f, changes the minimum by at most |e| + |f|
    value = np.minimum(x.value, y.value)
    return compress(value, k, times(x.error, copies(x, value.shape)) + times(y.error, copies(y, value.shape)))
lowrank_rules[min_p] = min_rule
lowrank_rules[reduce_min_p] = lambda k, x, *, axis: compress(np.min(x.value, axis), k, x.error)
