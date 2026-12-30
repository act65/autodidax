"""
Prove that a program is convex (or concave), from the rules of convex analysis.

For each number in an array, track what is known about it as a function of all the inputs:
its curvature, its sign, and the curvature of its logarithm. That last one is why this can
see that log(exp(x) + exp(y)) is convex: exp(x) is log-convex, and so are sums of those.

It is sound but not complete. If it says convex, then it is (where the program is defined).
But it does not see that x @ A @ x is convex, or that x*x*x*x is x^4.
"""
from typing import NamedTuple

import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, min_p, reduce_min_p, where_p,
    matmul_operands)
from autodidax.interpreters.eval import impl_rules

class Curvature(NamedTuple):
    """Arrays of booleans, with the shape of the value. False means unknown."""
    convex: np.ndarray
    concave: np.ndarray
    nonneg: np.ndarray
    nonpos: np.ndarray
    # f >= 0, and f(t x + (1-t) y) <= f(x)^t f(y)^(1-t), or >= for concave
    logconvex: np.ndarray
    logconcave: np.ndarray

    @property
    def affine(self): return self.convex & self.concave

    def __str__(self):
        if np.all(self.affine): return "affine"
        if np.all(self.convex): return "convex"
        if np.all(self.concave): return "concave"
        if np.all(self.convex | self.concave): return "partly convex, partly concave"
        return "unknown"

def known(shape, convex=False, concave=False, nonneg=False, nonpos=False, logconvex=False, logconcave=False):
    convex, concave, nonneg, nonpos, logconvex, logconcave = (
        np.broadcast_to(np.asarray(v, bool), shape) for v in (convex, concave, nonneg, nonpos, logconvex, logconcave))
    # what follows from the rest
    return Curvature(convex | logconvex, concave, nonneg | logconvex | logconcave, nonpos,
                     logconvex, logconcave | (nonneg & concave))

def curvature_of(x) -> Curvature:
    if isinstance(x, Curvature): return x
    x = np.asarray(x)
    if x.dtype == bool: x = x.astype(int)
    ok = np.isfinite(x)
    return known(x.shape, ok, ok, x >= 0, x <= 0, ok & (x >= 0), ok & (x >= 0))

def shape_of(x): return x.convex.shape if isinstance(x, Curvature) else np.shape(x)
def out_shape(*xs): return np.broadcast_shapes(*map(shape_of, xs))
def each(f, x: Curvature): return Curvature(*map(f, x))

convexity_rules = {}

def add_rule(x, y):
    shape, x, y = out_shape(x, y), curvature_of(x), curvature_of(y)
    return known(shape, x.convex & y.convex, x.concave & y.concave, x.nonneg & y.nonneg,
                 x.nonpos & y.nonpos, x.logconvex & y.logconvex)
convexity_rules[add_p] = add_rule

def neg_rule(x):
    return known(shape_of(x), x.concave, x.convex, x.nonpos, x.nonneg)
convexity_rules[neg_p] = neg_rule

def scale(c, x):
    c, shape = np.asarray(c), out_shape(c, x)
    pick = lambda up, down: np.where(c > 0, up, np.where(c < 0, down, np.equal(c, 0))) & np.isfinite(c)
    return known(shape, pick(x.convex, x.concave), pick(x.concave, x.convex), pick(x.nonneg, x.nonpos),
                 pick(x.nonpos, x.nonneg), pick(x.logconvex, False), pick(x.logconcave, False))

def mul_rule(x, y):
    if not isinstance(x, Curvature): return scale(x, y)
    if not isinstance(y, Curvature): return scale(y, x)
    if x is y: return pow_rule(x, 2)
    return known(out_shape(x, y), nonneg=(x.nonneg & y.nonneg) | (x.nonpos & y.nonpos),
                 nonpos=(x.nonneg & y.nonpos) | (x.nonpos & y.nonneg),
                 logconvex=x.logconvex & y.logconvex, logconcave=x.logconcave & y.logconcave)
convexity_rules[mul_p] = mul_rule

def pow_rule(x, n):
    if not isinstance(x, Curvature):  # c^n = exp(n log(c))
        c = np.asarray(x, float)
        out = exp_rule(scale(np.log(np.where(c > 0, c, 1.)), n))
        return each(lambda v: v & (c > 0), out)
    if isinstance(n, Curvature):
        return known(out_shape(x, n), nonneg=x.nonneg)
    n = np.asarray(n)
    whole = np.equal(np.mod(n, 1), 0)
    even, odd = whole & np.equal(np.mod(n, 2), 0), whole & np.equal(np.mod(n, 2), 1)
    # x^n for x >= 0 goes up if n > 0 and down if n < 0. It is only concave for 0 < n < 1.
    # If n is not whole, then there is nothing to say about x < 0, because x^n is undefined.
    nonneg = x.nonneg | ~whole
    up, down = n >= 1, n < 0
    root = (n > 0) & (n < 1)
    # a convex function that is positive can be raised to a power. But only if that is known:
    # the points where x > 0 are not a convex set. (They are if x is concave.)
    convex = (up & x.convex & x.nonneg) | (down & x.concave & nonneg) | (~whole & up & x.affine)
    concave = root & x.concave
    # for x <= 0, look at (-x)^n
    mirrored = (up & x.concave & x.nonpos) | (down & x.convex & x.nonpos)
    convex = convex | (even & mirrored) | (even & up & x.affine)
    concave = concave | (odd & mirrored)
    one = np.equal(n, 1)
    zero = np.equal(n, 0)
    pick = lambda general, same: np.where(one, same, np.where(zero, True, general))
    return known(out_shape(x, n), pick(convex, x.convex), pick(concave, x.concave),
                 pick(even | nonneg, x.nonneg), np.where(zero, False, x.nonpos & odd),
                 pick(np.where(down, x.logconcave, x.logconvex) & ~zero, x.logconvex),
                 pick(np.where(down, x.logconvex, x.logconcave) & ~zero, x.logconcave))
convexity_rules[pow_p] = pow_rule

def div_rule(x, y):
    if isinstance(y, Curvature): return mul_rule(x, pow_rule(y, -1))
    with np.errstate(divide='ignore', invalid='ignore'):
        return scale(np.divide(1., y), x)
convexity_rules[div_p] = div_rule

def exp_rule(x):
    return known(shape_of(x), convex=x.convex, nonneg=True, logconvex=x.convex, logconcave=x.concave)
convexity_rules[exp_p] = exp_rule

convexity_rules[log_p] = lambda x: known(shape_of(x), convex=x.logconvex, concave=x.logconcave | x.concave)
convexity_rules[sin_p] = convexity_rules[cos_p] = lambda x: known(shape_of(x))
convexity_rules[greater_p] = convexity_rules[less_p] = lambda x, y: known(out_shape(x, y), nonneg=True)

def reduce_sum_rule(x, *, axis):
    n = np.prod([shape_of(x)[ax] for ax in axis], dtype=int)
    x = each(lambda v: np.all(v, axis), x)
    return x if n == 1 else known(shape_of(x), x.convex, x.concave, x.nonneg, x.nonpos, x.logconvex)
convexity_rules[reduce_sum_p] = reduce_sum_rule

def matmul_rule(x, y):
    fields = lambda z: z if isinstance(z, Curvature) else [z]
    _, _, axes = matmul_operands(fields(x)[0], fields(y)[0])
    left = [matmul_operands(v, fields(y)[0])[0] for v in fields(x)]
    right = left if x is y and len(shape_of(x)) == 1 else [matmul_operands(fields(x)[0], v)[1] for v in fields(y)]
    a = Curvature(*left) if isinstance(x, Curvature) else left[0]
    b = Curvature(*right) if isinstance(y, Curvature) else right[0]
    if x is y and len(shape_of(x)) == 1:  # the dot product with itself is a sum of squares
        return reduce_sum_rule(pow_rule(x, 2), axis=(0,))
    return reduce_sum_rule(mul_rule(a, b), axis=axes)
convexity_rules[matmul_p] = matmul_rule

def min_rule(x, y):
    shape, x, y = out_shape(x, y), curvature_of(x), curvature_of(y)
    return known(shape, concave=x.concave & y.concave, nonneg=x.nonneg & y.nonneg,
                 nonpos=x.nonpos | y.nonpos, logconcave=x.logconcave & y.logconcave)
convexity_rules[min_p] = min_rule

def reduce_min_rule(x, *, axis):
    every = lambda v: np.all(v, axis)
    n = np.prod([shape_of(x)[ax] for ax in axis], dtype=int)
    if n == 1: return each(every, x)
    return known(every(x.concave).shape, concave=every(x.concave), nonneg=every(x.nonneg),
                 nonpos=np.any(x.nonpos, axis), logconcave=every(x.logconcave))
convexity_rules[reduce_min_p] = reduce_min_rule

def where_rule(cond, x, y):
    shape, x, y = out_shape(cond, x, y), curvature_of(x), curvature_of(y)
    if isinstance(cond, Curvature):
        return known(shape, nonneg=x.nonneg & y.nonneg, nonpos=x.nonpos & y.nonpos)
    return Curvature(*(np.broadcast_to(np.where(cond, a, b), shape) for a, b in zip(x, y)))
convexity_rules[where_p] = where_rule

for p in [transpose_p, broadcast_p]:
    convexity_rules[p] = lambda x, p=p, **params: each(lambda v: impl_rules[p](v, **params)[0], x)
