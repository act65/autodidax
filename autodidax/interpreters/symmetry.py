"""
What happens to the output if you change the input in a simple way? Three changes:

- flip its sign:       f(-x) = f(x) is even, and f(-x) = -f(x) is odd
- scale it by c > 0:   f(c x) = c^k f(x) is homogeneous of degree k
- reorder it:          f(x[p]) = f(x) is invariant, and f(x[p]) = f(x)[p] equivariant,
                       for a permutation p of the first axis

For each value in the program, track how it changes. It is sound but not complete: every
symmetry that it reports is there, but there can be more.
"""
from typing import Any, NamedTuple, Optional, Tuple

import numpy as np

from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, min_p, reduce_min_p, where_p)
from autodidax.interpreters.fgrad import known_zero

ANY = "any"  # 0 is even and odd, and homogeneous of every degree

# What a permutation does along an axis. It moves along, or all of its elements are the same (so
# you can't tell if it moved), or it stays where it is.
MOVED, SAME, FIXED = "moved", "same", "fixed"

class Symmetry(NamedTuple):
    parity: Any                       # 1 is even, -1 is odd, or ANY. None is neither, as far as we know
    degree: Any                       # of homogeneity, ANY or None
    axes: Optional[Tuple[str, ...]]   # None if a permutation of the input does something else
    shape: Tuple[int, ...]
    n: int                            # the size of the axis of the input that is permuted, or 0

    @property
    def invariant(self): return self.n > 1 and self.axes is not None and MOVED not in self.axes
    @property
    def equivariant(self): return self.n > 1 and self.axes is not None and MOVED in self.axes

    def facts(self):
        out = []
        if self.parity == ANY: out.append("zero")
        elif self.parity: out.append("even" if self.parity == 1 else "odd")
        if self.degree not in (None, ANY):
            out.append(f"homogeneous of degree {self.degree:g}" if self.degree else "does not depend on the scale of the input")
        if self.invariant: out.append("does not depend on the order of the input")
        if self.equivariant: out.append("reorders with the input")
        return out

    def __str__(self): return ", ".join(self.facts()) or "no symmetry found"

def input_symmetry(shape, changes: bool, n) -> Symmetry:
    """`changes`: is this the input that is flipped, scaled and permuted? Others stay the same."""
    axes = tuple(MOVED if changes and i == 0 and n > 1 else FIXED for i in range(len(shape)))
    return Symmetry(-1 if changes else 1, 1 if changes else 0, axes, tuple(shape), n)

def constant(x, n) -> Symmetry:
    x = np.asarray(x)
    zero = known_zero(x)
    axes = tuple(SAME if x.size == 0 or np.all(x == np.take(x, [0], axis)) else FIXED for axis in range(x.ndim))
    if x.shape == (n, n) and SAME not in axes:
        # a matrix like the identity: permuting both the rows and the columns does nothing
        rest = x[~np.eye(n, dtype=bool)]
        if np.all(np.diag(x) == x[0, 0]) and np.all(rest == rest[0]): axes = (MOVED, MOVED)
    return Symmetry(ANY if zero else 1, ANY if zero else 0, axes, x.shape, n)

def lift(*xs):
    n = next(x.n for x in xs if isinstance(x, Symmetry))
    return [x if isinstance(x, Symmetry) else constant(x, n) for x in xs]

def agree(*xs):
    """the shared value, or None. ANY agrees with everything"""
    xs = [x for x in xs if x != ANY]
    if not xs: return ANY
    return xs[0] if all(x == xs[0] for x in xs) else None

def product(op, x, y):
    if ANY in (x, y): return ANY  # times 0
    return None if None in (x, y) else op(x, y)

def aligned(x: Symmetry, ndim):
    """axes, as numpy broadcasts them"""
    axes = tuple(SAME if d == 1 else ax for d, ax in zip(x.shape, x.axes))
    return (SAME,) * (ndim - len(axes)) + axes

def together(*axes):
    """of an elementwise operation"""
    kinds = set(axes) - {SAME}
    if not kinds: return SAME
    return kinds.pop() if len(kinds) == 1 else None

def elementwise_axes(*xs):
    if any(x.axes is None for x in xs): return None
    ndim = max(len(x.shape) for x in xs)
    axes = tuple(together(*a) for a in zip(*(aligned(x, ndim) for x in xs)))
    return None if None in axes else axes

symmetry_rules = {}

def elementwise(parity, degree):
    def rule(*xs):
        xs = lift(*xs)
        return Symmetry(parity(*(x.parity for x in xs)), degree(*(x.degree for x in xs)), elementwise_axes(*xs),
                        np.broadcast_shapes(*(x.shape for x in xs)), xs[0].n)
    return rule

unchanged = lambda x: 1 if x in (1, ANY) else None    # the same number as before
constant_degree = lambda x: 0 if x in (0, ANY) else None
symmetry_rules[add_p] = elementwise(agree, agree)
symmetry_rules[min_p] = elementwise(lambda x, y: agree(x, y) if -1 not in (x, y) else None, agree)
symmetry_rules[neg_p] = elementwise(lambda x: x, lambda x: x)
symmetry_rules[sin_p] = elementwise(lambda x: x, lambda k: ANY if k == ANY else constant_degree(k))
symmetry_rules[cos_p] = elementwise(lambda x: None if x is None else 1, constant_degree)
symmetry_rules[exp_p] = symmetry_rules[log_p] = elementwise(unchanged, constant_degree)
symmetry_rules[mul_p] = elementwise(lambda x, y: product(lambda a, b: a * b, x, y), lambda x, y: product(lambda a, b: a + b, x, y))
symmetry_rules[div_p] = elementwise(
    lambda x, y: product(lambda a, b: a * b, x, y) if y != ANY else None,
    lambda x, y: product(lambda a, b: a - b, x, y) if y != ANY else None)

# x > y is the same if both are scaled, but -x > -y is not
compare = elementwise(lambda x, y: 1 if unchanged(x) and unchanged(y) else None, lambda x, y: None if agree(x, y) is None else 0)
symmetry_rules[greater_p] = symmetry_rules[less_p] = compare
symmetry_rules[where_p] = elementwise(
    lambda c, x, y: agree(x, y) if unchanged(c) else None,
    lambda c, x, y: agree(x, y) if constant_degree(c) is not None else None)

def pow_rule(x, n):
    x_, n_ = lift(x, n)
    parity = 1 if unchanged(x_.parity) and unchanged(n_.parity) else None
    degree = 0 if constant_degree(x_.degree) is not None and constant_degree(n_.degree) is not None else None
    if not isinstance(n, Symmetry) and np.size(n) and np.all(np.equal(n, np.ravel(n)[0])):
        n = float(np.ravel(n)[0])
        if x_.parity == -1 and n % 1 == 0: parity = -1 if n % 2 else 1
        if x_.degree not in (None, ANY): degree = x_.degree * n
    return Symmetry(parity, degree, elementwise_axes(x_, n_), np.broadcast_shapes(x_.shape, n_.shape), x_.n)
symmetry_rules[pow_p] = pow_rule

def remove(xs, axis): return tuple(x for i, x in enumerate(xs) if i not in axis)

def reduce_rule(x, *, axis):
    # A sum does not depend on the order. So it does not matter what happened along those axes.
    return x._replace(axes=None if x.axes is None else remove(x.axes, axis), shape=remove(x.shape, axis))
symmetry_rules[reduce_sum_p] = reduce_rule
# the smallest of -x is not minus the smallest of x
symmetry_rules[reduce_min_p] = lambda x, *, axis: reduce_rule(x, axis=axis)._replace(parity=x.parity if x.parity in (1, ANY) else None)

def matmul_rule(x, y):
    # x @ y = reduce_sum(a * b, axes), see matmul_operands
    x, y = lift(x, y)
    insert = lambda t, i, v: t[:i] + (v,) + t[i:]
    def expand(z, i): return z._replace(axes=None if z.axes is None else insert(z.axes, i, SAME), shape=insert(z.shape, i, 1))
    a = expand(x, 0) if len(x.shape) == 1 else x
    b = expand(y, 1) if len(y.shape) == 1 else y
    a, b = expand(a, len(a.shape)), expand(b, len(b.shape) - 2)
    ndim = max(len(a.shape), len(b.shape))
    axes = (ndim - 2,) + (ndim - 3,) * (len(x.shape) == 1) + (ndim - 1,) * (len(y.shape) == 1)
    return reduce_rule(symmetry_rules[mul_p](a, b), axis=axes)
symmetry_rules[matmul_p] = matmul_rule

symmetry_rules[transpose_p] = lambda x, *, perm: x._replace(
    axes=None if x.axes is None else tuple(x.axes[i] for i in perm), shape=tuple(x.shape[i] for i in perm))

def broadcast_rule(x, *, shape, axes):
    if x.axes is None: return x._replace(shape=shape)
    old = iter(zip(x.shape, x.axes))
    new = tuple(SAME if i in axes else (lambda d, ax: SAME if d == 1 else ax)(*next(old)) for i in range(len(shape)))
    return x._replace(axes=new, shape=shape)
symmetry_rules[broadcast_p] = broadcast_rule
