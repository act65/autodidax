"""
Which programs are linear? Or quadratic, or any other polynomial?

An abstract interpretation: for each value, as a function of all the inputs, track bounds on
the degrees of the terms that it can have. (lo, hi) = (1, 1) is linear, (0, 1) is affine and
(2, 2) is a quadratic form.

It is sound but not complete. If it says linear, then it is. But x*x - x*x + x is called
quadratic, because the rules don't know that something cancels.
"""
from typing import Any, List, NamedTuple

import numpy as np

from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p, bind,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, min_p, reduce_min_p, where_p)
from autodidax.interpreters.fgrad import known_zero
from autodidax.utils.prog import Jaxpr, Var

class Degree(NamedTuple):
    lo: float
    hi: float

    def __str__(self):
        if self.hi <= 0: return "constant"
        if self.hi == np.inf: return "not a polynomial"
        if self.hi == 1: return "linear" if self.lo == 1 else "affine"
        if self.hi == 2: return "quadratic"
        return f"polynomial of degree {self.hi}"

ZERO = Degree(np.inf, -np.inf)  # has no terms
CONSTANT = Degree(0, 0)
NOT_POLYNOMIAL = Degree(0, np.inf)

def degree_of(x) -> Degree:
    if isinstance(x, Degree): return x
    return ZERO if known_zero(x) else CONSTANT

def union(*xs):
    degrees = list(map(degree_of, xs))
    return Degree(min(d.lo for d in degrees), max(d.hi for d in degrees))

def product(x, y):
    x, y = degree_of(x), degree_of(y)
    return ZERO if ZERO in (x, y) else Degree(x.lo + y.lo, x.hi + y.hi)

# Inputs are a Degree if they depend on an input of the program, and otherwise a value.
# At least one is a Degree.
degree_rules = {}
degree_rules[add_p] = union
degree_rules[mul_p] = degree_rules[matmul_p] = product
for p in [neg_p, reduce_sum_p, transpose_p, broadcast_p]:
    degree_rules[p] = lambda x, **params: x
for p in [sin_p, cos_p, exp_p, log_p, greater_p, less_p, min_p, reduce_min_p]:
    degree_rules[p] = lambda *xs, **params: NOT_POLYNOMIAL

degree_rules[div_p] = lambda x, y: NOT_POLYNOMIAL if isinstance(y, Degree) else x
degree_rules[where_p] = lambda cond, x, y: NOT_POLYNOMIAL if isinstance(cond, Degree) else union(x, y)

def pow_degree(x, n):
    if isinstance(n, Degree) or np.size(n) == 0 or np.any(np.less(n, 0)) or np.any(np.mod(n, 1)):
        return NOT_POLYNOMIAL
    n_min, n_max = int(np.min(n)), int(np.max(n))
    if x == ZERO:
        return ZERO if n_min > 0 else CONSTANT
    # inf * 0 is nan, but x ** 0 = 1
    return Degree(x.lo * n_min if n_min else 0, x.hi * n_max if n_max else 0)
degree_rules[pow_p] = pow_degree

def degrees_jaxpr(jaxpr: Jaxpr, args: List[Any]) -> List[Any]:
    env = dict(zip(jaxpr.in_binders, args))
    read = lambda x: env[x] if type(x) is Var else x.val
    for eqn in jaxpr.eqns:
        inputs = list(map(read, eqn.inputs))
        if not any(isinstance(x, Degree) for x in inputs):
            outs = bind(eqn.primitive, *inputs, **eqn.params)  # a constant, which we need the value of
        elif 'jaxpr' in eqn.params:  # e.g. jit
            outs = degrees_jaxpr(eqn.params['jaxpr'], inputs)
        else:
            outs = [degree_rules[eqn.primitive](*inputs, **eqn.params)]
        env.update(zip(eqn.out_binders, outs))
    return list(map(read, jaxpr.outs))
