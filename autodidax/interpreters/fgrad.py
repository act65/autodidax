from functools import reduce

import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.tracer import Tracer, Trace
from autodidax.core.utils import unzip2
from autodidax.core.primitives import (
    add_p, mul_p, sin_p, cos_p, neg_p, div_p, pow_p, matmul_p, exp_p, log_p,
    reduce_sum_p, greater_p, less_p, transpose_p, broadcast_p,
    min_p, reduce_min_p, where_p,
    add, mul, sin, cos, neg, div, pow, matmul, exp, log,
    reduce_sum, greater, less, transpose, broadcast,
    minimum, reduce_min, where, expand_dims
)

def zeros_like(val):
    aval = get_aval(val)
    return np.zeros(aval.shape, aval.dtype)

class JVPTracer(Tracer):
    def __init__(self, trace, primal, tangent):
        self._trace = trace
        self.primal = primal
        self.tangent = tangent

    @property
    def aval(self):
        return get_aval(self.primal)

class JVPTrace(Trace):
    pure = lift = lambda self, val: JVPTracer(self, val, zeros_like(val))

    def process_primitive(self, primitive, tracers, params):
        primals_in, tangents_in = unzip2((t.primal, t.tangent) for t in tracers)
        jvp_rule = jvp_rules[primitive]
        primal_outs, tangent_outs = jvp_rule(primals_in, tangents_in, **params)
        return [JVPTracer(self, x, t) for x, t in zip(primal_outs, tangent_outs)]

jvp_rules = {}

# NOTE. These rules must be written with autodidax primitives, never np.* functions.
# The primals and tangents may themselves be tracers (of an outer jvp, vmap or
# make_jaxpr), and only primitives go through `bind`.

def known_zero(t):
    """True for tangents that are concretely zero, e.g. those of constants."""
    return not isinstance(t, Tracer) and not np.any(t)

def tangent_sum(out, *terms):
    """
    The sum of f(t) over the pairs (t, f) in terms, where each f is linear.
    Zeros are skipped. That is not just an optimisation, see `pow_jvp`.
    """
    terms = [f(t) for t, f in terms if not known_zero(t)]
    if not terms:
        return zeros_like(out)
    total, aval = reduce(add, terms), get_aval(out)
    if (get_aval(total).shape, get_aval(total).dtype) != (aval.shape, aval.dtype):
        total = add(total, zeros_like(out))  # broadcasts
    return total

def add_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    out = add(x, y)
    return [out], [tangent_sum(out, (x_dot, lambda t: t), (y_dot, lambda t: t))]
jvp_rules[add_p] = add_jvp

def mul_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    out = mul(x, y)
    return [out], [tangent_sum(out, (x_dot, lambda t: mul(t, y)), (y_dot, lambda t: mul(x, t)))]
jvp_rules[mul_p] = mul_jvp

def div_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    out = div(x, y)
    return [out], [tangent_sum(out, (x_dot, lambda t: div(t, y)),
                               (y_dot, lambda t: neg(mul(div(out, y), t))))]
jvp_rules[div_p] = div_jvp

def pow_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    out = pow(x, y)
    def ddx(t):
        # y x^(y-1). When y = 0 this is 0, but x^-1 blows up at x = 0,
        # so use any other exponent there.
        y_minus_1 = add(y, -1) if isinstance(y, Tracer) else np.where(np.equal(y, 0), y, np.subtract(y, 1))
        return mul(mul(y, pow(x, y_minus_1)), t)
    # x^y log(x) is nan for x < 0. For a constant y it is never evaluated.
    ddy = lambda t: mul(mul(out, log(x)), t)
    return [out], [tangent_sum(out, (x_dot, ddx), (y_dot, ddy))]
jvp_rules[pow_p] = pow_jvp

def matmul_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    out = matmul(x, y)
    return [out], [tangent_sum(out, (x_dot, lambda t: matmul(t, y)), (y_dot, lambda t: matmul(x, t)))]
jvp_rules[matmul_p] = matmul_jvp

def sin_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    out = sin(x)
    return [out], [tangent_sum(out, (x_dot, lambda t: mul(cos(x), t)))]
jvp_rules[sin_p] = sin_jvp

def cos_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    out = cos(x)
    return [out], [tangent_sum(out, (x_dot, lambda t: mul(neg(sin(x)), t)))]
jvp_rules[cos_p] = cos_jvp

def exp_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    out = exp(x)
    return [out], [tangent_sum(out, (x_dot, lambda t: mul(out, t)))]
jvp_rules[exp_p] = exp_jvp

def log_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    out = log(x)
    return [out], [tangent_sum(out, (x_dot, lambda t: div(t, x)))]
jvp_rules[log_p] = log_jvp

def where_jvp(primals, tangents):
    (cond, x, y), (_, x_dot, y_dot) = primals, tangents
    out = where(cond, x, y)
    return [out], [tangent_sum(out, (x_dot, lambda t: where(cond, t, 0.)),
                               (y_dot, lambda t: where(cond, 0., t)))]
jvp_rules[where_p] = where_jvp

# min is piecewise linear, so it has a derivative except for where there is a tie.
# There, take the average of the tangents that are tied.

def tangent_of_min(x, y, x_dot, y_dot):
    tie = mul(add(x_dot, y_dot), 0.5)
    return where(less(x, y), x_dot, where(greater(x, y), y_dot, tie))

def min_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    out = minimum(x, y)
    if known_zero(x_dot) and known_zero(y_dot):
        return [out], [zeros_like(out)]
    return [out], [tangent_of_min(x, y, x_dot, y_dot)]
jvp_rules[min_p] = min_jvp

def tangent_of_reduce_min(x, out, x_dot, axis):
    not_min = greater(x, expand_dims(out, axis))
    dtype = get_aval(x_dot).dtype
    n_ties = reduce_sum(where(not_min, np.zeros((), dtype), np.ones((), dtype)), axis)
    return div(reduce_sum(where(not_min, 0., x_dot), axis), n_ties)

def reduce_min_jvp(primals, tangents, *, axis):
    (x,), (x_dot,) = primals, tangents
    out = reduce_min(x, axis)
    return [out], [tangent_sum(out, (x_dot, lambda t: tangent_of_reduce_min(x, out, t, axis)))]
jvp_rules[reduce_min_p] = reduce_min_jvp

def neg_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return [neg(x)], [neg(x_dot)]
jvp_rules[neg_p] = neg_jvp

def reduce_sum_jvp(primals, tangents, *, axis):
    (x,), (x_dot,) = primals, tangents
    return [reduce_sum(x, axis)], [reduce_sum(x_dot, axis)]
jvp_rules[reduce_sum_p] = reduce_sum_jvp

def transpose_jvp(primals, tangents, *, perm):
    (x,), (x_dot,) = primals, tangents
    return [transpose(x, perm)], [transpose(x_dot, perm)]
jvp_rules[transpose_p] = transpose_jvp

def broadcast_jvp(primals, tangents, *, shape, axes):
    (x,), (x_dot,) = primals, tangents
    return [broadcast(x, shape, axes)], [broadcast(x_dot, shape, axes)]
jvp_rules[broadcast_p] = broadcast_jvp

def greater_jvp(primals, tangents):
    (x, y), _ = primals, tangents
    out_primal = greater(x, y)
    # comparisons are piecewise constant
    return [out_primal], [zeros_like(out_primal)]
jvp_rules[greater_p] = greater_jvp

def less_jvp(primals, tangents):
    (x, y), _ = primals, tangents
    out_primal = less(x, y)
    return [out_primal], [zeros_like(out_primal)]
jvp_rules[less_p] = less_jvp
