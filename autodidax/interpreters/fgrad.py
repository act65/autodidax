import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.tracer import Tracer, Trace
from autodidax.core.utils import unzip2
from autodidax.core.primitives import (
    add_p, mul_p, sin_p, cos_p, neg_p, div_p, pow_p, matmul_p, exp_p, log_p,
    reduce_sum_p, greater_p, less_p, transpose_p, broadcast_p,
    add, mul, sin, cos, neg, div, pow, matmul, exp, log,
    reduce_sum, greater, less, transpose, broadcast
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

def add_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    return [add(x, y)], [add(x_dot, y_dot)]
jvp_rules[add_p] = add_jvp

def mul_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    return [mul(x, y)], [add(mul(x_dot, y), mul(x, y_dot))]
jvp_rules[mul_p] = mul_jvp

def div_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    out = div(x, y)
    return [out], [div(add(x_dot, neg(mul(out, y_dot))), y)]
jvp_rules[div_p] = div_jvp

def known_zero(t):
    """True for tangents that are concretely zero, e.g. those of constants."""
    return not isinstance(t, Tracer) and not np.any(t)

def pow_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    out = pow(x, y)
    # d/dx x^y = y x^(y-1). When y = 0 this is 0, but x^-1 blows up at x = 0,
    # so use any other exponent there.
    y_minus_1 = add(y, -1) if isinstance(y, Tracer) else np.where(np.equal(y, 0), y, np.subtract(y, 1))
    out_dot = mul(mul(y, pow(x, y_minus_1)), x_dot)
    # d/dy x^y = x^y log(x) is nan for x < 0, so leave it out if y is a constant.
    if not known_zero(y_dot):
        out_dot = add(out_dot, mul(mul(out, log(x)), y_dot))
    return [out], [out_dot]
jvp_rules[pow_p] = pow_jvp

def matmul_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    return [matmul(x, y)], [add(matmul(x_dot, y), matmul(x, y_dot))]
jvp_rules[matmul_p] = matmul_jvp

def sin_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return [sin(x)], [mul(cos(x), x_dot)]
jvp_rules[sin_p] = sin_jvp

def cos_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return [cos(x)], [mul(neg(sin(x)), x_dot)]
jvp_rules[cos_p] = cos_jvp

def exp_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    out = exp(x)
    return [out], [mul(out, x_dot)]
jvp_rules[exp_p] = exp_jvp

def log_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return [log(x)], [div(x_dot, x)]
jvp_rules[log_p] = log_jvp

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
