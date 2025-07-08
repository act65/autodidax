import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.tracer import Tracer, Trace, new_main
from autodidax.core.utils import full_raise, unzip2
from autodidax.utils.tree import tree_flatten, flatten_fun, tree_unflatten
from autodidax.core.primitives import (
    add_p, mul_p, sin_p, cos_p, neg_p, 
    reduce_sum_p, greater_p, less_p,
    sin, cos, neg, reduce_sum, greater, less
)

def zeros_like(val):
    aval = get_aval(val)
    return np.zeros(aval.shape, aval.dtype)

# map_ = map
# def map(f, *xs):
#     return list(map_(f, *xs))

# zip_ = zip
# def zip(*args):
#     fst, *rest = args = map(list, args)
#     n = len(fst)
#     for arg in rest:
#         assert len(arg) == n
#     return list(zip_(*args))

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
def add_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    # Primal is np.add, tangent is also np.add of x_dot and y_dot
    return [np.add(x, y)], [np.add(x_dot, y_dot)]
jvp_rules[add_p] = add_jvp

def mul_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    # Primal is np.multiply
    # Tangent is x_dot * y + x * y_dot (using np versions for safety with arrays)
    return [np.multiply(x, y)], [np.add(np.multiply(x_dot, y), np.multiply(x, y_dot))]
jvp_rules[mul_p] = mul_jvp

def sin_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    # Use np.sin for primal, and autodidax.cos for tangent computation's derivative part
    return [np.sin(x)], [np.cos(x) * x_dot] # Assuming cos(x) here means np.cos for consistency
jvp_rules[sin_p] = sin_jvp

def cos_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    # Use np.cos for primal, and autodidax.sin for tangent computation's derivative part
    return [np.cos(x)], [-np.sin(x) * x_dot] # Assuming sin(x) here means np.sin
jvp_rules[cos_p] = cos_jvp

def neg_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    # Primal is np.negative, tangent is also np.negative of x_dot
    return [np.negative(x)], [np.negative(x_dot)]
jvp_rules[neg_p] = neg_jvp

def reduce_sum_jvp(primals, tangents, *, axis):
    (x,), (x_dot,) = primals, tangents
    # Primal is np.sum, tangent is also np.sum of x_dot
    return [np.sum(x, axis=axis)], [np.sum(x_dot, axis=axis)]
jvp_rules[reduce_sum_p] = reduce_sum_jvp

def greater_jvp(primals, tangents):
  (x, y), _ = primals, tangents
  out_primal = np.greater(x, y)
  # Gradient of comparison ops is zero
  return [out_primal], [zeros_like(out_primal)]
jvp_rules[greater_p] = greater_jvp

def less_jvp(primals, tangents):
    (x, y), _ = primals, tangents
    out_primal = np.less(x, y)
    # Gradient of comparison ops is zero
    return [out_primal], [zeros_like(out_primal)]
jvp_rules[less_p] = less_jvp