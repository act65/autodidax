import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.tracer import Tracer, Trace
from autodidax.core.utils import full_raise, unzip2
from autodidax.utils.tree import tree_flatten, flatten_fun, tree_unflatten
from autodidax.core.primitives import (
    add, mul,
    add_p, mul_p, sin_p, cos_p, neg_p, 
    reduce_sum_p, greater_p, less_p,
    sin, cos, neg, reduce_sum, greater, less, abstract_rules
)

from functools import partial

from autodidax.interpreters.fgrad import jvp_rules
from autodidax.tools.jvp import jvp


def ones_like(val):
    aval = get_aval(val)
    return np.ones(aval.shape, aval.dtype)

class VarTracer(Tracer):
    def __init__(self, trace, var, mean):
        self._trace = trace
        self.mean = mean
        self.var = var

    @property
    def aval(self):
        return get_aval(self.mean)

class VarTrace(Trace):
    pure = lift = lambda self, val: VarTracer(self, val, ones_like(val))

    def process_primitive(self, primitive, tracers, params):
        means_in, stds_in = unzip2((t.mean, t.var) for t in tracers)
        var_rule = var_rules[primitive]
        means_outs, stds_outs = var_rule(means_in, stds_in, **params)
        return [VarTracer(self, x, t) for x, t in zip(means_outs, stds_outs)]

var_rules = {}

def binop_std_rule(op, mean_in, var_in, sigma_xy=None):
    (x, y), (v_x, v_y) = mean_in, var_in
    # g = jvp_rules[op]
    # dfdx, dfdy = g((x, y), (ones_like(x), ones_like(y)))
    dfdx, dfdy = jvp(op, (x, y), (ones_like(x), ones_like(y)))
    mean_out = op(x, y)
    var_out = dfdx**2 * v_x + dfdy**2 * v_y
    if sigma_xy is not None:
        var_out += 2 * dfdx * dfdy * sigma_xy
    return [mean_out], [var_out]

var_rules[add_p] = partial(binop_std_rule, add)
var_rules[mul_p] = partial(binop_std_rule, mul)

def unop_std_rule(op, mean_in, var_in):
    (x,), (v_x,) = mean_in, var_in
    # should use jvp(*) or jvp_rules[primitive]?
    # g = jvp_rules[op]
    # dfdx = g((x,), (ones_like(x),))
    dfdx = jvp(op, (x,), (ones_like(x),))
    mean_out = op(x)
    var_out = dfdx**2 * v_x
    return [mean_out], [var_out]

var_rules[sin_p] = partial(unop_std_rule, sin)
var_rules[cos_p] = partial(unop_std_rule, cos)
var_rules[neg_p] = partial(unop_std_rule, neg)