import numpy as np

from typing import Tuple, Union

from autodidax.core.array import get_aval
from autodidax.core.tracer import Tracer, Trace, new_main
from autodidax.core.utils import full_raise, unzip2
from autodidax.utils.tree import tree_flatten, flatten_fun, tree_unflatten
from autodidax.core.primitives import (
    add_p, mul_p, sin_p, cos_p, neg_p, div_p,
    reduce_sum_p, greater_p, less_p,
    sin, cos, neg, reduce_sum, greater, less
)

def zeros_like(val):
    aval = get_aval(val)
    return np.zeros(aval.shape, aval.dtype)

# Bound = Union[Tuple(float, float), Tuple(np.ndarray, np.ndarray)]

class ErrTracer(Tracer):
    def __init__(self, trace, primal, bounds=None):
        self._trace = trace
        self.primal = primal
        if bounds is None:
            self.bounds = (np.nextafter(primal, primal-1), np.nextafter(primal, primal+1))
        else:
            self.bounds = bounds

    @property
    def aval(self):
        return get_aval(self.primal)

class ErrTrace(Trace):
    pure = lift = lambda self, val: ErrTracer(self, val, None)

    def process_primitive(self, primitive, tracers, params):
        x_in, bounds_in = unzip2((t.primal, t.bounds) for t in tracers)
        jvp_rule = err_rules[primitive]
        x_outs, bounds_outs = jvp_rule(x_in, bounds_in, **params)
        return [ErrTracer(self, x, t) for x, t in zip(x_outs, bounds_outs)]

err_rules = {}
def add_err(primals, bounds):    
    (x, y),((x_lb, x_ub), (y_lb, y_ub)) = primals, bounds
    return [x + y], [(x_lb + y_lb, x_ub + y_ub)]
err_rules[add_p] = add_err

def mul_err(primals, bounds):
    # need to be careful with lb or ub being different sign to primal
    (x, y), ((x_lb, x_ub), (y_lb, y_ub)) = primals, bounds
    r, r_lb, r_ub = x*y, x_lb*y_lb, x_ub*y_ub
    return [r], [(min(r_lb, r_ub), max(r_lb, r_ub))]
err_rules[mul_p] = mul_err

def div_err(primals, bounds):
    (x, y), ((x_lb, x_ub), (y_lb, y_ub)) = primals, bounds
    r, r_lblb, r_lbub, r_ublb, r_ubub = x/y, x_lb/y_lb, x_lb/y_ub, x_ub/y_lb, x_ub/y_ub
    return [r], [(min(r_lblb, r_lbub, r_ublb, r_ubub), max(r_lblb, r_lbub, r_ublb, r_ubub))]
err_rules[div_p] = div_err
