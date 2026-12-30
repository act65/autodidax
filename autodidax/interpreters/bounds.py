"""
Interval arithmetic: propagate a lower and an upper bound next to each value.

The guarantee: if the exact inputs lie within their bounds, then the exact (real
number) result lies within the bounds of the output. For that, every bound that is
itself computed in floating point has to be rounded outwards.

Bounds use np.nextafter, which is not a primitive. So this has to be the innermost
interpreter: vmap or jvp *of* err does not work.
"""
import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.tracer import Tracer, Trace
from autodidax.core.utils import unzip2
from autodidax.core.primitives import (
    add_p, mul_p, sin_p, cos_p, neg_p, div_p, pow_p, exp_p, log_p, matmul_p,
    reduce_sum_p, greater_p, less_p, transpose_p, broadcast_p,
    min_p, reduce_min_p, where_p, matmul_operands
)
from autodidax.interpreters.eval import impl_rules

def widen(lb, ub, ulps=1):
    for _ in range(ulps):
        lb, ub = np.nextafter(lb, -np.inf), np.nextafter(ub, np.inf)
    return lb, ub

# + and * are correctly rounded by IEEE 754. sin, exp, ... are only close, so widen by more.
LIBM_ULPS = 4

def rounding_bounds(x):
    """Assume that x is a rounded version of the true value. But integers and booleans are exact."""
    return widen(x, x) if np.issubdtype(np.asarray(x).dtype, np.floating) else (x, x)

def within(x, radius):
    """bounds for a number that is at most `radius` away from x"""
    x = np.asarray(x, float)
    return widen(x - radius, x + radius) if radius else (x, x)

class ErrTracer(Tracer):
    def __init__(self, trace, primal, bounds=None):
        self._trace = trace
        self.primal = primal
        self.bounds = rounding_bounds(primal) if bounds is None else bounds

    @property
    def aval(self):
        return get_aval(self.primal)

class ErrTrace(Trace):
    pure = lift = lambda self, val: ErrTracer(self, val, None)

    def process_primitive(self, primitive, tracers, params):
        x_in, bounds_in = unzip2((t.primal, t.bounds) for t in tracers)
        x_out, = impl_rules[primitive](*x_in, **params)
        bounds_out = err_rules[primitive](x_in, bounds_in, **params)
        return [ErrTracer(self, x_out, bounds_out)]

# Each rule takes (primals, bounds) and returns the bounds of the output.
err_rules = {}

def interval_mul(x, y):
    def times(a, b):
        with np.errstate(invalid='ignore', over='ignore'):
            ab = np.multiply(a, b)
        # an infinite bound means "arbitrarily large", and 0 times that is 0
        zero_inf = (np.equal(a, 0) & np.isinf(b)) | (np.isinf(a) & np.equal(b, 0))
        return np.where(zero_inf, 0, ab)
    corners = [times(a, b) for a in x for b in y]
    return widen(np.minimum.reduce(corners), np.maximum.reduce(corners))

def interval_reciprocal(x):
    lb, ub = x
    with np.errstate(divide='ignore', over='ignore'):
        r_lb, r_ub = widen(np.divide(1, ub), np.divide(1, lb))
    contains_zero = (lb <= 0) & (ub >= 0)
    return np.where(contains_zero, -np.inf, r_lb), np.where(contains_zero, np.inf, r_ub)

def interval_sum(x, axis):
    # the rounding error of any order of summation of n terms is below n * eps * sum |x_i|
    lb, ub = [v if np.issubdtype(v.dtype, np.floating) else v.astype(float)
              for v in map(np.asarray, x)]
    n = np.prod([lb.shape[ax] for ax in axis], dtype=int)
    slack = lambda v: 2 * n * np.finfo(v.dtype).eps * np.sum(np.abs(v), axis)
    return widen(np.sum(lb, axis) - slack(lb), np.sum(ub, axis) + slack(ub))

def add_err(primals, bounds):
    (x_lb, x_ub), (y_lb, y_ub) = bounds
    return widen(x_lb + y_lb, x_ub + y_ub)
err_rules[add_p] = add_err

err_rules[mul_p] = lambda primals, bounds: interval_mul(*bounds)
err_rules[neg_p] = lambda primals, bounds: (-bounds[0][1], -bounds[0][0])

def div_err(primals, bounds):
    x, y = bounds
    return interval_mul(x, interval_reciprocal(y))
err_rules[div_p] = div_err

def monotone_err(f):
    def rule(primals, bounds):
        (lb, ub), = bounds
        with np.errstate(divide='ignore', over='ignore'):
            return widen(f(lb), f(ub), LIBM_ULPS)
    return rule
err_rules[exp_p] = monotone_err(np.exp)
# below 0 there is no log, so the bound is that of the part of the interval that has one
err_rules[log_p] = monotone_err(lambda x: np.log(np.maximum(x, 0)))

def periodic_err(f, argmax):
    """f is sin or cos: f(argmax + 2 pi k) = 1 and f(argmax + pi + 2 pi k) = -1."""
    def rule(primals, bounds):
        (lb, ub), = bounds
        def may_contain(point):
            # is point + 2 pi k in [lb, ub] for an integer k? if in doubt, say yes.
            lo, hi = (np.asarray(lb, float) - point) / (2 * np.pi), (np.asarray(ub, float) - point) / (2 * np.pi)
            slack = 1e-15 * (4 + np.abs(lo) + np.abs(hi))
            return np.floor(hi + slack) >= np.ceil(lo - slack)
        f_lb, f_ub = widen(np.minimum(f(lb), f(ub)), np.maximum(f(lb), f(ub)), LIBM_ULPS)
        return (np.where(may_contain(argmax + np.pi), -1, np.maximum(f_lb, -1)),
                np.where(may_contain(argmax), 1, np.minimum(f_ub, 1)))
    return rule
err_rules[sin_p] = periodic_err(np.sin, np.pi / 2)
err_rules[cos_p] = periodic_err(np.cos, 0.)

def pow_err(primals, bounds):
    _, n = primals
    (lb, ub), y = bounds
    if np.all(np.equal(np.mod(n, 1), 0)):
        # An integer valued exponent, taken to be exact.
        # Otherwise x**2 would be undefined for negative x.
        with np.errstate(over='ignore'):
            a, b = np.power(lb, np.abs(n)), np.power(ub, np.abs(n))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        lo = np.where((np.mod(n, 2) == 0) & (n != 0) & (lb <= 0) & (ub >= 0), 0, lo)
        lo, hi = widen(lo, hi, LIBM_ULPS)
        r_lo, r_hi = interval_reciprocal((lo, hi))
        return np.where(n < 0, r_lo, lo), np.where(n < 0, r_hi, hi)
    # x ** y = exp(y log(x)), for x > 0
    lb, ub = interval_mul(y, err_rules[log_p](None, [(lb, ub)]))
    return err_rules[exp_p](None, [(lb, ub)])
err_rules[pow_p] = pow_err

err_rules[reduce_sum_p] = lambda primals, bounds, *, axis: interval_sum(bounds[0], axis)

def matmul_err(primals, bounds):
    (x_lb, x_ub), (y_lb, y_ub) = bounds
    a_lb, b_lb, axes = matmul_operands(x_lb, y_lb)
    a_ub, b_ub, _ = matmul_operands(x_ub, y_ub)
    return interval_sum(interval_mul((a_lb, a_ub), (b_lb, b_ub)), axes)
err_rules[matmul_p] = matmul_err

# (False, True) means that the comparison can't be trusted
err_rules[greater_p] = lambda primals, bounds: (
    np.greater(bounds[0][0], bounds[1][1]), np.greater(bounds[0][1], bounds[1][0]))
err_rules[less_p] = lambda primals, bounds: (
    np.less(bounds[0][1], bounds[1][0]), np.less(bounds[0][0], bounds[1][1]))

def structural_err(primitive):
    def rule(primals, bounds, **params):
        return tuple(impl_rules[primitive](b, **params)[0] for b in bounds[0])
    return rule
err_rules[transpose_p] = structural_err(transpose_p)
err_rules[broadcast_p] = structural_err(broadcast_p)
err_rules[reduce_min_p] = structural_err(reduce_min_p)
err_rules[min_p] = lambda primals, bounds: tuple(map(np.minimum, *bounds))

def where_err(primals, bounds):
    (surely_true, maybe_true), (x_lb, x_ub), (y_lb, y_ub) = bounds
    # the bounds of a boolean are (surely true, possibly true)
    pick = lambda x, y, either: np.where(surely_true, x, np.where(maybe_true, either, y))
    return pick(x_lb, y_lb, np.minimum(x_lb, y_lb)), pick(x_ub, y_ub, np.maximum(x_ub, y_ub))
err_rules[where_p] = where_err
