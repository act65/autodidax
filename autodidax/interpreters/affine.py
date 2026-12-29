"""
Intervals that remember where each error came from.

Interval arithmetic forgets that both x's in x - x are the same, so if x is in [1, 2] it says that
x - x is in [-1, 1]. Here a number is a sum

    center + c_1 e_1 + c_2 e_2 + ...        with each e_i somewhere in [-1, 1]

where e_i is a source of error: an input, or an operation. If two numbers share a source, then it
can cancel. This is called affine arithmetic (or zonotopes).

+ is exact. Other functions are replaced by a line plus a new source of error, for the distance to
that line. The plain interval is kept as well (see bounds.py), and the answer is the intersection.
So these bounds are never wider than those of `err`.

There is a limit to the number of sources. What comes after that goes into `rest`, which never
cancels. As in bounds.py: the guarantee includes rounding errors, and it has to be innermost.
"""
from typing import NamedTuple

import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, min_p, reduce_min_p, where_p,
    bind1, div, matmul_operands, pow)
from autodidax.core.tracer import Trace, Tracer, new_main
from autodidax.interpreters.bounds import (
    ErrTrace, ErrTracer, err_rules, interval_mul, rounding_bounds, widen)
from autodidax.interpreters.eval import impl_rules
from autodidax.tools.jvp import jvp

EPS, TINY = np.finfo(float).eps, np.finfo(float).smallest_subnormal

class Form(NamedTuple):
    center: np.ndarray   # (*shape)
    coeffs: np.ndarray   # (sources, *shape). A later form can have more sources
    rest: np.ndarray     # (*shape), >= 0

class Sources:
    def __init__(self, limit): self.limit, self.count = limit, 0

class AffineTracer(Tracer):
    def __init__(self, trace, primal, bounds, form=None):
        """there is no form for booleans"""
        self._trace, self.primal, self.bounds, self.form = trace, primal, bounds, form

    @property
    def aval(self): return get_aval(self.primal)

class AffineTrace(Trace):
    def pure(self, val):
        if isinstance(val, Tracer):
            raise TypeError("affine needs concrete values. Try affine(grad(f)) instead of grad(affine(f))")
        bounds = rounding_bounds(val)
        return AffineTracer(self, val, bounds, None if np.asarray(val).dtype == bool else from_bounds(bounds))
    lift = pure

    def input(self, val, radius=None):
        """each of the elements is a source of error"""
        x = self.pure(val)
        if radius is not None:
            lb, ub = widen(np.subtract(val, radius, dtype=float), np.add(val, radius, dtype=float))
            x = AffineTracer(self, val, (lb, ub), from_bounds((lb, ub)))
        if x.form is not None: x.form = name_sources(x.form, self.main.global_data)
        return x

    def process_primitive(self, primitive, tracers, params):
        out, = impl_rules[primitive](*(t.primal for t in tracers), **params)
        bounds = err_rules[primitive]([t.primal for t in tracers], [as_float(t.bounds) for t in tracers], **params)
        if primitive in (greater_p, less_p):
            return [AffineTracer(self, out, compare(primitive, bounds, *tracers))]
        form = affine_rules[primitive](*map(numeric, tracers), **params)
        # An interval is better than nothing, if there is no line close to the function.
        form = pick(is_finite(form), form, from_bounds(bounds))
        bounds = intersect(bounds, to_bounds(form))
        return [AffineTracer(self, out, bounds, name_sources(form, self.main.global_data))]

def as_float(bounds):
    return tuple(b if np.asarray(b).dtype == bool else np.asarray(b, float) for b in bounds)

class Number(NamedTuple):
    primal: np.ndarray
    bounds: tuple
    form: Form

def numeric(t):
    if t.form is not None: return Number(t.primal, as_float(t.bounds), t.form)
    # a boolean that is not known is 0 or 1
    return Number(t.primal, t.bounds, from_bounds(tuple(np.asarray(b, float) for b in t.bounds)))

# --- Forms. Every result covers the rounding errors that were made in computing it

no_sources = lambda shape: np.zeros((0, *shape))

def midpoint_radius(lb, ub):
    with np.errstate(invalid='ignore', over='ignore'):
        middle = lb / 2 + ub / 2
        radius = np.nextafter(np.maximum(ub - middle, middle - lb), np.inf)
    radius = np.where(np.equal(lb, ub), 0., radius)
    ok = np.isfinite(middle) & np.isfinite(radius)
    return np.where(ok, middle, 0.), np.where(ok, radius, np.inf)

def from_bounds(bounds) -> Form:
    center, radius = midpoint_radius(*(np.asarray(b, float) for b in bounds))
    return Form(center, no_sources(center.shape), radius)

def total(coeffs):
    """sum of |c|, rounded up"""
    return np.sum(np.abs(coeffs), 0) * (1 + (len(coeffs) + 2) * EPS)

def radius(x: Form): return (total(x.coeffs) + x.rest) * (1 + 2 * EPS)

def to_bounds(x: Form):
    r = radius(x)
    lb, ub = widen(x.center - r, x.center + r)
    exact = r == 0
    return np.where(exact, x.center, lb), np.where(exact, x.center, ub)

def intersect(x, y): return np.fmax(x[0], y[0]), np.fmin(x[1], y[1])
def is_finite(x: Form): return np.isfinite(x.center) & np.all(np.isfinite(x.coeffs), 0) & np.isfinite(x.rest)

def padded(coeffs, n): return np.concatenate([coeffs, np.zeros((n - len(coeffs), *coeffs.shape[1:]))]) if len(coeffs) < n else coeffs
def broadcast_form(x: Form, shape) -> Form:
    n, old = len(x.coeffs), x.center.shape
    coeffs = np.broadcast_to(x.coeffs.reshape(n, *(1,) * (len(shape) - len(old)), *old), (n, *shape))
    return Form(np.broadcast_to(x.center, shape), coeffs, np.broadcast_to(x.rest, shape))

def same_size(shape, *forms):
    """the same shape, and the same number of sources"""
    shape = np.broadcast_shapes(shape, *(x.center.shape for x in forms))
    n = max(len(x.coeffs) for x in forms)
    return [x._replace(coeffs=padded(x.coeffs, n)) for x in (broadcast_form(x, shape) for x in forms)]

def pick(cond, x: Form, y: Form) -> Form:
    x, y = same_size(np.shape(cond), x, y)
    return Form(*(np.where(cond, a, b) for a, b in zip(x, y)))

def name_sources(x: Form, sources) -> Form:
    """turn the rest into new sources of error, where that is worth it"""
    where = np.flatnonzero((x.rest > 1e-6 * total(x.coeffs)) & np.isfinite(x.rest))
    if len(where) == 0 or sources.count + len(where) > sources.limit: return x
    new = np.zeros((len(where), x.rest.size))
    new[np.arange(len(where)), where] = x.rest.flat[where]
    coeffs = np.concatenate([padded(x.coeffs, sources.count), new.reshape(-1, *x.rest.shape)])
    sources.count += len(where)
    rest = x.rest.copy()
    rest.flat[where] = 0.
    return Form(x.center, coeffs, rest)

def quiet(f):
    """inf - inf and so on. The result is not finite then, and will not be used"""
    def g(*args, **kwargs):
        with np.errstate(all='ignore'): return f(*args, **kwargs)
    return g

@quiet
def plus(x: Form, y: Form) -> Form:
    x, y = same_size((), x, y)
    center, coeffs = x.center + y.center, x.coeffs + y.coeffs
    # each + is off by at most eps/2 of its result. So nothing, if that is 0
    rounding = EPS * (np.abs(center) + total(coeffs))
    return Form(center, coeffs, (x.rest + y.rest + rounding) * (1 + 4 * EPS))

@quiet
def times(a, x: Form) -> Form:
    """a is an array, and has no error"""
    a = np.asarray(a, float)
    x, = same_size(a.shape, x)
    center, coeffs = a * x.center, a * x.coeffs
    rounding = EPS * (np.abs(center) + total(coeffs)) + TINY * (len(coeffs) + 1)
    trivial = (np.abs(a) == 1) | (a == 0)
    return Form(center, coeffs, (np.abs(a) * x.rest + np.where(trivial, 0., rounding)) * (1 + 4 * EPS))

def negative(x: Form) -> Form: return Form(-x.center, -x.coeffs, x.rest)
def plus_interval(x: Form, lb, ub) -> Form: return plus(x, from_bounds((lb, ub)))

def reach(x: Number):
    """a bound on |x - center|"""
    lb, ub = x.bounds
    with np.errstate(invalid='ignore', over='ignore'):
        r = np.nextafter(np.maximum(ub - x.form.center, x.form.center - lb), np.inf)
    return np.where(radius(x.form) == 0, 0., np.fmin(r, radius(x.form)))

@quiet
def multiply(x: Number, y: Number, same=False) -> Form:
    # (a + X) (b + Y) = a (b + Y) + b X + X Y
    without_center = x.form._replace(center=np.zeros_like(x.form.center))
    linear = plus(times(x.form.center, y.form), times(y.form.center, without_center))
    xy = reach(x) * reach(y) * (1 + 2 * EPS)
    xy = np.where(xy > 0, xy + TINY, 0.)
    return plus_interval(linear, 0. * xy if same else -xy, xy)

@quiet
def total_of(x: Form, axis) -> Form:
    n = np.prod([x.center.shape[ax] for ax in axis], dtype=int)
    coeffs = np.sum(x.coeffs, tuple(ax + 1 for ax in axis))
    # as in interval_sum, for any order of the additions
    rounding = 2 * n * EPS * np.sum(np.abs(x.center) + total(x.coeffs), axis) if n > 1 else 0.
    return Form(np.sum(x.center, axis), coeffs, (np.sum(x.rest, axis) + rounding) * (1 + 2 * (n + 1) * EPS))

affine_rules = {
    add_p: lambda x, y: plus(x.form, y.form),
    neg_p: lambda x: negative(x.form),
    reduce_sum_p: lambda x, *, axis: total_of(x.form, axis),
}

def mul_rule(x, y): return multiply(x, y, same=x.form is y.form)
affine_rules[mul_p] = mul_rule

def matmul_rule(x, y):
    a, b, axes = matmul_operands(x.form.center, y.form.center)  # these only have new dims of size 1
    def reshape(x, shape):
        return Number(None, tuple(np.reshape(v, shape) for v in x.bounds), Form(
            x.form.center.reshape(shape), x.form.coeffs.reshape(len(x.form.coeffs), *shape), x.form.rest.reshape(shape)))
    if x.form is y.form and x.form.center.ndim == 1: return total_of(multiply(x, x, same=True), (0,))
    return total_of(multiply(reshape(x, a.shape), reshape(y, b.shape)), axes)
affine_rules[matmul_p] = matmul_rule

affine_rules[transpose_p] = lambda x, *, perm: Form(
    np.transpose(x.form.center, perm), np.transpose(x.form.coeffs, (0, *(i + 1 for i in perm))), np.transpose(x.form.rest, perm))

def broadcast_rule(x, *, shape, axes):
    f = lambda v, shape, axes: impl_rules[broadcast_p](v, shape=shape, axes=axes)[0]
    return Form(f(x.form.center, shape, axes), f(x.form.coeffs, (len(x.form.coeffs), *shape), [i + 1 for i in axes]),
                f(x.form.rest, shape, axes))
affine_rules[broadcast_p] = broadcast_rule

# --- smooth functions

@quiet
def smooth(f, x: Number) -> Form:
    """
    Taylor: f(x) = f(c) + f'(c) (x - c) + f''(z) (x - c)^2 / 2, for some z between x and c.
    That is a line and an error. Bounds on f, f' and f'' come from `err` of a jvp of a jvp.
    """
    lb, ub = x.bounds
    c, r = midpoint_radius(lb, ub)
    one = np.ones_like(c)
    df = lambda x: jvp(f, (x,), (one,))[1]
    ddf = lambda x: jvp(df, (x,), (one,))[1]
    with new_main(ErrTrace) as main:
        def range_of(g, lb, ub):
            out = g(ErrTracer(ErrTrace(main), c, (lb, ub)))
            return out.bounds if isinstance(out, ErrTracer) else (out, out)
        value, slope, curvature = range_of(f, c, c), range_of(df, c, c), range_of(ddf, lb, ub)
    slope, slope_error = midpoint_radius(*slope)
    lo, hi = interval_mul(curvature, (np.zeros_like(r), np.nextafter(r * r, np.inf) / 2))
    out = times(slope, plus_interval(x.form, -c, -c))
    e = np.nextafter(slope_error * r, np.inf)
    return plus(plus_interval(plus_interval(out, *value), lo, hi), Form(np.zeros_like(c), no_sources(c.shape), e))

for p in [sin_p, cos_p, exp_p, log_p]:
    affine_rules[p] = lambda x, p=p: smooth(lambda x: bind1(p, x), x)

def with_form(form: Form, bounds=None):
    return Number(None, to_bounds(form) if bounds is None else intersect(bounds, to_bounds(form)), form)

def or_interval(form, bounds):
    """for steps in the middle of a rule"""
    return with_form(pick(is_finite(form), form, from_bounds(bounds)), bounds)

def div_rule(x, y):
    one = np.ones_like(y.form.center)
    bounds = err_rules[div_p](None, [(one, one), y.bounds])
    return multiply(x, or_interval(smooth(lambda y: div(1., y), y), bounds))
affine_rules[div_p] = div_rule

def pow_rule(x, y):
    n = np.asarray(y.primal, float)
    if np.all(np.equal(np.mod(n, 1), 0)):  # taken to be exact, see pow_err
        shape = np.broadcast_shapes(np.shape(n), x.form.center.shape)
        x = Number(None, tuple(np.broadcast_to(b, shape) for b in x.bounds), broadcast_form(x.form, shape))
        return smooth(lambda x: pow(x, n), x)
    log_x = or_interval(affine_rules[log_p](x), err_rules[log_p](None, [x.bounds]))
    bounds = interval_mul(y.bounds, log_x.bounds)
    return affine_rules[exp_p](or_interval(multiply(y, log_x), bounds))
affine_rules[pow_p] = pow_rule

# --- functions with a kink

def difference(x: Number, y: Number) -> Number:
    minus_y = -y.bounds[1], -y.bounds[0]
    return with_form(plus(x.form, negative(y.form)), err_rules[add_p](None, [x.bounds, minus_y]))

def compare(primitive, bounds, x, y):
    """(surely true, possibly true)"""
    x, y = numeric(x), numeric(y)
    lb, ub = difference(x, y).bounds if primitive is greater_p else difference(y, x).bounds
    return bounds[0] | (lb > 0), bounds[1] & (ub > 0)

@quiet
def min_rule(x, y):
    # min(x, y) = x - relu(d) with d = x - y. For any slope s in [0, 1], if d is in [lb, ub] and
    # lb < 0 < ub, then relu(d) - s d is between 0 and its value at one of the ends.
    d = difference(x, y)
    lb, ub = d.bounds
    s = np.clip(np.where(ub > lb, ub / (ub - lb), 0.), 0., 1.)
    gap = np.nextafter(np.maximum(np.maximum(-s * lb, (1 - s) * ub * (1 + 2 * EPS)), 0.), np.inf)
    out = plus_interval(plus(x.form, negative(times(s, d.form))), -gap, 0. * gap)
    return pick(ub <= 0, x.form, pick(lb >= 0, y.form, out))
affine_rules[min_p] = min_rule

def reduce_min_rule(x, *, axis):
    if not axis: return x.form
    front = lambda v, skip: np.moveaxis(v, [ax + skip for ax in axis], [i + skip for i in range(len(axis))])
    shape = front(x.form.center, 0).shape[len(axis):]
    center, rest, lb, ub = (front(v, 0).reshape(-1, *shape) for v in (x.form.center, x.form.rest, *x.bounds))
    coeffs = front(x.form.coeffs, 1).reshape(len(x.form.coeffs), *center.shape)
    out = None
    for i in range(len(center)):
        term = Number(None, (lb[i], ub[i]), Form(center[i], coeffs[:, i], rest[i]))
        if out is None:
            out = term
        else:
            bounds = err_rules[min_p](None, [out.bounds, term.bounds])
            out = or_interval(min_rule(out, term), bounds)
    return out.form
affine_rules[reduce_min_p] = reduce_min_rule

def where_rule(cond, x, y):
    surely, maybe = (np.asarray(b, bool) for b in cond.bounds)
    either = from_bounds((np.minimum(x.bounds[0], y.bounds[0]), np.maximum(x.bounds[1], y.bounds[1])))
    return pick(surely, x.form, pick(maybe, either, y.form))
affine_rules[where_p] = where_rule
