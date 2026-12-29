"""
Whole functions as numbers. Each value in the program is not a number, but a function of x: a
polynomial, written as a sum of Chebyshev polynomials T_k(x) = cos(k arccos(x)). So the program
runs once, for every x in an interval.

A smooth function needs few terms, for an error of about 1e-13 (relative to its largest value). To
apply an operation: evaluate its inputs in some points, apply it there, and fit a polynomial. Double
the number of points until the last coefficients are zero. If that doesn't happen then there is a
kink or a pole, and it raises `Unresolved`. This idea is from Chebfun.

Uses np.fft, so this has to be the innermost interpreter.
"""
import numpy as np
from numpy.polynomial import chebyshev as C

from autodidax.core.array import ConcreteArray, ShapedArray
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p, bind1,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, min_p, reduce_min_p, where_p)
from autodidax.core.tracer import Trace, Tracer
from autodidax.tools.vmap import vmap

EPS = np.finfo(float).eps
MAX_DEGREE = 2 ** 12

class Unresolved(ValueError):
    """There is no polynomial that is close enough"""

# --- between coefficients (n + 1, *shape), and values in the points cos(pi j / n), for j = 0 ... n

def cosine_sum(x):
    """x_0 / 2 + sum_j x_j cos(pi j k / n) + (-1)^k x_n / 2, for each k"""
    return np.fft.rfft(np.concatenate([x, x[-2:0:-1]]), axis=0).real / 2

def to_coeffs(values):
    n = len(values) - 1
    if n == 0: return values
    coeffs = cosine_sum(values) * 2 / n
    coeffs[[0, -1]] /= 2
    return coeffs

def to_values(coeffs, n):
    if n == 0: return coeffs
    padded = np.zeros((n + 1, *coeffs.shape[1:]))
    padded[:len(coeffs)] = coeffs
    padded[[0, -1]] *= 2
    return cosine_sum(padded)

def evaluate(coeffs, t):
    """at an array of points in [-1, 1]. Returns (*t.shape, *shape)"""
    out = C.chebval(t, coeffs)
    return np.moveaxis(out, range(out.ndim - np.ndim(t), out.ndim), range(np.ndim(t)))

def scale(coeffs): return np.max(np.abs(coeffs), 0)

def without_tail(coeffs, noise):
    """`noise` is the size of the coefficients that don't mean anything"""
    coeffs = np.where(np.abs(coeffs) <= noise, 0., coeffs)
    used = np.flatnonzero(np.any(coeffs.reshape(len(coeffs), -1) != 0, 1))
    return coeffs[:used[-1] + 1 if len(used) else 1]

# --- the interpreter

class ChebTracer(Tracer):
    """coeffs has shape (degree + 1, *shape). Booleans are the same for all x, so they have degree 0"""
    def __init__(self, trace, coeffs):
        self._trace = trace
        self.coeffs = coeffs

    @property
    def aval(self):
        if self.coeffs.dtype == bool: return ConcreteArray(self.coeffs[0])
        return ShapedArray(self.coeffs.shape[1:], np.float64)

class ChebTrace(Trace):
    """global_data: the interval (a, b)"""
    def pure(self, val):
        if isinstance(val, Tracer):
            raise TypeError("chebyshev needs concrete values. Try chebyshev(grad(f)) instead of grad(chebyshev(f))")
        val = np.asarray(val)
        return ChebTracer(self, (val if val.dtype == bool else val.astype(float))[None])
    lift = pure

    def process_primitive(self, primitive, tracers, params):
        coeffs = [t.coeffs for t in tracers]
        if primitive in (greater_p, less_p):
            return [ChebTracer(self, compare(primitive, *coeffs, self.main.global_data))]
        return [ChebTracer(self, chebyshev_rules[primitive](primitive, coeffs, params, self.main.global_data))]

def for_every_point(primitive, inputs, params):
    """The first axis is for the points. If it has size 1, then the input doesn't depend on x."""
    in_axes = tuple(None if len(x) == 1 else 0 for x in inputs)
    inputs = [x[0] if len(x) == 1 else x for x in inputs]
    f = lambda *xs: bind1(primitive, *xs, **params)
    if all(ax is None for ax in in_axes): return np.asarray(f(*inputs))[None]
    return np.asarray(vmap(f, in_axes)(*inputs))

chebyshev_rules = {}

def linear_rule(primitive, inputs, params, domain):
    """works on the coefficients as if they are values"""
    n = max(map(len, inputs))
    pad = lambda x: x if n == 1 else np.concatenate([x, np.zeros((n - len(x), *x.shape[1:]))])
    out = for_every_point(primitive, [pad(x) for x in inputs], params)
    if primitive not in (add_p, reduce_sum_p): return out
    # What is left of x - x is rounding error. It is small, but has no small tail.
    size = for_every_point(primitive, [scale(x)[None] for x in inputs], params)
    return without_tail(out, EPS * size)
for p in [add_p, neg_p, reduce_sum_p, transpose_p, broadcast_p]:
    chebyshev_rules[p] = linear_rule

def sample(primitive, inputs, params, n):
    """the values in n + 1 points"""
    return for_every_point(primitive, [x if len(x) == 1 else to_values(x, n) for x in inputs], params)

def polynomial_rule(degree):
    """if we know the degree of the output from those of the inputs"""
    def rule(primitive, inputs, params, domain):
        n = degree(*(len(x) - 1 for x in inputs))
        if n > MAX_DEGREE: raise Unresolved(f"{primitive.name} needs a polynomial of degree {n}")
        values = sample(primitive, inputs, params, n)
        return without_tail(to_coeffs(values), EPS * scale(values))
    return rule
chebyshev_rules[mul_p] = chebyshev_rules[matmul_p] = polynomial_rule(lambda x, y: x + y)
chebyshev_rules[where_p] = polynomial_rule(lambda cond, x, y: max(x, y))

CHECK = np.array([-0.98765, -0.5432, 0.1234, 0.71717, 0.99123])

def adaptive_rule(primitive, inputs, params, domain):
    if all(len(x) == 1 for x in inputs): return for_every_point(primitive, inputs, params)
    n = 16
    while n < max(map(len, inputs)): n *= 2
    while n <= MAX_DEGREE:
        with np.errstate(all='ignore'):
            values = sample(primitive, inputs, params, n)
            if not np.all(np.isfinite(values)): break
            out, size = to_coeffs(values), scale(values)
            tail = np.max(np.abs(out[-(n // 4):]), 0)
            if np.all(tail <= 1e-12 * size):
                # A fast oscillation can look like a slow one in too few points. So look at some others.
                check = [x if len(x) == 1 else evaluate(x, CHECK) for x in inputs]
                error = np.abs(for_every_point(primitive, check, params) - evaluate(out, CHECK))
                if np.all(error <= 1e-10 * size): return without_tail(out, np.maximum(2 * tail, EPS * size))
        n *= 2
    a, b = domain
    reason = "it is infinite or undefined somewhere" if n <= MAX_DEGREE else "is there a kink, or a pole nearby?"
    raise Unresolved(f"the output of {primitive.name} is not a polynomial for x between {a:g} and {b:g}: {reason}")
for p in [div_p, pow_p, sin_p, cos_p, exp_p, log_p, min_p, reduce_min_p]:
    chebyshev_rules[p] = adaptive_rule

def compare(primitive, x, y, domain):
    """x > y has to be the same for every x in the domain"""
    if len(x) == len(y) == 1: return for_every_point(primitive, [x, y], {})
    difference = linear_rule(add_p, [x, -y], {}, domain)
    flat = difference.reshape(len(difference), -1)
    for i in range(flat.shape[1]):
        if not np.any(flat[:, i]): continue
        for root in find_roots(flat[:, i]):
            a, b = domain
            raise Unresolved(f"{primitive.name} has a different answer on each side of "
                             f"x = {(a + b) / 2 + root * (b - a) / 2:.4g}. Try an interval without that point")
    middle = evaluate(difference, np.zeros(1))
    return middle > 0 if primitive is greater_p else middle < 0

# --- roots

def find_roots(coeffs):
    """in [-1, 1], from small to large"""
    coeffs = without_tail(coeffs, EPS * scale(coeffs))
    n = len(coeffs) - 1
    if n == 0: return np.array([])
    if n > 50:
        # The matrix below has size n x n. So cut the interval in two, where fewer terms are enough.
        middle, parts = 0.0136, []  # it is unlikely that there is a root here
        for a, b in [(-1., middle), (middle, 1.)]:
            points = np.cos(np.pi * np.arange(n + 1) / n)
            part = to_coeffs(evaluate(coeffs, (a + b) / 2 + points * (b - a) / 2))
            part = without_tail(part, 1e-15 * scale(coeffs))
            parts.append((a + b) / 2 + find_roots(part) * (b - a) / 2)
        roots = np.concatenate(parts)
    else:
        roots = C.chebroots(coeffs)  # eigenvalues of a matrix
        # rounding turns a double root into two, that are about sqrt(eps) apart, or complex
        roots = np.sort(np.real(roots[np.abs(np.imag(roots)) < 1e-6]))
        roots = np.clip(roots[np.abs(roots) <= 1 + 1e-9], -1., 1.)
    slope = C.chebder(coeffs)
    for _ in range(2):  # Newton
        with np.errstate(all='ignore'): step = C.chebval(roots, coeffs) / C.chebval(roots, slope)
        roots = np.clip(np.where(np.abs(step) < 1e-6, roots - step, roots), -1., 1.)
    roots = np.sort(roots)
    return roots[np.diff(roots, prepend=-np.inf) > 1e-6] if len(roots) else roots
