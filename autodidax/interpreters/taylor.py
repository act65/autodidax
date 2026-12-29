"""
Taylor mode: propagate truncated power series.

Instead of a value, each tracer has the coefficients [x_0, ..., x_K] of a curve
    x(t) = x_0 + x_1 t + ... + x_K t^K
and the rule of a primitive f gives the coefficients of f(x(t)).
K = 1 is jvp. Nesting jvp K times also gives K derivatives, but costs O(2^K), not O(K^2).

(These are the coefficients, x_k = (d/dt)^k x / k!. JAX's jet leaves out the 1/k!.)

Ito's lemma is the case K = 2: a Brownian increment dW is of order sqrt(dt), so with
t = sqrt(dt), the curve x + diffusion t + drift t^2 has everything up to order dt.
"""
import numpy as np

from autodidax.core.array import get_aval, sub
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, min_p, reduce_min_p, where_p,
    add, mul, neg, div, pow, matmul, sin, cos, exp, log,
    reduce_sum, transpose, broadcast, greater, less, minimum, reduce_min, where)
from autodidax.core.tracer import Trace, Tracer
from autodidax.interpreters.fgrad import (
    known_zero, zeros_like, tangent_of_min, tangent_of_reduce_min)

class TaylorTracer(Tracer):
    def __init__(self, trace, coeffs):
        self._trace = trace
        self.coeffs = coeffs

    @property
    def aval(self):
        return get_aval(self.coeffs[0])

class TaylorTrace(Trace):
    @property
    def order(self):
        return self.main.global_data

    def pure(self, val):
        return TaylorTracer(self, [val] + [zeros_like(val)] * self.order)
    lift = pure

    def process_primitive(self, primitive, tracers, params):
        coeffs = taylor_rules[primitive](*(t.coeffs for t in tracers), **params)
        return [TaylorTracer(self, coeffs)]

# coefficients of the inputs -> coefficients of the output
taylor_rules = {}

def convolve(op, x, y, k, like, start=0):
    """sum_{j=start}^k op(x_j, y_{k-j}): the k-th coefficient of a product. Skips zeros."""
    total = zeros_like(like)
    for j in range(start, k + 1):
        if not known_zero(x[j]) and not known_zero(y[k - j]):
            total = add(total, op(x[j], y[k - j]))
    return total

def product_rule(op):
    def rule(x, y):
        out = op(x[0], y[0])
        return [out] + [convolve(op, x, y, k, out) for k in range(1, len(x))]
    return rule
taylor_rules[mul_p] = product_rule(mul)
taylor_rules[matmul_p] = product_rule(matmul)

def linear_rule(op):
    return lambda *xs, **params: [op(*x_k, **params) for x_k in zip(*xs)]
taylor_rules[add_p] = linear_rule(add)
taylor_rules[neg_p] = linear_rule(neg)
taylor_rules[reduce_sum_p] = linear_rule(reduce_sum)
taylor_rules[transpose_p] = linear_rule(transpose)
taylor_rules[broadcast_p] = linear_rule(broadcast)

# The others follow from a differential equation. e.g. z = exp(x) has z' = z x'.
# Compare the coefficients of t^(k-1):  k z_k = sum_{j=1}^k j x_j z_{k-j}

def derivative_coeffs(x):
    """j x_j"""
    return [x_j if known_zero(x_j) else mul(float(j), x_j) for j, x_j in enumerate(x)]

def div_taylor(x, y):
    # z y = x
    z = [div(x[0], y[0])]
    for k in range(1, len(x)):
        z.append(div(sub(x[k], convolve(mul, y, z + [None], k, z[0], start=1)), y[0]))
    return z
taylor_rules[div_p] = div_taylor

def exp_taylor(x):
    z, dx = [exp(x[0])], derivative_coeffs(x)
    for k in range(1, len(x)):
        z.append(mul(convolve(mul, dx, z, k, z[0], start=1), 1 / k))
    return z
taylor_rules[exp_p] = exp_taylor

def log_taylor(x):
    # x z' = x'
    z, dz = [log(x[0])], [zeros_like(x[0])]
    for k in range(1, len(x)):
        rest = zeros_like(z[0])
        for j in range(1, k):
            rest = add(rest, mul(dz[j], x[k - j]))
        dz.append(div(sub(mul(float(k), x[k]), rest), x[0]))
        z.append(mul(dz[k], 1 / k))
    return z
taylor_rules[log_p] = log_taylor

def sin_cos_taylor(x):
    # s' = c x' and c' = -s x'
    s, c, dx = [sin(x[0])], [cos(x[0])], derivative_coeffs(x)
    for k in range(1, len(x)):
        s_k = mul(convolve(mul, dx, c, k, s[0], start=1), 1 / k)
        c_k = mul(convolve(mul, dx, s, k, c[0], start=1), -1 / k)
        s.append(s_k)
        c.append(c_k)
    return s, c
taylor_rules[sin_p] = lambda x: sin_cos_taylor(x)[0]
taylor_rules[cos_p] = lambda x: sin_cos_taylor(x)[1]

def pow_taylor(x, y):
    n = y[0]
    is_constant = not isinstance(n, Tracer) and all(map(known_zero, y[1:]))
    if is_constant and np.size(n) and np.all(np.equal(n, np.ravel(n)[0])) and np.ravel(n)[0] % 1 == 0:
        # A constant integer: multiply, since x^n = exp(n log(x)) does not work for x <= 0
        out = pow(x[0], n)
        ones = add(zeros_like(out), 1)
        z = [ones] + [zeros_like(out)] * (len(x) - 1)
        for _ in range(abs(int(np.ravel(n)[0]))):
            z = taylor_rules[mul_p](z, x)
        if np.ravel(n)[0] < 0:
            z = div_taylor([ones] + [zeros_like(out)] * (len(x) - 1), z)
        return [out] + z[1:]
    return exp_taylor(taylor_rules[mul_p](y, log_taylor(x)))
taylor_rules[pow_p] = pow_taylor

# Piecewise: which piece is decided by the value, i.e. the 0-th coefficient.

def comparison_rule(op):
    def rule(x, y):
        out = op(x[0], y[0])
        return [out] + [zeros_like(out)] * (len(x) - 1)
    return rule
taylor_rules[greater_p] = comparison_rule(greater)
taylor_rules[less_p] = comparison_rule(less)

taylor_rules[where_p] = lambda cond, x, y: [where(cond[0], x_k, y_k) for x_k, y_k in zip(x, y)]
taylor_rules[min_p] = lambda x, y: [minimum(x[0], y[0])] + [
    tangent_of_min(x[0], y[0], x_k, y_k) for x_k, y_k in zip(x[1:], y[1:])]

def reduce_min_taylor(x, *, axis):
    out = reduce_min(x[0], axis)
    return [out] + [tangent_of_reduce_min(x[0], out, x_k, axis) for x_k in x[1:]]
taylor_rules[reduce_min_p] = reduce_min_taylor
