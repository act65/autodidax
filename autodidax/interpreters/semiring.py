"""
Evaluate a program in another algebra.

A program that only uses + and * (and @, sums, ...) makes sense in any semiring: a set with
an "add" and a "mul", where mul distributes over add. The same program then answers a
different question. For example, `for _ in range(n): x = W @ x + end` can count paths, find
the shortest one, or list them all.

The rules for the numeric semirings are written with primitives, not numpy. So other
interpreters can look inside, e.g. grad(semiring(f, MIN_PLUS)) is the derivative of a
(piecewise linear) tropical function. INTEGERS_MOD and POLYNOMIALS are for concrete values.
"""
import builtins
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Optional

import numpy as np

from autodidax.core.array import get_aval, sub
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, sin_p, cos_p, reduce_sum_p,
    greater_p, less_p, transpose_p, broadcast_p, pow_p,
    div_p, matmul_p, exp_p, log_p, min_p, reduce_min_p, where_p,
    add, mul, neg, div, pow, exp, log, reduce_sum,
    greater, less, transpose, broadcast, minimum, reduce_min, where, expand_dims, matmul_operands
)
from autodidax.core.tracer import Trace, Tracer, new_dynamic

@dataclass(frozen=True)
class Semiring:
    """
    add and mul are associative, add is commutative, and mul distributes over add.
    zero is the identity of add, and anything times zero is zero. one is the identity of mul.
    """
    name: str
    add: Callable
    mul: Callable
    sum: Callable                       # (x, axis) -> add along those axes
    zero: Any
    one: Any
    # These don't exist in every semiring
    neg: Optional[Callable] = None
    div: Optional[Callable] = None
    pow: Optional[Callable] = None      # (x, n). By default multiply n times, for integers
    # Turn ordinary numbers into elements
    convert: Callable = lambda x: x

# EvalTrace can do without tracers, because numpy arrays already know what + and * are.
# Here they mean something else, so values need to be boxed.
class SemiringTracer(Tracer):
    def __init__(self, trace, val, number=None):
        self._trace = trace
        self.val = val
        self.number = number  # for constants, from before conversion. (x^2 is x*x in any semiring)

    @property
    def aval(self):
        return get_aval(self.val)

class SemiringTrace(Trace):
    @property
    def semiring(self) -> Semiring:
        return self.main.global_data[0]

    def pure(self, val):
        return SemiringTracer(self, self.semiring.convert(val), number=val)
    lift = pure

    def process_primitive(self, primitive, tracers, params):
        vals = [t.val for t in tracers]
        if primitive is pow_p and tracers[1].number is not None:
            vals[1] = tracers[1].number
        # This trace is dynamic: it also gets the operations on constants. But the + inside
        # of a rule is an ordinary +. So leave it to the dynamic trace from before this one.
        with new_dynamic(self.main.global_data[1]):
            out = semiring_rules[primitive](self.semiring, *vals, **params)
        return [SemiringTracer(self, out)]

# (semiring, *inputs) -> output
semiring_rules = {}

semiring_rules[add_p] = lambda R, x, y: R.add(x, y)
semiring_rules[mul_p] = lambda R, x, y: R.mul(x, y)

def sum_rule(R, x, *, axis):
    # The sum of nothing is zero. (np.min has no answer to that.)
    shape = get_aval(x).shape
    if any(shape[ax] == 0 for ax in axis):
        out = np.empty([d for i, d in enumerate(shape) if i not in axis], np.asarray(R.zero).dtype)
        out[...] = R.zero
        return out
    return R.sum(x, axis) if axis else x
semiring_rules[reduce_sum_p] = sum_rule

# The element (i, j) of A @ B is sum_k(A_ik * B_kj).
def matmul_rule(R, x, y):
    a, b, axes = matmul_operands(x, y)
    return sum_rule(R, R.mul(a, b), axis=axes)
semiring_rules[matmul_p] = matmul_rule

def pow_rule(R, x, n):
    if R.pow is not None:
        return R.pow(x, n)
    if isinstance(n, Tracer) or np.size(n) == 0 or np.any(np.not_equal(n, np.ravel(n)[0])) or np.ravel(n)[0] % 1:
        raise TypeError(f"{R.name}: x^n is only defined for a constant integer n")
    n = int(np.ravel(n)[0])
    if n < 0:
        if R.div is None: raise TypeError(f"{R.name} has no division")
        return R.div(R.convert(np.ones(get_aval(x).shape, np.int64)), pow_rule(R, x, -n))
    # repeated squaring
    out = np.empty(get_aval(x).shape, np.asarray(R.one).dtype)
    out[...] = R.one
    while n:
        if n % 2: out = R.mul(out, x)
        n //= 2
        if n: x = R.mul(x, x)
    return out
semiring_rules[pow_p] = pow_rule

# --- Operations that are unchanged or undefined ---

# e.g. negation is not well-defined in the min-plus semiring because there are no additive
# inverses. min(a, x) = infinity (the additive identity) has no solution for x.
# We can return NaN to signal this, in the semirings that use floats.
# Neither are trigonometric functions, exp and log.
def undefined(R, x):
    if not np.issubdtype(np.asarray(R.zero).dtype, np.floating):
        raise TypeError(f"this operation is not defined in {R.name}")
    return np.full(get_aval(x).shape, np.nan)

for p in [sin_p, cos_p, exp_p, log_p]:
    semiring_rules[p] = undefined
semiring_rules[neg_p] = lambda R, x: undefined(R, x) if R.neg is None else R.neg(x)

def div_rule(R, x, y):
    if R.div is None: raise TypeError(f"{R.name} has no division")
    return R.div(x, y)
semiring_rules[div_p] = div_rule

# min is not an operation of a semiring, unless it is its +.
def min_rule(R, x, y):
    if R.add is not minimum: raise TypeError(f"min is not defined in {R.name}")
    return minimum(x, y)
semiring_rules[min_p] = min_rule

def reduce_min_rule(R, x, *, axis):
    if R.add is not minimum: raise TypeError(f"min is not defined in {R.name}")
    return sum_rule(R, x, axis=axis)
semiring_rules[reduce_min_p] = reduce_min_rule

# Comparison operators work the same way.
semiring_rules[greater_p] = lambda R, x, y: greater(x, y)
semiring_rules[less_p] = lambda R, x, y: less(x, y)
semiring_rules[where_p] = lambda R, cond, x, y: where(cond, x, y)

# Structural operations that only change the shape of the array remain the same.
semiring_rules[transpose_p] = lambda R, x, *, perm: transpose(x, perm)
semiring_rules[broadcast_p] = lambda R, x, *, shape, axes: broadcast(x, shape, axes)

# --- Semirings ---

# The usual one.
REAL = Semiring("(+, x)", add, mul, reduce_sum, 0., 1., neg=neg, div=div, pow=pow)

# Tropical: shortest paths.
#   Power (x^n) is repeated multiplication, which is repeated standard addition.
#   So, x^n becomes x * n in the standard sense. (x^0 is one, so 0, also if x is infinite.)
def tropical_pow(x, n):
    with np.errstate(invalid='ignore'):
        out = mul(x, n)
    return out if isinstance(n, Tracer) else where(np.equal(n, 0), 0., out)

MIN_PLUS = Semiring("(min, +)", minimum, add, reduce_min, np.inf, 0., div=sub, pow=tropical_pow)

# The probability of the most likely path (Viterbi). For numbers >= 0.
def maximum(x, y): return neg(minimum(neg(x), neg(y)))
def reduce_max(x, axis): return neg(reduce_min(neg(x), axis))

MAX_TIMES = Semiring("(max, x)", maximum, mul, reduce_max, 0., 1., div=div, pow=pow)

# Is there a path at all?
def to_bool(x):
    if get_aval(x).dtype == bool: return x
    if isinstance(x, Tracer): raise TypeError("(or, and) needs booleans")
    return np.not_equal(x, 0)

BOOLEAN = Semiring("(or, and)", add, mul, lambda x, axis: greater(reduce_sum(x, axis), 0),
                   False, True, convert=to_bool)

def SOFTMIN(temperature: float) -> Semiring:
    """
    In between (+, x) and (min, +). A number x stands for the weight exp(-x / T), and weights
    are added and multiplied as usual. So x "+" y = -T log(exp(-x / T) + exp(-y / T)).

    As T -> 0 that is min(x, y). A gradient is not one path anymore, but the probability of
    each edge, if a path has probability proportional to exp(-length / T).
    T = 1 is the log semiring, that works with negative log probabilities.
    """
    if not temperature > 0:
        raise ValueError("the temperature needs to be positive. (For 0, use MIN_PLUS)")
    T = float(temperature)

    def from_weights(smallest, total):
        # avoid log(0). its value would be right (inf), but its derivative would be 0/0
        some = greater(total, 0.)
        return where(some, sub(smallest, mul(log(where(some, total, 1.)), T)), np.inf)

    def finite(x):
        # the log sum exp trick: measure from the smallest, unless that is infinite
        return where(less(x, np.inf), x, 0.)

    def weight(x, smallest):
        return exp(mul(sub(smallest, x), 1 / T))

    def softmin_add(x, y):
        smallest = finite(minimum(x, y))
        return from_weights(smallest, add(weight(x, smallest), weight(y, smallest)))

    def softmin_sum(x, axis):
        smallest = finite(reduce_min(x, axis))
        return from_weights(smallest, reduce_sum(weight(x, expand_dims(smallest, axis)), axis))

    return Semiring(f"softmin, T = {T:g}", softmin_add, add, softmin_sum, np.inf, 0.,
                    div=sub, pow=tropical_pow)

def INTEGERS_MOD(p: int) -> Semiring:
    """
    Exact arithmetic with the integers modulo a prime p < 2^31. Even has division.
    A float is a fraction (with a power of 2 below the line), so it can be converted exactly.
    """
    def convert(x):
        def to_element(v):
            v = Fraction(v)
            return v.numerator * pow_mod(v.denominator, -1) % p
        if isinstance(x, Tracer): raise TypeError(f"integers mod {p} need concrete values")
        x = np.asarray(x)
        if x.dtype == bool or np.issubdtype(x.dtype, np.integer): return np.mod(x.astype(np.int64), p)
        return np.array([to_element(float(v)) for v in x.ravel()], np.int64).reshape(x.shape)

    def pow_mod(x, n): return builtins.pow(int(x), n, p)

    def inverse(x):
        x = np.asarray(x)
        if np.any(x == 0): raise ZeroDivisionError(f"division by zero, mod {p}")
        return np.array([pow_mod(v, -1) for v in x.ravel()], np.int64).reshape(x.shape)

    # products are below 2^62, so they fit
    times = lambda x, y: np.mod(np.multiply(x, y), p)
    return Semiring(f"integers mod {p}", lambda x, y: np.mod(np.add(x, y), p), times,
                    lambda x, axis: np.mod(np.sum(x, axis), p), np.int64(0), np.int64(1),
                    neg=lambda x: np.mod(np.negative(x), p),
                    div=lambda x, y: times(x, inverse(y)), convert=convert)

class Polynomial:
    """With integer (>= 0) coefficients: {((variable, power), ...): coefficient}"""
    def __init__(self, terms=()):
        self.terms = {m: c for m, c in dict(terms).items() if c != 0}

    @classmethod
    def variable(cls, name): return cls({((name, 1),): 1})

    def __add__(self, other):
        return Polynomial({m: self.terms.get(m, 0) + other.terms.get(m, 0)
                           for m in {**self.terms, **other.terms}})

    def __mul__(self, other):
        terms = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                powers = dict(m1)
                for name, n in m2: powers[name] = powers.get(name, 0) + n
                m = tuple(sorted(powers.items()))
                terms[m] = terms.get(m, 0) + c1 * c2
        return Polynomial(terms)

    def __eq__(self, other): return isinstance(other, Polynomial) and self.terms == other.terms
    def __hash__(self): return hash(frozenset(self.terms.items()))

    def __repr__(self):
        def term(m, c):
            factors = [name if n == 1 else f"{name}^{n}" for name, n in m]
            return "·".join(([] if c == 1 and factors else [str(c)]) + factors)
        order = lambda item: (sum(n for _, n in item[0]), item[0])
        return " + ".join(term(m, c) for m, c in sorted(self.terms.items(), key=order)) or "0"

def as_objects(x):
    out = np.empty(np.shape(x), object)
    out[...] = x
    return out

def to_polynomial(x):
    if isinstance(x, Tracer): raise TypeError("polynomials need concrete values")
    x = np.asarray(x)
    out = np.empty(x.shape, object)
    for i in np.ndindex(x.shape):
        out[i] = x[i] if isinstance(x[i], Polynomial) else constant_polynomial(x[i])
    return out

def constant_polynomial(c):
    if c < 0 or c % 1:
        raise TypeError(f"the coefficients of N[X] are 0, 1, 2, ..., not {c}")
    return Polynomial({(): int(c)})

# The free commutative semiring: it does not forget anything. Each term is one way to get the
# output, with the inputs that it used. Substitute numbers for the variables, and get the
# answer in any other semiring.
POLYNOMIALS = Semiring(
    "polynomials",
    add=lambda x, y: as_objects(np.add(x, y)),
    mul=lambda x, y: as_objects(np.multiply(x, y)),
    sum=lambda x, axis: as_objects(np.sum(x, axis)),
    zero=as_objects(Polynomial()), one=as_objects(Polynomial({(): 1})), convert=to_polynomial)
