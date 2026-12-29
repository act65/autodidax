"""
Exact real numbers. A number is not a float, but the recipe that made it. To get digits, run the
recipe with intervals. If the interval that comes out is too wide, then do it again with more bits.
So rounding errors are still made, but never seen.

What can't be done: decide that two numbers are equal. If x and y have the same first 1000 digits,
then the next could still differ. So comparisons that are too close raise `Undecided`. Fractions are
the exception, so 0.1 + 0.2 > 0.3 is False. minimum(x, y) is fine too, since that has no need to
know which of the two it is.
"""
from fractions import Fraction
from math import isqrt

import numpy as np

from autodidax.core.array import ConcreteArray, ShapedArray
from autodidax.core.primitives import min_p, reduce_min_p
from autodidax.core.tracer import Trace, Tracer
from autodidax.interpreters.eval import impl_rules

class Undecided(ArithmeticError):
    """More bits than we are willing to compute might still give an answer, but might not."""

COMPARE_BITS = 4096      # to tell two numbers apart
FRACTION_BITS = 2048     # fractions that are larger than this are not worth it
MAX_EXPONENT = 1 << 18   # of 2. Larger numbers have too many digits to write down

# --- Intervals (lo, hi) of integers, that stand for lo / 2^w and hi / 2^w. None is unknown.

def shift(x, k):
    """x * 2^k, rounded down"""
    return x << k if k >= 0 else x >> -k

def ceil_shift(x, k): return -shift(-x, k)
def ceil_div(a, b): return -(-a // b)

def rescale(interval, old, new):
    if interval is None or old == new: return interval
    return shift(interval[0], new - old), ceil_shift(interval[1], new - old)

def fraction_interval(q, w):
    n = q.numerator << w
    return n // q.denominator, ceil_div(n, q.denominator)

def add(w, x, y): return x[0] + y[0], x[1] + y[1]
def neg(w, x): return -x[1], -x[0]

def mul(w, x, y):
    corners = [a * b for a in x for b in y]
    return min(corners) >> w, ceil_shift(max(corners), -w)

def square(w, x):
    a, b = sorted(map(abs, x))
    if x[0] <= 0 <= x[1]: a = 0
    return a * a >> w, ceil_shift(b * b, -w)

def inverse(w, x):
    if x[0] <= 0 <= x[1]: return None
    return (1 << 2 * w) // x[1], ceil_div(1 << 2 * w, x[0])

def minimum(w, x, y): return min(x[0], y[0]), min(x[1], y[1])

def sqrt(w, x):
    if x[1] < 0: raise ValueError("the square root of a negative number")
    return isqrt(max(x[0], 0) << w), isqrt(x[1] << w) + 1

# These return a number that is at most `ERROR` units away from the answer.
ERROR = 2

def exp_point(x, w):
    if x > MAX_EXPONENT << w: raise OverflowError("exp of a large number has too many digits")
    if x < -(w + 2) << w: return 0  # e^x < 2^-w
    # exp(x) = exp(x / 2^s)^(2^s). Each of the squarings doubles the relative error.
    s = max((abs(x) >> w).bit_length(), 0) + 8
    size = max(3 * (x >> w) // 2 + 2, 0)  # the answer is at most 2^size
    v = w + size + s + w.bit_length() + 16
    r = shift(x, v - w - s)
    term = total = 1 << v
    n = 1
    while term not in (0, -1):
        term = (term * r >> v) // n
        total += term
        n += 1
    for _ in range(s): total = total * total >> v
    return total >> v - w

def atanh_series(num, den, v, sign=1):
    """atanh(num / den) for sign = 1, and atan for -1. For num / den < 1/2."""
    x = (num << v) // den
    xx, power, total, n = x * x >> v, x, x, 1
    while power not in (0, -1):
        power = sign * (power * xx >> v)
        n += 2
        total += power // n
    return total

constants = {}
def cached(name, w, compute):
    """`compute(v)` returns the constant times 2^v, with an error far below 2^32"""
    if constants.get(name, (-1,))[0] < w:
        constants[name] = w, compute(w + 64) >> 32  # w + 32 bits, and those are right
    bits, value = constants[name]
    return value >> bits + 32 - w

def log2_point(w): return cached("log 2", w, lambda v: 2 * atanh_series(1, 3, v))
def pi_point(w): return cached("pi", w, lambda v: 16 * atanh_series(1, 5, v, -1) - 4 * atanh_series(1, 239, v, -1))

def log_point(x, w):
    # x / 2^w = 2^k y, with y between 1/2 and 1. log(y) = 2 atanh((y - 1) / (y + 1))
    k = x.bit_length() - w
    v = w + abs(k).bit_length() + w.bit_length() + 16
    one, y = 1 << v, shift(x, v - w - k)
    return (2 * atanh_series(y - one, y + one, v) + k * log2_point(v)) >> v - w

def cos_point(x, w, quarter_turns=0):
    """cos(x + quarter_turns pi / 2)"""
    size = (abs(x) >> w).bit_length() + 2
    v = w + size + w.bit_length() + 16
    half_pi = pi_point(v) >> 1
    x = shift(x, v - w)
    k = (2 * x + half_pi) // (2 * half_pi)  # the nearest multiple
    r, k = x - k * half_pi, (k + quarter_turns) % 4
    rr = r * r >> v
    term, n = (1 << v, 1) if k % 2 == 0 else (r, 2)
    total = 0
    while term not in (0, -1):
        total += term
        term = -(term * rr >> v) // (n * (n + 1))
        n += 2
    # cos(r + pi/2) = -sin(r), cos(r + pi) = -cos(r), cos(r + 3 pi / 2) = sin(r)
    return (total if k in (0, 3) else -total) >> v - w

def exp(w, x): return max(exp_point(x[0], w) - ERROR, 0), exp_point(x[1], w) + ERROR

def log(w, x):
    if x[1] < 0: raise ValueError("log of a negative number")
    return None if x[0] <= 0 else (log_point(x[0], w) - ERROR, log_point(x[1], w) + ERROR)

def cosine(quarter_turns):
    def rule(w, x):
        # changing x by e, changes the cosine by at most e
        middle = x[0] + x[1] >> 1
        y, e, one = cos_point(middle, w, quarter_turns), x[1] - middle + ERROR, 1 << w
        return max(y - e, -one), min(y + e, one)
    return rule
cos, sin = cosine(0), cosine(3)

def pi(w): return pi_point(w) - ERROR, pi_point(w) + ERROR

# --- Recipes

class Real:
    """
    A number: either a fraction, or `rule` applied to other numbers.
    x.decimals(50) gives digits, and float(x) the nearest float.
    """
    __slots__ = ("fraction", "rule", "inputs", "bits", "interval")

    def __init__(self, fraction=None, rule=None, inputs=()):
        self.fraction, self.rule, self.inputs = fraction, rule, inputs
        self.bits, self.interval = 0, None  # the best one so far

    @staticmethod
    def convert(x):
        """
        A float is read as the shortest decimal that rounds to it. So 0.1 is 1/10, and not
        the binary fraction 0.1000000000000000055511151231257827...
        """
        if isinstance(x, Real): return x
        if isinstance(x, Tracer):
            raise TypeError("exact needs concrete values. Try exact(grad(f)) instead of grad(exact(f))")
        if isinstance(x, (np.bool_, bool)): x = int(x)
        if isinstance(x, (np.floating, float)):
            if not np.isfinite(x): raise ValueError(f"{x} is not a real number")
            x = str(x)
        elif isinstance(x, np.integer): x = int(x)
        return Real(Fraction(x))

    def at(self, w):
        """an interval that contains the number, using w bits after the point. None if we can't tell"""
        # A loop and not a recursion, because programs can be deeper than python's stack
        todo = [self]
        while todo:
            x = todo[-1]
            if x.bits >= w:
                todo.pop()
                continue
            missing = [y for y in x.inputs if y.bits < w]
            if missing:
                todo += missing
                continue
            if x.fraction is not None:
                interval = fraction_interval(x.fraction, w)
            else:
                inputs = [rescale(y.interval, y.bits, w) for y in x.inputs]
                interval = None if None in inputs else x.rule(w, *inputs)
                # Too wide to be of any use, and it would only get larger.
                if interval is not None:
                    if interval[1] - interval[0] > 1 << w + 64: interval = None
                    elif max(map(abs, interval)).bit_length() > w + MAX_EXPONENT:
                        raise OverflowError("this number has too many digits")
            x.bits, x.interval = w, interval
            todo.pop()
        return rescale(self.interval, self.bits, w)

    def refine(self, start=64, limit=COMPARE_BITS):
        """ever better intervals, as (w, lo, hi)"""
        w = start
        while True:
            interval = self.at(w)
            if interval is not None: yield (w, *interval)
            if w >= limit: return
            w = min(2 * w, limit)

    # --- getting digits

    def decimals(self, n) -> str:
        """n digits after the point. The last one is rounded"""
        scale = 10 ** n
        if self.fraction is not None: return with_point(round(self.fraction * scale), n)
        bits = 4 * n + 64
        for w, lo, hi in self.refine(bits, 64 * bits):
            a, b = (2 * v * scale + (1 << w) >> w + 1 for v in (lo, hi))
            # They keep differing if the digits after these are exactly 5000...
            # Then either one is fine, as they are both half a digit away.
            if a == b or (b - a == 1 and w >= 8 * bits): return with_point(b, n)
        raise Undecided(f"could not find {n} decimals. Is there a division by 0, or the log of 0?")

    def __float__(self):
        if self.fraction is not None: return float(self.fraction)
        for w, lo, hi in self.refine(128, 1 << 15):
            a, b = float(Fraction(lo, 1 << w)), float(Fraction(hi, 1 << w))
            if a == b or (hi - lo) << 1100 <= 1 << w: return b
        raise Undecided("could not find the nearest float. Is there a division by 0, or the log of 0?")

    def __repr__(self): return f"Real({self.decimals(20)}{'' if self.is_short() else '...'})"
    def is_short(self): return self.fraction is not None and (self.fraction * 10 ** 20).denominator == 1

    # --- comparisons

    def sign(self):
        if self.fraction is not None: return (self.fraction > 0) - (self.fraction < 0)
        for w, lo, hi in self.refine():
            if lo > 0: return 1
            if hi < 0: return -1
        raise Undecided(f"these numbers are equal in the first {COMPARE_BITS * 3 // 10} decimals, but that does "
                        "not prove that they are the same")

    def __gt__(self, other): return (self - other).sign() > 0
    def __lt__(self, other): return (self - other).sign() < 0
    def __eq__(self, other): return (self - other).sign() == 0  # only ever True for fractions

    # --- arithmetic. These names are also how np.sin finds it, for an array of objects

    def __neg__(self): return apply(neg, self)
    def __add__(self, other): return apply(add, self, other)
    def __mul__(self, other): return apply(square, self) if self is other else apply(mul, self, other)
    def __sub__(self, other): return self + -Real.convert(other)
    def __truediv__(self, other): return self * Real.convert(other).inverse()
    __radd__, __rmul__ = __add__, __mul__
    def __rsub__(self, other): return Real.convert(other) - self
    def __rtruediv__(self, other): return Real.convert(other) / self
    def minimum(self, other): return apply(minimum, self, other)
    def inverse(self):
        if self.fraction == 0: raise ZeroDivisionError("division by 0")
        return apply(inverse, self)
    def exp(self): return Real(Fraction(1)) if self.fraction == 0 else apply(exp, self)
    def cos(self): return Real(Fraction(1)) if self.fraction == 0 else apply(cos, self)
    def sin(self): return self if self.fraction == 0 else apply(sin, self)
    def log(self):
        if self.fraction is not None and self.fraction <= 0: raise ValueError("log of a number that is not positive")
        return Real(Fraction(0)) if self.fraction == 1 else apply(log, self)

    def __pow__(self, other):
        n = Real.convert(other)
        if n.fraction is None: return (n * self.log()).exp()
        if n.fraction < 0: return (self ** -n).inverse()
        if self.fraction == 0: return Real(Fraction(int(n.fraction == 0)))
        if n.fraction.denominator == 2: return apply(sqrt, self) ** Real(n.fraction * 2)
        if n.fraction.denominator != 1: return (n * self.log()).exp()
        n, x, out = int(n.fraction), self, None
        while n:
            if n % 2: out = x if out is None else out * x
            n //= 2
            if n: x = x * x
        return Real(Fraction(1)) if out is None else out
    def __rpow__(self, other): return Real.convert(other) ** self

def to_digits(n):
    """str(n), but python refuses that for more than 4300 digits"""
    if n.bit_length() < 10000: return str(n)
    k = n.bit_length() * 3 // 20  # about half of the digits
    high, low = divmod(n, 10 ** k)
    return to_digits(high) + to_digits(low).rjust(k, "0")

def with_point(n, decimals):
    digits = to_digits(abs(n)).rjust(decimals + 1, "0")
    return "-" * (n < 0) + digits[:len(digits) - decimals] + ("." + digits[len(digits) - decimals:] if decimals else "")

on_fractions = {add: lambda x, y: x + y, mul: lambda x, y: x * y, neg: lambda x: -x, square: lambda x: x * x,
                inverse: lambda x: 1 / x, minimum: min}

def apply(rule, *inputs):
    inputs = tuple(map(Real.convert, inputs))
    if rule in on_fractions and all(x.fraction is not None for x in inputs):
        out = on_fractions[rule](*(x.fraction for x in inputs))
        if out.numerator.bit_length() + out.denominator.bit_length() <= FRACTION_BITS: return Real(out)
    return Real(None, rule, inputs)

PI = Real(None, pi)

# --- The interpreter. numpy can do arithmetic on arrays of objects, so there are no new rules, but for min

to_real = np.frompyfunc(Real.convert, 1, 1)
np_minimum = np.frompyfunc(Real.minimum, 2, 1)

def real_array(x):
    """an array of `Real`, or of booleans"""
    if isinstance(x, Tracer): return Real.convert(x)  # an error
    x = np.asarray(x)
    if x.dtype == bool: return x
    if np.issubdtype(x.dtype, np.floating) and x.dtype != np.float64:
        x = np.array([Fraction(str(v)) if np.isfinite(v) else v for v in x.flat] + [None], object)[:-1].reshape(x.shape)
    return np.asarray(to_real(x), object)

class ExactTracer(Tracer):
    def __init__(self, trace, val):
        self._trace = trace
        self.val = val

    @property
    def aval(self):
        # Known booleans, so programs can branch on them.
        return ConcreteArray(self.val) if self.val.dtype == bool else ShapedArray(self.val.shape, np.float64)

class ExactTrace(Trace):
    pure = lift = lambda self, val: ExactTracer(self, real_array(val))

    def process_primitive(self, primitive, tracers, params):
        out, = exact_rules[primitive](*(t.val for t in tracers), **params)
        return [ExactTracer(self, real_array(out))]

def reduce_min_rule(x, *, axis):
    for ax in sorted(axis, reverse=True): x = np_minimum.reduce(real_array(x).astype(object), ax)
    return [x]

exact_rules = {**impl_rules, min_p: lambda x, y: [np_minimum(x, y)], reduce_min_p: reduce_min_rule}
