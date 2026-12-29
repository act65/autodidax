"""
Run a program as if in floats with only a few bits: round after every operation.

A sum of n numbers is n - 1 additions from left to right, that each round. (Hardware often adds
them up with more bits, and rounds once.) The values are kept as float64, which can represent all of
the smaller formats. Rounding uses np.frexp, so this has to be the innermost interpreter:
low_precision(grad(f), FLOAT16) works.
"""
from typing import NamedTuple

import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.primitives import (
    Primitive, add_p, div_p, matmul_p, mul_p, reduce_sum_p, matmul_operands)
from autodidax.core.tracer import Trace, Tracer
from autodidax.interpreters.eval import impl_rules

class Format(NamedTuple):
    """As in IEEE 754: one bit for the sign, and the largest exponent is for inf and nan"""
    name: str
    exponent_bits: int
    mantissa_bits: int

    @property
    def largest_exponent(self): return 2 ** (self.exponent_bits - 1) - 1
    @property
    def largest(self): return (2. - 2. ** -self.mantissa_bits) * 2. ** self.largest_exponent
    @property
    def smallest(self): return 2. ** (1 - self.largest_exponent - self.mantissa_bits)

    def round(self, x):
        """to the nearest number of this format, and to even if there are two"""
        x = np.asarray(x)
        if not np.issubdtype(x.dtype, np.floating): return x
        x = x.astype(np.float64)
        exponent = np.maximum(np.frexp(x)[1] - 1, 1 - self.largest_exponent)
        with np.errstate(invalid='ignore', over='ignore', under='ignore'):
            digits = np.rint(np.ldexp(x, self.mantissa_bits - exponent))
            out = np.ldexp(digits, exponent - self.mantissa_bits)
        out = np.where(np.isfinite(x), out, x)
        return np.where(np.abs(out) > self.largest, np.copysign(np.inf, x), out)

FLOAT32 = Format("float32", 8, 23)
FLOAT16 = Format("float16", 5, 10)
BFLOAT16 = Format("bfloat16", 8, 7)
FLOAT8 = Format("float8 (5 bits exponent, 2 bits mantissa)", 5, 2)
FLOAT8_E4M3 = Format("float8 (4 bits exponent, 3 bits mantissa)", 4, 3)

def rounded_sum(x, axis, round):
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.floating): return impl_rules[reduce_sum_p](x, axis=axis)[0]
    terms = np.moveaxis(x, axis, range(len(axis))).reshape(-1, *np.delete(x.shape, axis).astype(int))
    if len(terms) == 0: return np.zeros(terms.shape[1:])
    total = terms[0]
    for term in terms[1:]: total = round(np.add(total, term))
    return total

def rounded(primitive: Primitive, inputs, params, round):
    """the result of a primitive, if every number that it computes is rounded"""
    # overflow, and things like inf - inf, are a normal part of life down here
    with np.errstate(all='ignore'):
        if primitive is reduce_sum_p: return rounded_sum(*inputs, params['axis'], round)
        if primitive is matmul_p:
            a, b, axes = matmul_operands(*inputs)
            return rounded_sum(round(np.multiply(a, b)), axes, round)
        out, = impl_rules[primitive](*inputs, **params)
        return round(out)

class RoundedTracer(Tracer):
    def __init__(self, trace, val):
        self._trace = trace
        self.val = val

    @property
    def aval(self): return get_aval(self.val)

class RoundedTrace(Trace):
    """global_data: a function that rounds"""
    def pure(self, val):
        if isinstance(val, Tracer):
            raise TypeError("low_precision needs concrete values. Try low_precision(grad(f), format) "
                            "instead of grad(low_precision(f, format))")
        return RoundedTracer(self, self.main.global_data(val))
    lift = pure

    def process_primitive(self, primitive, tracers, params):
        return [RoundedTracer(self, rounded(primitive, [t.val for t in tracers], params, self.main.global_data))]
