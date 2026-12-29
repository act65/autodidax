"""
Units of measurement, as types: metres don't add to seconds.

Zero is special, because 0 m = 0 s. So a constant 0 has unit None, which fits everywhere.
(This is not only nice in theory. The derivative of a constant is such a zero.)
"""
from fractions import Fraction
from typing import Any, NamedTuple, Optional

import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, sin_p, cos_p, exp_p, log_p, bind,
    reduce_sum_p, transpose_p, broadcast_p, greater_p, less_p, min_p, reduce_min_p, where_p)
from autodidax.core.tracer import Trace, Tracer
from autodidax.interpreters.fgrad import known_zero

class UnitError(TypeError): pass

class Unit:
    """A product of powers of base units, e.g. {'m': 1, 's': -2}. `9.8 * (m / s**2)` is a Quantity."""
    __array_ufunc__ = None  # so that array * unit calls Unit.__rmul__

    def __init__(self, powers=()):
        self.powers = {name: Fraction(p) for name, p in sorted(dict(powers).items()) if p != 0}

    def __mul__(self, other):
        if not isinstance(other, Unit): return NotImplemented
        names = {**self.powers, **other.powers}
        return Unit({n: self.powers.get(n, 0) + other.powers.get(n, 0) for n in names})
    def __pow__(self, n): return Unit({name: p * Fraction(n).limit_denominator(1000)
                                       for name, p in self.powers.items()})
    def __truediv__(self, other):
        return self * other ** -1 if isinstance(other, Unit) else NotImplemented
    def __rmul__(self, value): return Quantity(value, self)
    def __eq__(self, other): return isinstance(other, Unit) and self.powers == other.powers
    def __hash__(self): return hash(tuple(self.powers.items()))
    def __repr__(self):
        return ' '.join(n if p == 1 else f'{n}^{p}' for n, p in self.powers.items()) or 'dimensionless'

class Quantity(NamedTuple):
    value: Any
    unit: Unit
    def __repr__(self): return f'{self.value} {self.unit}'

dimensionless = Unit()

class UnitTracer(Tracer):
    def __init__(self, trace, val, unit: Optional[Unit]):
        self._trace = trace
        self.val = val
        self.unit = unit

    @property
    def aval(self):
        return get_aval(self.val)

class UnitTrace(Trace):
    pure = lift = lambda self, val: UnitTracer(self, val, None if known_zero(val) else dimensionless)

    def process_primitive(self, primitive, tracers, params):
        vals, units = [t.val for t in tracers], [t.unit for t in tracers]
        try:
            unit = unit_rules[primitive](vals, units)
        except UnitError as e:
            raise UnitError(f"{primitive.name}: {e}") from None
        val, = bind(primitive, *vals, **params)
        return [UnitTracer(self, val, unit)]

# values and units of the inputs -> unit of the output
unit_rules = {}

def same(vals, units):
    known = [u for u in units if u is not None]
    for u in known[1:]:
        if u != known[0]:
            raise UnitError(f"units don't match, {known[0]} and {u}")
    return known[0] if known else None
for p in [add_p, min_p, neg_p, reduce_sum_p, reduce_min_p, transpose_p, broadcast_p]:
    unit_rules[p] = same

def comparison(vals, units):
    same(vals, units)
    return dimensionless
unit_rules[greater_p] = unit_rules[less_p] = comparison
unit_rules[where_p] = lambda vals, units: same(vals[1:], units[1:])

def product(vals, units):
    x, y = units
    return None if x is None or y is None else x * y
unit_rules[mul_p] = unit_rules[matmul_p] = product
unit_rules[div_p] = lambda vals, units: None if units[0] is None else units[0] / (dimensionless if units[1] is None else units[1])

def transcendental(vals, units):
    # exp(x) = 1 + x + x^2/2 + ..., and those can only be added if x has no unit
    for u in units:
        if u is not None and u != dimensionless:
            raise UnitError(f"needs a dimensionless argument, not {u}")
    return dimensionless
for p in [sin_p, cos_p, exp_p, log_p]:
    unit_rules[p] = transcendental

def pow_unit(vals, units):
    (_, n), (x_unit, n_unit) = vals, units
    transcendental([n], [n_unit])
    if x_unit is None or x_unit == dimensionless:
        return dimensionless
    if isinstance(n, Tracer) or np.size(n) == 0 or np.any(np.not_equal(n, np.ravel(n)[0])):
        raise UnitError(f"the unit of ({x_unit})^n depends on n, so n needs to be one known number")
    return x_unit ** float(np.ravel(n)[0])
unit_rules[pow_p] = pow_unit
