"""
Tropical algebra, the (min, +) semiring: + means min, and * means +.

The rules are written with primitives, not numpy. So other interpreters can look inside,
e.g. grad(tropical(f)) is the derivative of a (piecewise linear) tropical function.
"""
import numpy as np

from autodidax.core.array import get_aval, sub
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, sin_p, cos_p, reduce_sum_p,
    greater_p, less_p, transpose_p, broadcast_p, pow_p,
    div_p, matmul_p, exp_p, log_p, min_p, reduce_min_p, where_p,
    add, mul, greater, less, transpose, broadcast, minimum, reduce_min, where, matmul_operands
)
from autodidax.core.tracer import Trace, Tracer, new_dynamic

# EvalTrace can do without tracers, because numpy arrays already know what + and * are.
# Here they mean something else, so values need to be boxed.
class TropicalTracer(Tracer):
    def __init__(self, trace, val):
        self._trace = trace
        self.val = val

    @property
    def aval(self):
        return get_aval(self.val)

class TropicalEvalTrace(Trace):
    pure = lift = lambda self, val: TropicalTracer(self, val)

    def process_primitive(self, primitive, tracers, params):
        # This trace is dynamic: it also gets the operations on constants. But the + inside
        # of a rule is an ordinary +. So leave it to the dynamic trace from before this one.
        with new_dynamic(self.main.global_data):
            outs = tropical_impl_rules[primitive](*(t.val for t in tracers), **params)
        return [TropicalTracer(self, out) for out in outs]

# Define the implementation rules for a tropical (min, +) algebra.
tropical_impl_rules = {}

# Tropical addition is standard minimum.
tropical_impl_rules[add_p] = lambda x, y: [minimum(x, y)]

# Tropical multiplication is standard addition.
tropical_impl_rules[mul_p] = lambda x, y: [add(x, y)]

# Tropical division is the inverse of tropical multiplication (addition), so it's standard subtraction.
tropical_impl_rules[div_p] = lambda x, y: [sub(x, y)]

# Tropical power (x^y) is repeated tropical multiplication, which is repeated standard addition.
# So, x^y becomes x * y in the standard sense.
# (x^0 is the multiplicative identity, which is 0, also if x is infinite.)
def tropical_pow(x, y):
    with np.errstate(invalid='ignore'):
        out = mul(x, y)
    return [out if isinstance(y, Tracer) else where(np.equal(y, 0), 0., out)]
tropical_impl_rules[pow_p] = tropical_pow

# A sum reduction in standard algebra becomes a minimum reduction in tropical algebra.
# (The sum of nothing is the additive identity, which is infinity.)
def tropical_sum(x, *, axis):
    shape = get_aval(x).shape
    if any(shape[ax] == 0 for ax in axis):
        return [np.full([d for i, d in enumerate(shape) if i not in axis], np.inf)]
    return [reduce_min(x, axis)]
tropical_impl_rules[reduce_sum_p] = tropical_sum

# Matrix multiplication (A @ B) in tropical algebra is a "min-plus" operation.
# The element (i, j) of the result is min_k(A_ik + B_kj).
def tropical_matmul(x, y):
    a, b, axes = matmul_operands(x, y)
    return tropical_sum(add(a, b), axis=axes)
tropical_impl_rules[matmul_p] = tropical_matmul

# --- Operations that are unchanged or undefined ---

# Negation is not well-defined in the min-plus semiring because there are no additive inverses.
# min(a, x) = infinity (the additive identity) has no solution for x.
# We can return NaN to signal this.
# Neither are trigonometric functions, exp and log.
def undefined(x):
    return [np.full(get_aval(x).shape, np.nan)]
for p in [neg_p, sin_p, cos_p, exp_p, log_p]:
    tropical_impl_rules[p] = undefined

# min is the same as +. (There is no max.)
tropical_impl_rules[min_p] = lambda x, y: [minimum(x, y)]
tropical_impl_rules[reduce_min_p] = tropical_sum

# Comparison operators work the same way.
tropical_impl_rules[greater_p] = lambda x, y: [greater(x, y)]
tropical_impl_rules[less_p] = lambda x, y: [less(x, y)]
tropical_impl_rules[where_p] = lambda cond, x, y: [where(cond, x, y)]

# Structural operations that only change the shape of the array remain the same.
tropical_impl_rules[transpose_p] = lambda x, *, perm: [transpose(x, perm)]
tropical_impl_rules[broadcast_p] = lambda x, *, shape, axes: [broadcast(x, shape, axes)]
