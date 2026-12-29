import numpy as np
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, sin_p, cos_p, reduce_sum_p,
    greater_p, less_p, transpose_p, broadcast_p, pow_p,
    div_p, matmul_p, exp_p, log_p
)

from autodidax.core.array import get_aval
from autodidax.core.tracer import Trace, Tracer
from autodidax.core.utils import matmul_operands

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
        outs = tropical_impl_rules[primitive](*(t.val for t in tracers), **params)
        return [TropicalTracer(self, out) for out in outs]

# Define the implementation rules for a tropical (min, +) algebra.
tropical_impl_rules = {}

# Tropical addition is standard minimum.
tropical_impl_rules[add_p] = lambda x, y: [np.minimum(x, y)]

# Tropical multiplication is standard addition.
tropical_impl_rules[mul_p] = lambda x, y: [np.add(x, y)]

# Tropical division is the inverse of tropical multiplication (addition), so it's standard subtraction.
tropical_impl_rules[div_p] = lambda x, y: [np.subtract(x, y)]

# Tropical power (x^y) is repeated tropical multiplication, which is repeated standard addition.
# So, x^y becomes x * y in the standard sense.
# (x^0 is the multiplicative identity, which is 0, also if x is infinite.)
def tropical_pow(x, y):
    with np.errstate(invalid='ignore'):
        return [np.where(np.equal(y, 0), 0, np.multiply(x, y))]

tropical_impl_rules[pow_p] = tropical_pow

# A sum reduction in standard algebra becomes a minimum reduction in tropical algebra.
# (The sum of nothing is the additive identity, which is infinity.)
def tropical_sum(x, axis):
    x = np.asarray(x)
    if all(x.shape[ax] for ax in axis):
        return np.min(x, axis)
    return np.min(x.astype(np.result_type(x, 0.)), axis, initial=np.inf)

tropical_impl_rules[reduce_sum_p] = lambda x, *, axis: [tropical_sum(x, axis)]

# Matrix multiplication (A @ B) in tropical algebra is a "min-plus" operation.
# The element (i, j) of the result is min_k(A_ik + B_kj).
def tropical_matmul(x, y):
    a, b, squeeze = matmul_operands(np.asarray(x), np.asarray(y))
    ab = a + b
    return [np.squeeze(tropical_sum(ab, (ab.ndim - 2,)), squeeze)]

tropical_impl_rules[matmul_p] = tropical_matmul

# --- Operations that are unchanged or undefined ---

# Negation is not well-defined in the min-plus semiring because there are no additive inverses.
# min(a, x) = infinity (the additive identity) has no solution for x.
# We can return NaN to signal this.
def undefined(x):
    return [np.full(np.shape(x), np.nan)]

tropical_impl_rules[neg_p] = undefined

# Trigonometric functions, exp and log are not defined in tropical algebra.
tropical_impl_rules[sin_p] = undefined
tropical_impl_rules[cos_p] = undefined
tropical_impl_rules[exp_p] = undefined
tropical_impl_rules[log_p] = undefined

# Comparison operators work the same way.
tropical_impl_rules[greater_p] = lambda x, y: [np.greater(x, y)]
tropical_impl_rules[less_p] = lambda x, y: [np.less(x, y)]

# Structural operations that only change the shape of the array remain the same.
tropical_impl_rules[transpose_p] = lambda x, *, perm: [np.transpose(x, perm)]

def broadcast_impl(x, *, shape, axes):
    for axis in sorted(axes):
        x = np.expand_dims(x, axis)
    return [np.broadcast_to(x, shape)]

tropical_impl_rules[broadcast_p] = broadcast_impl
