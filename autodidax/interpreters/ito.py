import numpy as np
from dataclasses import dataclass
from autodidax.core.array import get_aval
from autodidax.core.tracer import Trace, Tracer, new_main
from autodidax.core.utils import full_raise
from autodidax.core.primitives import add_p, mul_p, sin_p, bind1, sin, cos
from autodidax.tools.jvp import jvp

# A dataclass to hold our "unconstructed" value.
# It represents a process X_t with value `val` and differential dX_t = drift*dt + diffusion*dW_t
@dataclass
class ItoProcess:
    val: float
    drift: float = 0.0
    diffusion: float = 0.0

# --- Implementation Rules for Ito Calculus ---
ito_impl_rules = {}

# Rule for addition: f(x, y) = x + y
# The derivatives are simple, and there's no cross-term.
def add_impl(x: ItoProcess, y: ItoProcess):
    val = x.val + y.val
    drift = x.drift + y.drift
    diffusion = x.diffusion + y.diffusion
    return [ItoProcess(val, drift, diffusion)]

ito_impl_rules[add_p] = add_impl

# Rule for multiplication: f(x, y) = x * y
# This requires the Ito product rule: d(XY) = XdY + YdX + dX dY
# The dX dY term becomes (x.diffusion * y.diffusion) dt
def mul_impl(x: ItoProcess, y: ItoProcess):
    val = x.val * y.val
    # Drift comes from three sources: x*dY_drift, y*dX_drift, and the quadratic variation term
    drift = x.val * y.drift + y.val * x.drift + x.diffusion * y.diffusion
    # Diffusion is simpler: x*dY_diffusion + y*dX_diffusion
    diffusion = x.val * y.diffusion + y.val * x.diffusion
    return [ItoProcess(val, drift, diffusion)]

ito_impl_rules[mul_p] = mul_impl

# Rule for a unary function f(x), using Ito's Lemma.
# We need the first and second derivatives of the function.
def ito_unary_impl(x: ItoProcess, f, f_prime, f_double_prime):
    val = f(x.val)
    # Drift = f'(x) * (drift part of dX) + 0.5 * f''(x) * (diffusion part of dX)^2
    drift = f_prime(x.val) * x.drift + 0.5 * f_double_prime(x.val) * (x.diffusion ** 2)
    # Diffusion = f'(x) * (diffusion part of dX)
    diffusion = f_prime(x.val) * x.diffusion
    return [ItoProcess(val, drift, diffusion)]

# Example: sin(x)
ito_impl_rules[sin_p] = lambda x: ito_unary_impl(x, sin, cos, lambda x: -sin(x))

# Any other primitive, z = f(x, y, ...), using the multivariate version of Ito's Lemma.
#   drift = sum_i df/dx_i drift_i + 0.5 * sum_ij d^2f/dx_i dx_j diffusion_i diffusion_j
#   diffusion = sum_i df/dx_i diffusion_i
# These are first and second directional derivatives, so jvp (of jvp) can do the work.
# There is only one W_t, so all the processes are driven by the same noise.
def ito_generic_impl(f, *xs: ItoProcess):
    vals = tuple(x.val for x in xs)
    drifts = tuple(x.drift for x in xs)
    diffusions = tuple(x.diffusion for x in xs)

    df = lambda *vals: jvp(f, vals, diffusions)[1]
    val, first_order = jvp(f, vals, drifts)
    diffusion, second_order = jvp(df, vals, diffusions)
    return [ItoProcess(val, first_order + 0.5 * second_order, diffusion)]


# --- A Trace and an evaluation function to run it ---

class ItoTracer(Tracer):
    def __init__(self, trace, process: ItoProcess):
        self._trace = trace
        self.process = process

    @property
    def aval(self):
        return get_aval(self.process.val)

class ItoTrace(Trace):
    def pure(self, val):
        # a constant: no drift and no diffusion
        zeros = np.zeros(get_aval(val).shape)
        return ItoTracer(self, ItoProcess(val, zeros, zeros))
    lift = pure

    def process_primitive(self, primitive, tracers, params):
        processes = [t.process for t in tracers]
        if primitive in ito_impl_rules:
            outs = ito_impl_rules[primitive](*processes, **params)
        else:
            f = lambda *xs: bind1(primitive, *xs, **params)
            outs = ito_generic_impl(f, *processes)
        return [ItoTracer(self, out) for out in outs]

# A "jvp-like" function to trace our code
def ito_diff(f, primals, d_primals) -> ItoProcess:
    """
    Takes a function `f`, a primal value `primals = (x,)`, and the differential
    `d_primals = (drift, diffusion)`, meaning dX = drift*dt + diffusion*dW_t.
    Returns f(X) and its differential, as an ItoProcess.
    """
    x, = primals
    drift, diffusion = d_primals
    with new_main(ItoTrace) as main:
        trace = ItoTrace(main)
        out = f(ItoTracer(trace, ItoProcess(x, drift, diffusion)))
        return full_raise(trace, out).process
