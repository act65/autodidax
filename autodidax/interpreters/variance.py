"""
Propagation of uncertainty (the first order "delta method").

https://en.wikipedia.org/wiki/Propagation_of_uncertainty

Carrying only a variance per value is not enough. In `x + x` or `x * sin(x)` the two
operands are correlated, and their variances alone don't say how. (The variance of
x + x is 4 var(x), not 2 var(x).)

So instead, carry the sensitivity of each value to every (independent) input element,
`jac[i] = d mean / d input_i`. Then
    var = sum_i jac[i]^2 var(input_i)
and correlations between intermediate values are accounted for.
"""
import numpy as np

from autodidax.core.array import get_aval
from autodidax.core.tracer import Tracer, Trace
from autodidax.core.utils import unzip2
from autodidax.core.primitives import bind
from autodidax.interpreters.fgrad import known_zero, zeros_like
from autodidax.tools.jvp import jvp
from autodidax.tools.vmap import vmap

class VarTracer(Tracer):
    def __init__(self, trace, mean, jac):
        self._trace = trace
        self.mean = mean
        self.jac = jac  # shape (n_inputs, *mean.shape)

    @property
    def aval(self):
        return get_aval(self.mean)

class VarTrace(Trace):
    @property
    def input_vars(self):
        # the variance of each input element, shape (n_inputs,)
        return self.main.global_data

    def pure(self, val):
        # a constant: not sensitive to any of the inputs
        aval = get_aval(val)
        return VarTracer(self, val, np.zeros((len(self.input_vars), *aval.shape)))
    lift = pure

    def process_primitive(self, primitive, tracers, params):
        # One rule for every primitive: push all sensitivities through its jvp.
        means_in, jacs_in = unzip2((t.mean, t.jac) for t in tracers)
        op = lambda *xs: bind(primitive, *xs, **params)
        push = lambda *tangents: jvp(op, tuple(means_in), tangents)[1]
        means_out = op(*means_in)
        # Constants get a plain zero tangent, not a batch of them, so that rules can tell
        # that it is zero. (x ** 2 has no derivative to the 2 if x < 0.)
        in_axes = tuple(None if known_zero(j) else 0 for j in jacs_in)
        if all(ax is None for ax in in_axes):
            return [self.pure(m) for m in means_out]
        tangents = [zeros_like(m) if ax is None else j
                    for m, j, ax in zip(means_in, jacs_in, in_axes)]
        jacs_out = vmap(push, in_axes)(*tangents)
        return [VarTracer(self, m, j) for m, j in zip(means_out, jacs_out)]
