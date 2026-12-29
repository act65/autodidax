from autodidax.core.primitives import bind, sin
from autodidax.core.tracer import Trace, Tracer, new_main
from autodidax.core.array import get_aval

# What travels through the program: a value, and the length of
# the longest chain of operations that was needed to get it.
class DepthTracer(Tracer):
    def __init__(self, trace, val, depth):
        self._trace, self.val, self.depth = trace, val, depth
    aval = property(lambda self: get_aval(self.val))

class DepthTrace(Trace):
    # what to do with constants
    pure = lift = lambda self, val: DepthTracer(self, val, 0)

    # what to do with an operation
    def process_primitive(self, primitive, tracers, params):
        outs = bind(primitive, *(t.val for t in tracers), **params)
        depth = 1 + max(t.depth for t in tracers)
        return [DepthTracer(self, out, depth) for out in outs]

def depth(f):
    def depth_f(x):
        with new_main(DepthTrace) as main:
            return f(DepthTracer(DepthTrace(main), x, 0)).depth
    return depth_f

print("one after the other:", depth(lambda x: ((x + 1) + 2) + 3)(0.))
print("in parallel:        ", depth(lambda x: (x + 1) + sin(x))(0.))

from autodidax.tools.vjp import grad
print("of a gradient:      ", depth(grad(lambda x: sin(x) * sin(x)))(1.))
