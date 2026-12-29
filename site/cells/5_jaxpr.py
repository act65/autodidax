# What a gradient looks like
# Gradients are programs too, so you can print them. (Or take their gradient.)
import autodidax.utils
from autodidax.core.primitives import sin
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.tools.vjp import grad

f = lambda x: x * sin(x)
print(make_jaxpr(f, 1.)[0])
print(make_jaxpr(grad(f), 1.)[0])
