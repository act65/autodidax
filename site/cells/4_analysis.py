# Questions about a program, without running it
# Reverse mode costs about twice the function, for any number of inputs. Forward mode does not.
import numpy as np
from autodidax.core.primitives import reduce_sum, sin
from autodidax.tools.analysis import degree, flops
from autodidax.tools.jvp import jacfwd
from autodidax.tools.vjp import grad

x, A = np.ones(50), np.ones((50, 50))
f = lambda x: reduce_sum(sin(A @ x) ** 2)
print("function", flops(f)(x))
print("reverse ", flops(grad(f))(x))
print("forward ", flops(jacfwd(f))(x))

print("A x          is", degree(lambda x: A @ x)(x))
print("x A x + x    is", degree(lambda x: x @ (A @ x) + x)(x))
print("sin(x)       is", degree(sin)(x))
