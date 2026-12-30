# Picture | lowrank value rounding uncertainty cost program precision affine symmetry incremental exact
import numpy as np
from autodidax.core.primitives import sin

y, x = np.mgrid[-1:1:40j, -1:1:40j]
ring = np.exp(-((np.hypot(x, y) - 0.6) / 0.14) ** 2)
bar = np.exp(-((x - y) / 0.18)**2 - ((x + y) / 0.7)**2)
A = ring - 0.8 * bar

def f(A):
    return sin(3 * A)
