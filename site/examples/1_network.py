# Neural network | taylor value gradient lowrank rounding uncertainty ito cost program chebyshev exact precision affine incremental
import numpy as np
from autodidax.core.primitives import sin

rng = np.random.default_rng(1)
W1, W3 = rng.normal(size=16), rng.normal(size=16) / 3
b1, b2 = 2 * rng.normal(size=16), rng.normal(size=16)
# almost of rank 3, as trained weights often are
U, V = rng.normal(size=(2, 16, 3))
W2 = U @ V.T / 5 + rng.normal(size=(16, 16)) / 200

def f(x):
    h = sin(W1 * x + b1)
    h = sin(W2 @ h + b2)
    return W3 @ h

x = 0.5
