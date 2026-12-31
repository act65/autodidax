# Neural network, 64 inputs | gradient incremental value lowrank exact rounding precision affine uncertainty cost program secret
import numpy as np
from autodidax.core.primitives import minimum

rng = np.random.default_rng(0)
W1 = rng.normal(size=(32, 64)) / 8
W2 = rng.normal(size=(16, 32)) / 4
W3, b1, b2 = (rng.normal(size=n) for n in (16, 32, 16))

def relu(x):
    return -minimum(-x, 0)

def f(x):
    h = relu(W1 @ x + b1)
    h = relu(W2 @ h + b2)
    return W3 @ h

x = rng.normal(size=64)
