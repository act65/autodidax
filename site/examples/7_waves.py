# Waves | chebyshev value gradient taylor exact rounding precision affine uncertainty ito cost program
from autodidax.core.primitives import sin, exp

def f(x):
    return sin(x**2) * exp(-x / 4)

x = 2.0
