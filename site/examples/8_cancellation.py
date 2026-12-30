# Cancellation | precision exact rounding value gradient symmetry cost program taylor chebyshev ito uncertainty
from autodidax.core.primitives import cos

# close to 0.5 for small x. But 1 - cos(x) is then the
# difference of two numbers that are almost the same
def f(x):
    return (1 - cos(x)) / x**2

x = 0.05
