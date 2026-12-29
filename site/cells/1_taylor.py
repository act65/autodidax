# Fibonacci, from a Taylor series
# The generating function of the Fibonacci numbers is 1 / (1 - x - x²).
from autodidax.tools.taylor import taylor

fibonacci = lambda x: 1. / (1. - x - x * x)
print([round(float(c)) for c in taylor(fibonacci, 12)(0.)])
