# Are two programs the same polynomial?
# Evaluate both at a random point, in exact arithmetic modulo a prime. No symbolic algebra needed.
from autodidax.tools.semiring import same_polynomial

# a product of two sums of two squares is a sum of two squares
f = lambda a, b, c, d: (a**2 + b**2) * (c**2 + d**2)
g = lambda a, b, c, d: (a*c - b*d)**2 + (a*d + b*c)**2
h = lambda a, b, c, d: (a*c + b*d)**2 + (a*d + b*c)**2

print("f = g?", same_polynomial(f, g)(1., 1., 1., 1.))
print("f = h?", same_polynomial(f, h)(1., 1., 1., 1.))
