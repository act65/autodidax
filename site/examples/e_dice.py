# Dice | dice value cost program incremental convexity symmetry exact rounding precision affine uncertainty secret gradient
from autodidax.core.primitives import reduce_min, reduce_sum
from autodidax.tools.dice import roll

# Roll four dice, and forget about the lowest one
def f(x):
    return reduce_sum(x) - reduce_min(x)

# Also try coin(0.5), or Distribution({1: 3, 6: 1})
x = roll(4, 6)
