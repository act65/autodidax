# Salaries | secret value incremental convexity cost program affine rounding precision exact uncertainty symmetry gradient
import numpy as np
from autodidax.core.primitives import reduce_min, reduce_sum

# How far is the highest salary above the average?
# These people want to know, but nobody wants to tell
def f(salaries):
    highest = -reduce_min(-salaries)
    return highest - reduce_sum(salaries) / 8

salaries = np.array([41.5, 38, 52, 47, 120, 39.5, 61, 44])
