# Loss of a classifier | convexity value gradient taylor chebyshev exact precision affine uncertainty ito cost program rounding
import numpy as np
from autodidax.core.primitives import exp, log, reduce_sum

data = np.array([-2.1, -0.9, 0.4, 1.3, 2.8])
label = np.array([-1, -1, 1, -1, 1])

# how badly does the sign of w * data predict the label?
def f(w):
    margin = label * (w * data)
    loss = reduce_sum(log(1 + exp(-margin)))
    return loss + 0.1 * w**2

w = 2.0
