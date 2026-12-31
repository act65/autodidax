# Spreadsheet | incremental value convexity affine precision exact uncertainty cost program rounding symmetry lowrank secret
import numpy as np
from autodidax.core.primitives import minimum, reduce_sum

rng = np.random.default_rng(3)
prices = np.array([2.5, 4.0, 1.2, 8.0, 3.0, 5.5])

# what each customer pays for a year, by month.
# nobody pays more than 60 per month
def f(amounts):
    costs = amounts * prices
    month = minimum(reduce_sum(costs, 2), 60)
    return reduce_sum(month, 1) * 1.21

amounts = rng.integers(0, 5, size=(10, 12, 6))
