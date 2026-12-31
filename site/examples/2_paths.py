# Paths in a graph | semiring cost program incremental degree
import numpy as np

places = [(0, 2), (2.7, 4.6), (2.5, 0), (5.2, 2.2),
          (7.7, 4.7), (7.8, 0), (10.2, 2)]
arrows = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (2, 5),
          (3, 4), (3, 5), (4, 6), (5, 6), (3, 6)]

# the length of each arrow, or infinity if there is none
W = np.full((7, 7), np.inf)
for i, j in arrows:
    W[i, j] = np.hypot(*np.subtract(places[i], places[j]))

def f(W):
    total = W
    for _ in range(5):
        total = W @ total + W
    return total
