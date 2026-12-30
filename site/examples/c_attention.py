# Attention | symmetry value precision exact affine cost program rounding uncertainty incremental
import numpy as np
from autodidax.core.primitives import (
    exp, expand_dims, reduce_sum, transpose)

rng = np.random.default_rng(0)
Q, K = rng.normal(size=(2, 6, 4)) / 2

# each row of X is a word
def f(X):
    scores = exp((X @ Q) @ transpose(X @ K))
    total = expand_dims(reduce_sum(scores, 1), (1,))
    return (scores / total) @ X

X = rng.normal(size=(8, 6))
