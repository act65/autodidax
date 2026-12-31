"""
A density of 4 variables: p(x) = sum_r w_r prod_d exp(h_rd(x_d)) / Z_rd. Its integral over all four is
made of integrals over one. h_rd is a network with a hidden layer that all of them share.

    python -m experiments.integrals.products SEED ...
"""
import sys
import time

import numpy as np

from autodidax.core.primitives import exp, log, reduce_sum, sin, transpose
from autodidax.tools.vjp import vjp
from experiments.integrals.common import DOMAIN, Adam, by_points, by_series, finished, gauss, save

D, H, STEPS, LR, NOISE = 4, 32, 800, 0.02, 0.4

def sample(rng, n):
    x = [rng.normal(0, 0.8, n)]
    for _ in range(D - 1): x.append(1.5 * np.sin(2 * x[-1]) + NOISE * rng.normal(size=n))
    x = np.stack(x, 1)
    return x[np.all(np.abs(x) < 4, 1)]

def normal(x, m, s): return -((x - m) / s) ** 2 / 2 - np.log(s) - np.log(2 * np.pi) / 2
def log_truth(x): return normal(x[:, 0], 0, 0.8) + sum(normal(x[:, i + 1], 1.5 * np.sin(2 * x[:, i]), NOISE) for i in range(D - 1))

def g(p, x): return exp(reduce_sum(p["v"] * sin(x * p["w"] + p["b"]), -1))  # (D, R)

def terms(p, logZ, X):
    """log of each term of the sum: (n, R)"""
    features = sin(X.T[:, :, None] * p["w"] + p["b"])                       # (D, n, H)
    h = features @ transpose(p["v"], (0, 2, 1))                             # (D, n, R)
    return reduce_sum(h, 0) - reduce_sum(logZ, 0) + p["u"] - log(reduce_sum(exp(p["u"])))

def log_density(p, Z, X):
    t = terms(p, np.log(Z), X)
    top = t.max(1, keepdims=True)
    return np.log(np.exp(t - top).sum(1)) + top[:, 0]

def train(R, seed):
    data_rng = np.random.default_rng([seed, 0])
    data, new = sample(data_rng, 2000), sample(data_rng, 20000)
    rng = np.random.default_rng([seed, 1])
    p = {"w": rng.normal(size=H) * 1.5, "b": rng.uniform(-np.pi, np.pi, H), "v": rng.normal(size=(D, R, H)) * .3, "u": np.zeros(R)}
    adam, history, seconds = Adam(p, LR), [], 0.
    for i in range(STEPS + 1):
        t = time.perf_counter()
        Z, pull, degree = by_series(g, p)
        if i % 100 == 0: history.append({"step": i, "degree": degree, "train": float(-np.mean(log_density(p, Z, data))), "test": float(-np.mean(log_density(p, Z, new)))})
        if i == STEPS: break
        top = terms(p, np.log(Z), data).max(1, keepdims=True)
        def loss(q, Z): return reduce_sum(log(reduce_sum(exp(terms(q, log(Z), data) - top), 1))) * (-1 / len(data))
        _, back = vjp(loss, p, Z)
        direct, dZ = back(np.ones(()))
        through = pull(dZ)
        p = adam.step(p, {k: direct[k] + through[k] for k in p})
        seconds += time.perf_counter() - t
    # Does it integrate to 1? First on a grid of 40^4 points, with every term multiplied out
    xs, ws = gauss(40)
    grid = np.stack(np.meshgrid(*[xs] * D, indexing="ij"), -1).reshape(-1, D)
    weights = np.multiply.outer(np.multiply.outer(ws, ws), np.multiply.outer(ws, ws)).ravel()
    total = sum(float(np.exp(log_density(p, Z, grid[k:k + 50000])) @ weights[k:k + 50000]) for k in range(0, len(grid), 50000))
    # Then factor by factor. With 40 points this has to repeat the answer of the grid, errors included. With 2000 it is precise
    share = np.exp(p["u"]) / np.exp(p["u"]).sum()
    def factors(n): return by_points(g, p, *gauss(n))[0]
    def by_factors(n): return float(share @ np.prod(factors(n) / Z, 0))
    return {"R": R, "seed": seed, "seconds": seconds, "history": history, "total_grid_40": total, "total_factors_40": by_factors(40),
            "total_factors_2000": by_factors(2000), "worst_factor": float(np.max(np.abs(Z / factors(2000) - 1))), "best_possible": float(-np.mean(log_truth(new)))}

def main(seeds):
    name = f"products_{seeds[0]}"
    done = {(r["R"], r["seed"]) for r in finished(name)}
    for seed in seeds:
        for R in (1, 4, 16, 32):
            if (R, seed) not in done: save(name, train(R, seed))

if __name__ == "__main__": main(list(map(int, sys.argv[1:])))
