"""
Learn a density p(x) = exp(network(x)) / Z on an interval, by maximum likelihood. Z is an integral,
and the only difference between the methods is how they compute it.

The target has a narrow peak. The score is the likelihood of new data, with a Z from Gauss
quadrature with 6000 points: not with the Z that the method itself believes in.

    python -m experiments.integrals.density SEED ...
"""
import sys
import time

import numpy as np

from autodidax.core.primitives import exp, reduce_sum, sin
from autodidax.interpreters.chebyshev import Unresolved
from autodidax.tools.vjp import grad
from experiments.integrals.common import DOMAIN, Adam, by_adaptive, by_points, by_series, finished, gauss, save

H, STEPS, LR = 32, 1000, 0.02
PARTS = [(0.4, -2., 0.45), (0.3, 0.5, 0.08), (0.3, 2., 0.4)]  # weight, mean, standard deviation

def sample(rng, n):
    which = rng.choice(len(PARTS), n, p=[w for w, _, _ in PARTS])
    _, means, sds = np.array(PARTS).T
    x = rng.normal(means[which], sds[which])
    return x[np.abs(x) < 4]

def truth(x): return sum(w * np.exp(-((x - m) / s) ** 2 / 2) / s / np.sqrt(2 * np.pi) for w, m, s in PARTS)

def net(p, x): return reduce_sum(p["v"] * sin(p["w"] * x + p["b"]))
def nets(p, xs): return sin(xs[:, None] * p["w"] + p["b"]) @ p["v"]
def g(p, x): return exp(net(p, x))

POINTS = {f"gauss_{n}": gauss(n) for n in (16, 32, 64, 128, 256)}

def integrate(method, p, rng):
    if method == "series": return by_series(g, p)
    if method == "adaptive": return by_adaptive(g, p)
    if method.startswith("monte_carlo"):
        n = int(method.split("_")[-1])
        return by_points(g, p, rng.uniform(*DOMAIN, n), np.full(n, 8 / n))
    return by_points(g, p, *POINTS[method])

METHODS = ["series", *POINTS, "monte_carlo_64", "monte_carlo_256", "adaptive"]

def train(method, seed):
    data_rng = np.random.default_rng([seed, 0])
    data, new = sample(data_rng, 1000), sample(data_rng, 20000)
    rng = np.random.default_rng([seed, 1])
    p = {"w": rng.normal(size=H) * 3, "b": rng.uniform(-np.pi, np.pi, H), "v": rng.normal(size=H) * .1}
    adam, noise, many = Adam(p, LR), np.random.default_rng([seed, 2]), gauss(6000)
    seconds, history = 0., []
    for i in range(STEPS + 1):
        t = time.perf_counter()
        Z, pull, degree = integrate(method, p, noise)
        if i % 50 == 0:
            true_Z = by_points(g, p, *many)[0]
            history.append({"step": i, "degree": degree, "believed": float(np.log(Z) - np.mean(nets(p, data))),
                            "train": float(np.log(true_Z) - np.mean(nets(p, data))),
                            "test": float(np.log(true_Z) - np.mean(nets(p, new))), "error_Z": float(abs(Z / true_Z - 1))})
        if i == STEPS: break
        G = pull(1. / Z)
        D = grad(lambda q: reduce_sum(nets(q, data)) * (1 / len(data)))(p)
        p = adam.step(p, {k: G[k] - D[k] for k in p})
        seconds += time.perf_counter() - t
    xs = np.linspace(*DOMAIN, 401)
    return {"method": method, "seed": seed, "seconds": seconds, "history": history, "best_possible": float(-np.mean(np.log(truth(new)))),
            "xs": xs.tolist(), "density": (np.exp(nets(p, xs)) / by_points(g, p, *many)[0]).tolist()}

def main(seeds):
    name = f"density_{seeds[0]}"
    done = {(r["method"], r["seed"]) for r in finished(name)}
    for seed in seeds:
        for method in METHODS:
            if (method, seed) in done: continue
            try: save(name, train(method, seed))
            except Unresolved as e: save(name, {"method": method, "seed": seed, "unresolved": str(e)})

if __name__ == "__main__": main(list(map(int, sys.argv[1:])))
