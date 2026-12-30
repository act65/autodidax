"""
How good is the integral of exp(network(x)), and how many points does it take?

For random networks with one hidden layer, and weights of a growing scale. The reference is Gauss
quadrature with 6000 points (for relu: 400 points between each pair of kinks).

    python -m experiments.integrals.accuracy ACTIVATION ...
    python -m experiments.integrals.adaptive ACTIVATION ...     (the same networks, with an adaptive rule)
"""
import sys
import time

import numpy as np

from autodidax.core.primitives import exp, minimum, reduce_sum, sin
from autodidax.interpreters.chebyshev import Unresolved
from experiments.integrals.common import DOMAIN, by_points, by_series, finished, gauss, save

ACTIVATIONS = {
    "sin": sin,
    "tanh": lambda z: 1. - 2. / (1. + exp(2. * z)),
    "relu": lambda z: -minimum(-z, 0.)}
SCALES = [0.5, 1., 2., 4., 8., 16.]
H = 16

def network(name, scale, seed):
    act, rng = ACTIVATIONS[name], np.random.default_rng([seed, 1])
    p = {"w": rng.normal(size=H) * scale, "b": rng.uniform(-np.pi, np.pi, H), "v": rng.normal(size=H) / 2}
    g = lambda q, x: exp(reduce_sum(q["v"] * act(q["w"] * x + q["b"])))
    g.relu = name == "relu"
    return g, p

def reference(g, p):
    a, b = DOMAIN
    cuts = np.unique([a, b, *(k for k in -p["b"] / p["w"] if a < k < b)])
    if g.relu: parts = [gauss(400, cut) for cut in zip(cuts, cuts[1:])]
    else: parts = [gauss(6000)]
    xs, ws = (np.concatenate(z) for z in zip(*parts))
    return by_points(g, p, xs, ws)

def best_of(f, n=5):
    times = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times)

def main(names):
    file = f"accuracy_{names[0]}"
    done = {(r["activation"], r["scale"], r["seed"]) for r in finished(file)}
    for name in names:
        for scale in SCALES:
            for seed in range(10):
                if (name, scale, seed) in done: continue
                g, p = network(name, scale, seed)
                Z, pull, _ = reference(g, p)
                dZ = pull(1.)
                flat = lambda d: np.concatenate([d[k] for k in sorted(d)])
                def errors(out):
                    z, pull, _ = out
                    return {"value": abs(z / Z - 1), "gradient": float(np.linalg.norm(flat(pull(1.)) - flat(dZ)) / np.linalg.norm(flat(dZ)))}
                row = {"activation": name, "scale": scale, "seed": seed, "Z": Z}
                with np.errstate(all="ignore"):
                    try:
                        out = by_series(g, p)
                        row.update(degree=out[2], series=errors(out))
                        xs, ws = gauss(out[2] + 1)
                        row["gauss_same_points"] = errors(by_points(g, p, xs, ws))
                        row["seconds"] = {"series": best_of(lambda: by_series(g, p)[1](1.)), "gauss": best_of(lambda: by_points(g, p, xs, ws)[1](1.))}
                    except (Unresolved, ZeroDivisionError, FloatingPointError) as e:
                        row["unresolved"] = str(e)
                    for n in (16, 32, 64, 128, 256): row[f"gauss_{n}"] = errors(by_points(g, p, *gauss(n)))
                    # the fewest points for 12 digits
                    row["gauss_needs"] = next((n for n in range(4, 1500, 4 if scale < 4 else 16)
                                               if abs(by_points(g, p, *gauss(n))[0] / Z - 1) < 1e-12), None)
                    xs = np.random.default_rng([seed, 2]).uniform(*DOMAIN, 256)
                    row["monte_carlo_256"] = errors(by_points(g, p, xs, np.full(256, 8 / 256)))
                save(file, row)

if __name__ == "__main__": main(sys.argv[1:])
