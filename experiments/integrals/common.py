"""Integrals of networks, and their gradients: with the Chebyshev interpreter, and with fixed quadrature."""
import json
import pathlib

import numpy as np

from autodidax.core.primitives import reduce_sum
from autodidax.tools.chebyshev import chebyshev
from autodidax.tools.vjp import grad
from autodidax.tools.vmap import vmap

RESULTS = pathlib.Path(__file__).parent / "results"
DOMAIN = (-4., 4.)

def gauss(n, domain=DOMAIN):
    """points and weights"""
    a, b = domain
    x, w = np.polynomial.legendre.leggauss(n)
    return (a + b) / 2 + x * (b - a) / 2, w * (b - a) / 2

def by_series(g, p, domain=DOMAIN):
    """I = the integral of g(p, x) over x, and a function that pulls a gradient for I back to p"""
    series = chebyshev(lambda x: g(p, x), domain)
    def pull(ct):
        # the gradient of an integral is the integral of the gradient
        slopes = chebyshev(lambda x: grad(lambda q: reduce_sum(g(q, x) * ct))(p), domain)
        return {k: s.integral() for k, s in slopes.items()}
    return series.integral(), pull, series.degree

def by_points(g, p, xs, ws):
    """the same, as a weighted sum over fixed points"""
    ys = vmap(lambda x: g(p, x))(xs)
    def pull(ct):
        slopes = vmap(lambda x: grad(lambda q: reduce_sum(g(q, x) * ct))(p))(xs)
        return {k: np.tensordot(ws, s, 1) for k, s in slopes.items()}
    return np.tensordot(ws, ys, 1), pull, len(xs) - 1

class Adam:
    def __init__(self, p, lr):
        self.lr, self.i = lr, 0
        self.m, self.s = ({k: np.zeros_like(v) for k, v in p.items()} for _ in range(2))

    def step(self, p, g):
        self.i += 1
        out = {}
        for k in p:
            self.m[k] = .9 * self.m[k] + .1 * g[k]
            self.s[k] = .99 * self.s[k] + .01 * g[k] ** 2
            out[k] = p[k] - self.lr * self.m[k] / (1 - .9 ** self.i) / (np.sqrt(self.s[k] / (1 - .99 ** self.i)) + 1e-8)
        return out

def finished(name):
    path = RESULTS / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

def save(name, row):
    with open(RESULTS / f"{name}.jsonl", "a") as f: f.write(json.dumps(row, default=float) + "\n")
