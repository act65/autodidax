"""Integrals of networks, and their gradients: with the Chebyshev interpreter, and with fixed or adaptive quadrature."""
import functools
import json
import pathlib

import numpy as np

from autodidax.core.primitives import reduce_sum
from autodidax.interpreters.chebyshev import Unresolved
from autodidax.tools.chebyshev import chebyshev
from autodidax.tools.vjp import grad
from autodidax.tools.vmap import vmap

RESULTS = pathlib.Path(__file__).parent / "results"
DOMAIN = (-4., 4.)

@functools.lru_cache(maxsize=400)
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

def clenshaw_curtis(f, domain=DOMAIN):
    """The integral of the finished function f (many xs in, one row for each out), with as many points as that takes.

    It stops by the same rule as the interpreter, and gives up at the same number of points. But it looks only at the
    output of the program, and not at the steps in between."""
    a, b = domain
    at = lambda t: (a + b) / 2 + t * (b - a) / 2
    others = np.array([-0.913, -0.377, 0.119, 0.541, 0.873])
    n = 16
    while n <= 4096:
        with np.errstate(all="ignore"):
            ys = f(at(np.cos(np.pi * np.arange(n + 1) / n)))
            c = np.fft.rfft(np.concatenate([ys, ys[-2:0:-1]]), axis=0).real / n
            c[[0, -1]] /= 2
            size = np.max(np.abs(c))
            if np.isfinite(size) and np.all(np.abs(c[-(n // 4):]) <= 1e-12 * size):
                if np.all(np.abs(np.polynomial.chebyshev.chebval(others, c).T - f(at(others))) <= 1e-10 * size):
                    k = np.arange(0, n + 1, 2)
                    return (b - a) / 2 * np.tensordot(2 / (1. - k ** 2), c[::2], 1), n
        n *= 2
    raise Unresolved("4097 points are not enough")

def by_adaptive(g, p, domain=DOMAIN):
    """the same, with a rule that adds points until the integrand is resolved"""
    I, n = clenshaw_curtis(vmap(lambda x: g(p, x)), domain)
    def pull(ct):
        slope = vmap(lambda x: grad(lambda q: reduce_sum(g(q, x) * ct))(p))
        return together(slope, p, domain)
    return I, pull, n

def together(slope, p, domain):
    names = sorted(p)
    def rows(xs):
        s = slope(xs)
        return np.concatenate([np.reshape(s[k], (len(xs), -1)) for k in names], 1)
    flat, _ = clenshaw_curtis(rows, domain)
    parts = np.split(flat, np.cumsum([np.size(p[k]) for k in names])[:-1])
    return {k: np.reshape(part, np.shape(p[k])) for k, part in zip(names, parts)}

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
