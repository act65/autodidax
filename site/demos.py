"""
The python side of the interactive parts of the site. Runs in the browser (in Pyodide), and in
autodidax/tests/test_site.py. Functions take and return things that can be JSON.
"""
import numpy as np

import autodidax.utils
from autodidax.core.primitives import cos, exp, log, minimum, sin, transpose, where
from autodidax.interpreters.ito import ito_diff
from autodidax.tools.analysis import degree, flops
from autodidax.tools.error import err
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.tools.lowrank import lowrank
from autodidax.tools.semiring import (
    BOOLEAN, MAX_TIMES, MIN_PLUS, POLYNOMIALS, REAL, SOFTMIN, semiring, variables)
from autodidax.tools.taylor import taylor
from autodidax.tools.variance import var
from autodidax.tools.vjp import grad
from autodidax.tools.vmap import vmap

# --- one program

def paths(W, start, end, n):
    x = end
    for _ in range(n):
        x = W @ x + end
    return start @ x

# --- in many algebras

def graph(n, edges, start, end, algebra, temperature=1.):
    """edges: a list of {from, to, length, chance, name}"""
    R, element, dtype = {
        'count': (REAL, lambda e: 1., float),
        'shortest': (MIN_PLUS, lambda e: e['length'], float),
        'soft': (SOFTMIN(temperature), lambda e: e['length'], float),
        'likely': (MAX_TIMES, lambda e: e['chance'], float),
        'exists': (BOOLEAN, lambda e: True, bool),
        'list': (POLYNOMIALS, lambda e: variables(e['name'])[()], object),
    }[algebra]

    def array(shape):
        out = np.empty(shape, dtype)
        out[...] = R.zero
        return out
    W, a, b = array((n, n)), array(n), array(n)
    a[start] = b[end] = np.asarray(R.one)[()]
    for e in edges: W[e['from'], e['to']] = element(e)

    f = lambda W: paths(W, a, b, n - 1)
    answer = np.asarray(semiring(f, R)(W))[()]

    if algebra == 'list':
        terms = [[name for name, _ in monomial] for monomial in answer.terms]
        used = {name for names in terms for name in names}
        return {'answer': repr(answer), 'n_paths': len(terms), 'usage': [float(e['name'] in used) for e in edges]}
    if algebra == 'exists':
        return {'answer': bool(answer), 'usage': None}
    if answer == R.zero:  # no path
        return {'answer': None, 'usage': [0.] * len(edges)}
    g = grad(semiring(f, R))(W)
    if algebra in ('count', 'likely'):
        # relative change of the answer per relative change of the edge
        g = g * np.where(W == R.zero, 0., W) / answer
    return {'answer': float(answer), 'usage': [float(g[e['from'], e['to']]) for e in edges]}

# --- one function of one variable

NAMES = {'sin': sin, 'cos': cos, 'exp': exp, 'log': log, 'min': minimum, 'where': where, 'pi': np.pi}

def finite(x): return [float(v) if np.isfinite(v) else None for v in np.ravel(x)]
def number(x): return f"{float(x):.6g}"

def function(expression, x, order, lo=-6., hi=6., n=241):
    code = compile(expression.strip(), '<f(x)>', 'eval')
    f = lambda x: eval(code, {'__builtins__': {}}, {**NAMES, 'x': x})
    x, xs = float(x), np.linspace(lo, hi, n)
    with np.errstate(all='ignore'):
        coeffs = np.array([float(c) for c in taylor(f, order)(x)])
        polynomial = sum(c * (xs - x) ** k for k, c in enumerate(coeffs))
        y, (lower, upper) = err(f)(x)
        _, variance = var(f)(x, 0.01)
        ito = ito_diff(f, (x,), (0., 1.))
        ys = vmap(f)(xs)
        # 1 / x is not the gradient of log(x) for x < 0, where there is no log(x)
        dys = np.where(np.isfinite(ys), vmap(grad(f))(xs), np.nan)
        rows = [
            ['evaluate', 'f(x)', number(f(x))],
            ['grad', "f′(x)", number(grad(f)(x))],
            ['grad, twice', "f″(x)", number(grad(grad(f))(x))],
            ['err', 'digits you can trust', f"{number(y)} ± {(float(upper) - float(lower)) / 2:.1e}"],
            ['var', 'if x is off by 0.1, f(x) is off by', number(np.sqrt(variance))],
            ['ito_diff', 'if x is Brownian motion, f(x) drifts by', f"{number(ito.drift)} dt"],
            ['degree', 'as a polynomial, f is', str(degree(f)(x))],
            ['flops', 'operations, and with the gradient', f"{flops(f)(x)}, {flops(grad(f))(x)}"],
        ]
        return {'xs': finite(xs), 'f': finite(ys), 'df': finite(dys),
                'taylor': finite(polynomial), 'y': finite(f(x))[0], 'rows': rows,
                'coeffs': finite(coeffs), 'jaxpr': repr(make_jaxpr(f, x)[0])}

# --- low rank

def picture(n=40):
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    ring = np.exp(-((np.hypot(x, y) - 0.6) / 0.14) ** 2)
    bar = np.exp(-((x - y) / 0.18) ** 2) * np.exp(-((x + y) / 0.7) ** 2)
    return ring - 0.8 * bar

PROGRAMS = {
    'A': lambda A: A,
    'A @ A.T': lambda A: A @ transpose(A) / 10.,
    'sin(3 * A)': lambda A: sin(3. * A),
}

def lowrank_picture(program, rank):
    A, f = picture(), PROGRAMS[program]
    exact, out = f(A), lowrank(f, rank)(A)
    return {'n': len(A), 'exact': finite(exact), 'approx': finite(out.value), 'difference': finite(exact - out.value),
            'error': float(np.linalg.norm(exact - out.value)), 'bound': out.error, 'norm': float(np.linalg.norm(exact))}

def lowrank_errors(program, max_rank=16):
    A, f = picture(), PROGRAMS[program]
    exact, outs = f(A), [lowrank(f, k)(A) for k in range(1, max_rank + 1)]
    return {'rank': list(range(1, max_rank + 1)), 'bound': [out.error for out in outs],
            'error': [float(np.linalg.norm(exact - out.value)) for out in outs]}
