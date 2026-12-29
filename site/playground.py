"""
The python side of the site: run a program, and apply an interpreter to it. Runs in the
browser (in Pyodide), and in autodidax/tests/test_site.py.

A program defines a function f, and a variable for each parameter of f, with the same name.
"""
import contextlib
import inspect
import io
import traceback

import numpy as np

import autodidax.utils
from autodidax.interpreters.ito import ito_diff
from autodidax.tools.analysis import degree, flops_by_primitive
from autodidax.tools.error import err
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.tools.lowrank import lowrank
from autodidax.tools.semiring import (
    BOOLEAN, MAX_TIMES, MIN_PLUS, POLYNOMIALS, REAL, SOFTMIN, same_polynomial, semiring, variables)
from autodidax.tools.taylor import taylor
from autodidax.tools.units import Quantity, UnitError, m, units
from autodidax.tools.variance import var
from autodidax.tools.vjp import grad, vjp
from autodidax.tools.vmap import vmap
from autodidax.utils.tree import tree_flatten

class Unsuitable(Exception):
    """This interpreter has nothing to say about this program, and here is why."""

class Program:
    def __init__(self, code, of_gradient=False):
        self.scope = {"__name__": "__main__"}
        exec(compile(code, "<program>", "exec"), self.scope)
        f = self.scope.get("f")
        if not callable(f): raise Unsuitable("The program needs to define a function f.")
        self.names = list(inspect.signature(f).parameters)
        missing = [name for name in self.names if name not in self.scope]
        if missing or not self.names:
            raise Unsuitable(f"f needs example inputs. Define {', '.join(missing) or 'a parameter'}, for example {(missing or ['x'])[0]} = 1.0")
        # numbers are floats, so that x = 1 can be differentiated
        self.args = tuple(self.number(self.scope[name]) for name in self.names)
        self.f, self.label = (grad(f), "grad(f)") if of_gradient else (f, "f")

    @staticmethod
    def number(x):
        return np.asarray(x, float) if np.issubdtype(np.asarray(x).dtype, np.integer) else np.asarray(x)

    @property
    def inputs(self): return ", ".join(self.names)

    def evaluate(self):
        out = self.f(*self.args)
        if tree_flatten(out)[0] != [out] if not isinstance(out, np.ndarray) else False:
            raise Unsuitable("Return one number or array from f, for this page.")
        return np.asarray(out)

    @property
    def one_number(self): return len(self.args) == 1 and self.args[0].shape == ()

    def axis(self, n):
        x = float(self.args[0])
        width = 6. if abs(x) <= 6 else 1.25 * abs(x)
        return np.linspace(-width, width, n)

    def curve(self, f=None, n=81):
        return np.broadcast_to(vmap(f or self.f)(self.axis(n)), (n,))

    @property
    def is_graph(self):
        n = len(self.scope.get("places", ()))
        return n > 1 and len(self.args) == 1 and self.args[0].shape == (n, n)

# --- describe results

def finite(x): return [float(v) if np.isfinite(v) else None for v in np.ravel(np.asarray(x, float))]
def number(x): return f"{float(x):.6g}"

def describe(x):
    x = np.asarray(x)
    if x.shape == (): return str(x) if x.dtype in (bool, object) else number(x)
    if x.ndim == 1 and x.size <= 6: return "[" + ", ".join(map(describe, x)) + "]"
    return "an array of shape " + " × ".join(map(str, x.shape))

def picture(name, x):
    x = np.asarray(x)
    x = x.reshape(1, -1) if x.ndim < 2 else x.reshape(len(x), -1)
    return {"name": name, "shape": list(x.shape), "values": finite(x)}

def pictures(**arrays):
    return [picture(name, x) for name, x in arrays.items() if np.ndim(x) and np.size(x) > 6]

def line(name, ys, slot, fit=True):
    """`fit`: the vertical axis makes sure that this line can be seen"""
    return {"name": name, "ys": finite(ys), "slot": slot, "fit": fit}

def plot(P, xs, *lines, y=None, **kwargs):
    marker = None if y is None else {"x": float(P.args[0]), "y": finite(y)[0]}
    return {"xs": finite(xs), "xLabel": P.names[0], "lines": list(lines), "marker": marker, **kwargs}

# --- interpreters: (program, options) -> a dictionary, that main.js knows how to show

def value(P, o):
    y = P.evaluate()
    out = {"call": f"{P.label}({P.inputs})", "answer": describe(y), "pictures": pictures(output=y),
           "note": "The usual meaning: every operation is computed with numpy."}
    if P.one_number and y.shape == ():
        out["plots"] = [plot(P, P.axis(241), line(P.label, P.curve(n=241), 1), y=y)]
    return out

def program(P, o):
    return {"call": f"make_jaxpr({P.label}, {P.inputs})", "code": repr(make_jaxpr(P.f, *P.args)[0]),
            "answer": f"{P.label} in primitive operations",
            "note": "This interpreter computes nothing. It writes down what the program does, which is what a compiler needs."}

def gradient(P, o):
    y = P.evaluate()
    if y.shape != (): raise Unsuitable(f"The gradient needs a function that returns one number. This returns {describe(y)}.")
    _, pull = vjp(P.f, *P.args)
    gs = pull(np.ones(()))
    out = {"call": f"grad({P.label})({P.inputs})" if len(gs) == 1 else f"vjp({P.label}, {P.inputs})[1](1.0)",
           "answer": describe(gs[0]) if len(gs) == 1 else ", ".join(map(describe, gs)),
           "note": "How much the output changes, per change of each input. It walks through the program backwards, once, for any number of inputs."}
    if P.one_number:
        ys, dys = P.curve(n=241), P.curve(grad(P.f), n=241)
        # 1 / x is not the gradient of log(x) for x < 0, where there is no log(x)
        dys = np.where(np.isfinite(ys), dys, np.nan)
        out["plots"] = [plot(P, P.axis(241), line(P.label, ys, 1), line(f"grad({P.label})", dys, 2), y=y)]
    else:
        out["table"] = {"columns": ["Input", "Value", "Gradient"],
                        "rows": [[n, describe(x), describe(g)] for n, x, g in zip(P.names, P.args, gs)]}
        out["pictures"] = pictures(**{f"gradient of {n}": g for n, g in zip(P.names, gs)})
    return out

def taylor_series(P, o):
    y = P.evaluate()
    if not P.one_number or y.shape != (): raise Unsuitable("A Taylor series, for this page, needs one number in and one number out.")
    order, x, xs = int(o["order"]), float(P.args[0]), P.axis(241)
    coeffs = [float(c) for c in taylor(P.f, order)(P.args[0])]
    polynomial = sum(c * (xs - x) ** k for k, c in enumerate(coeffs))
    return {"call": f"taylor({P.label}, {order})({P.inputs})", "answer": "[" + ", ".join(number(c) for c in coeffs) + "]",
            "note": f"The coefficients of a polynomial that is like {P.label} close to {P.names[0]}. Each number in the program became a list of coefficients.",
            "plots": [plot(P, xs, line(P.label, P.curve(n=241), 1), line(f"polynomial of order {order}", polynomial, 2, fit=False), y=y)]}

def rounding(P, o):
    y, (lower, upper) = err(P.f)(*P.args)
    width = (np.asarray(upper, float) - np.asarray(lower, float)) / 2
    if not np.all(np.isfinite(width)): raise Unsuitable("There is no bound on the error here. Something is infinite or undefined.")
    out = {"call": f"err({P.label})({P.inputs})", "answer": f"{describe(y)} ± {np.max(width):.1e}",
           "note": "Computers round every number. This keeps a lower and an upper bound on the exact answer, all through the program.",
           "pictures": pictures(output=y, uncertainty=width)}
    if P.one_number and width.shape == ():
        xs = P.axis(81)
        def half_width(x):
            lower, upper = err(P.f)(x)[1]
            return (float(upper) - float(lower)) / 2
        out["plots"] = [plot(P, xs, line("rounding error, at most", [half_width(x) for x in xs], 1), log=True)]
    return out

def uncertainty(P, o):
    sd = float(o["noise"])
    g = lambda args: P.f(*args)
    variances = lambda args: tuple(np.full(np.shape(x), sd ** 2) for x in args)
    y, v = var(g)(P.args, variances(P.args))
    spread = np.sqrt(np.asarray(v, float))
    if not np.all(np.isfinite(spread)): raise Unsuitable("This is undefined here, because there are infinite numbers in the program.")
    out = {"call": f"var({P.label})({P.inputs}, {number(sd ** 2)})" if len(P.args) == 1 else f"var(lambda args: {P.label}(*args))(args, variances)",
           "answer": f"{describe(y)} ± {describe(spread)}" if spread.shape == () else f"{describe(y)}, ± {number(np.max(spread))} at most",
           "note": f"If every input is uncertain, with a standard deviation of {number(sd)}, this is how uncertain the output is. It assumes that the program is almost linear at that scale.",
           "pictures": pictures(output=y, uncertainty=spread)}
    if P.one_number and spread.shape == ():
        xs = P.axis(81)
        ys, vs = zip(*(var(P.f)(x, np.float64(sd ** 2)) for x in xs))
        ys, sds = np.array(ys, float), np.sqrt(np.array(vs, float))
        out["plots"] = [plot(P, xs, line(P.label, ys, 1), y=y, band={"name": "one standard deviation", "low": finite(ys - sds), "high": finite(ys + sds), "slot": 1})]
    return out

def random_walk(P, o):
    if not P.one_number: raise Unsuitable("For this page, the input that moves needs to be one number.")
    out = ito_diff(P.f, (P.args[0],), (0., 1.))
    drift, diffusion = (np.asarray(v, float) for v in (out.drift, out.diffusion))
    result = {"call": f"ito_diff({P.label}, ({P.inputs},), (0.0, 1.0))",
              "answer": f"{describe(drift)} dt + {describe(diffusion)} dW",
              "note": f"If {P.names[0]} moves at random (Brownian motion), then {P.label} moves at random too, but it also drifts: up where it curves up, and down where it curves down. This is Itô’s lemma."}
    if drift.shape == ():
        drifts = lambda x: ito_diff(P.f, (x,), (0., 1.)).drift
        result["plots"] = [plot(P, P.axis(81), line(P.label, P.curve(), 1), line("drift", P.curve(drifts), 2), y=out.val)]
    return result

def check_units(P, o):
    given = P.scope.get("units", {})
    if not isinstance(given, dict): raise Unsuitable('units needs to be a dictionary, for example units = {"x": m}')
    chosen = {name: given.get(name, m) for name in P.names}
    note = "Every number carries its unit. Adding metres to seconds is an error, and so is the sine of a metre."
    if not given:
        note += f' You did not say what the units are, so {P.inputs} is in metres. To change that, add: from autodidax.tools.units import m, kg, s and units = {{"{P.names[0]}": s}}'
    out = {"call": f"units({P.label})({', '.join(f'{n} * ({u})' for n, u in chosen.items())})", "note": note}
    try:
        y = units(P.f)(*(Quantity(x, u) for x, u in zip(P.args, chosen.values())))
        return {**out, "answer": f"{describe(y.value)} {y.unit}"}
    except UnitError as e:
        return {**out, "answer": f"The units don’t fit. {e}"}

def cost(P, o):
    counts = {P.label: flops_by_primitive(P.f)(*P.args)}
    if P.evaluate().shape == ():
        counts[f"grad({P.label})"] = flops_by_primitive(grad(lambda args: P.f(*args)))(P.args)
    totals = [sum(c.values()) for c in counts.values()]
    names = sorted({name for c in counts.values() for name, n in c.items() if n}, key=lambda n: -counts[P.label][n])
    answer = f"{totals[0]:,} operations"
    if len(totals) == 2 and totals[0]: answer += f", and {totals[1] / totals[0]:.1f} times that for the gradient"
    return {"call": f"flops({P.label})({P.inputs})", "answer": answer,
            "note": "Counted without running the program. Only the shapes of the inputs matter.",
            "table": {"columns": ["Operation", *counts], "rows": [
                *[[name, *(f"{c[name]:,}" for c in counts.values())] for name in names],
                ["total", *(f"{t:,}" for t in totals)]]}}

def polynomial_degree(P, o):
    d = tree_flatten(degree(P.f)(*P.args))[0]
    return {"call": f"degree({P.label})({P.inputs})", "answer": f"{P.label} is {str(d[0]).replace('polynomial of', 'a polynomial of')}",
            "note": f"As a polynomial in {P.inputs}. It adds degrees where the program multiplies, and takes the largest where it adds."}

def low_rank(P, o):
    rank, exact = int(o["rank"]), P.evaluate()
    out = lowrank(P.f, rank)(*P.args)
    result = {"call": f"lowrank({P.label}, {rank})({P.inputs})", "answer": describe(out.value),
              "note": "Every matrix is replaced by the best one of a low rank, which is cheaper to store and to multiply. The bound on the error is computed along the way, without the exact answer."}
    if not np.isfinite(out.error):
        return {**result, "answer": f"{describe(out.value)}, and there is no bound on the error"}
    norm = np.linalg.norm(np.ravel(exact)) or 1.
    errors, bounds = [], []
    for k in range(1, 33):
        approx = lowrank(P.f, k)(*P.args)
        errors.append(np.linalg.norm(np.ravel(exact - approx.value)))
        bounds.append(approx.error)
        if bounds[-1] < 1e-9 * norm: break
    if len(bounds) == 1:
        return {**result, "note": "There is no matrix of a higher rank in this program, so nothing changes."}
    error = float(np.linalg.norm(np.ravel(exact - out.value)))
    result["answer"] = f"Off by {error:.2g}, and certainly not by more than {out.error:.2g}"
    # without the last one if that is exact, because there is no 0 on a logarithmic axis
    keep = [i for i, b in enumerate(bounds) if b >= 1e-9 * norm]
    result["plots"] = []
    if P.one_number and exact.shape == ():
        xs = P.axis(61)
        outs = [lowrank(P.f, rank)(x) for x in xs]
        ys, es = np.array([float(a.value) for a in outs]), np.array([a.error for a in outs])
        result["plots"].append(plot(P, xs, line(P.label, P.curve(n=61), 1), line(f"with matrices of rank {rank}", ys, 2), y=exact,
                                    band={"name": "bound on the error", "low": finite(ys - es), "high": finite(ys + es), "slot": 2}))
    if len(keep) > 1:
        result["plots"].append({"xs": [i + 1 for i in keep], "xLabel": "rank", "log": True, "marker": None, "lines": [
            line("error", np.array(errors)[keep], 1), line("bound on the error", np.array(bounds)[keep], 2)]})
    result["pictures"] = pictures(exact=exact, **{f"rank {rank}": out.value, "difference": exact - out.value})
    return result

def letters(edges): return ["abcdefghijklmnopqrstuvwxyz"[i] if i < 26 else f"e{i}" for i in range(len(edges))]

ALGEBRAS = {
    "MIN_PLUS": (lambda o: MIN_PLUS, "+ means “take the smallest”, and × means “add”."),
    "SOFTMIN": (lambda o: SOFTMIN(o["temperature"]), "+ is a smooth version of “take the smallest”, and × means “add”. When it is cold, this is (min, +)."),
    "MAX_TIMES": (lambda o: MAX_TIMES, "+ means “take the largest”, and × is the usual one."),
    "REAL": (lambda o: REAL, "The usual + and ×."),
    "BOOLEAN": (lambda o: BOOLEAN, "+ means “or”, and × means “and”."),
    "POLYNOMIALS": (lambda o: POLYNOMIALS, "Every input is a variable, and the program adds and multiplies polynomials."),
}

def other_algebra(P, o):
    name = o["algebra"]
    make, note = ALGEBRAS[name]
    R = make(o)
    zero = np.asarray(R.zero)[()]
    label = f"SOFTMIN({R.name.split()[-1]})" if name == "SOFTMIN" else name
    out = {"call": f"semiring({P.label}, {label})({P.inputs})"}
    if P.is_graph: return {**out, **paths(P, name, R, zero, note)}

    if name == "POLYNOMIALS":
        named = lambda n, x: variables(np.array([n + "".join(map(str, i)) for i in np.ndindex(x.shape)]).reshape(x.shape))
        y = np.asarray(semiring(P.f, R)(*map(named, P.names, P.args)))
        if y.size > 6: raise Unsuitable("That is too many polynomials to show.")
        return {**out, "answer": repr(y[()]) if y.shape == () else "; ".join(map(repr, y.ravel())), "note": note + " So this multiplies out the brackets."}
    y = np.asarray(semiring(P.f, R)(*P.args))
    if y.dtype != bool and np.any(np.isnan(y)):
        return {**out, "answer": "Undefined", "note": note + " Subtraction, exp and sin don’t always mean something in there. Try the polynomial or the graph."}
    out.update(answer=describe(y), note=note, pictures=[] if y.dtype == bool else pictures(output=y))
    if P.one_number and y.shape == () and y.dtype != bool:
        out["plots"] = [plot(P, P.axis(241), line(f"{P.label} in {R.name}", P.curve(semiring(P.f, R), n=241), 1), y=y)]
    return out

def paths(P, name, R, zero, note):
    """from the first place to the last one"""
    W = P.args[0]
    n, there = len(W), np.isfinite(W)
    edges = [(int(i), int(j)) for i, j in zip(*np.nonzero(there))]
    if len(edges) > 60: raise Unsuitable("That is too many arrows to draw.")
    lengths = [float(W[e]) for e in edges]
    # what the arrows are, in this algebra
    if name == "POLYNOMIALS":
        names = np.full((n, n), "", object)
        for e, letter in zip(edges, letters(edges)): names[e] = letter
        elements, labels = variables(names), letters(edges)
    elif name in ("MIN_PLUS", "SOFTMIN"): elements, labels = W, [f"{l:.1f}" for l in lengths]
    elif name == "MAX_TIMES": elements, labels = np.exp(-W / 10), [f"{100 * np.exp(-l / 10):.0f}%" for l in lengths]
    elif name == "REAL": elements, labels = there.astype(float), ["1"] * len(edges)
    else: elements, labels = there, [""] * len(edges)

    use = None
    if name in ("BOOLEAN", "POLYNOMIALS"):
        out = np.asarray(semiring(P.f, R)(elements))
    else:
        out, pull = vjp(semiring(P.f, R), elements)
    if np.shape(out) != (n, n): raise Unsuitable("For a graph, f needs to return a matrix with an entry for each pair of places.")
    answer = np.asarray(out)[0, n - 1]
    if name not in ("BOOLEAN", "POLYNOMIALS"):
        one_hot = np.zeros((n, n))
        one_hot[0, n - 1] = 1.
        g = pull(one_hot)[0] if answer != zero else np.zeros((n, n))
        if name in ("REAL", "MAX_TIMES") and answer: g = g * elements / answer  # relative change
        use = [float(g[e]) for e in edges]

    text, extra = {
        "MIN_PLUS": lambda: (f"The shortest path has length {answer:.2f}", "The gradient of the length is 1 for the arrows on the shortest path and 0 for the others. So it is the path!"),
        "SOFTMIN": lambda: (f"The soft shortest length is {answer:.2f}", "The gradient is the probability that you use an arrow, if longer paths are less likely."),
        "MAX_TIMES": lambda: (f"The safest path works {100 * answer:.0f}% of the time", "Here an arrow works with probability exp(−length / 10), so a long one fails more often. All the arrows on a path need to work."),
        "REAL": lambda: ("1 path" if answer == 1 else f"{answer:.0f} paths", "Every arrow is a 1. The gradient gives the fraction of the paths that use an arrow."),
        "BOOLEAN": lambda: ("Yes, there is a path", "True and false have no gradient, so no arrow stands out."),
        "POLYNOMIALS": lambda: (repr(answer), "Each term is a path. Put numbers in, and you get the answers in all of the other algebras."),
    }[name]()
    if answer == zero: text = "There is no path"
    return {"answer": text, "note": f"{note} {extra}", "graph": {
        "places": [[float(v) for v in place] for place in P.scope["places"]],
        "arrows": [{"from": i, "to": j, "label": l, "length": d, "use": u}
                   for (i, j), l, d, u in zip(edges, labels, lengths, use or [None] * len(edges))]}}

def same(P, o):
    g = P.scope.get("g")
    if not callable(g): raise Unsuitable("Define a second function, g, to compare f with.")
    if len(inspect.signature(g).parameters) != len(P.args): raise Unsuitable("f and g need the same number of inputs.")
    yes = same_polynomial(P.f, g, seed=0)(*P.args)
    return {"call": f"same_polynomial({P.label}, g)({P.inputs})",
            "answer": f"Yes, {P.label} and g are the same polynomial" if yes else f"No, {P.label} and g are different",
            "note": "Runs both at a random point, with exact arithmetic modulo a prime. Different polynomials almost never agree there."}

INTERPRETERS = {
    "value": value, "gradient": gradient, "taylor": taylor_series, "lowrank": low_rank, "semiring": other_algebra,
    "rounding": rounding, "uncertainty": uncertainty, "ito": random_walk, "units": check_units,
    "cost": cost, "degree": polynomial_degree, "same": same, "program": program,
}

def explain(e):
    """e.g. NameError on line 3: name 'y' is not defined"""
    lines = [frame.lineno for frame in traceback.extract_tb(e.__traceback__) if frame.filename == "<program>"]
    line = e.lineno if isinstance(e, SyntaxError) else lines[-1] if lines else None
    message = e.msg if isinstance(e, SyntaxError) else str(e)
    return f"{type(e).__name__}{f' on line {line}' if line else ''}: {message}"

def interpret(code, interpreter, options, of_gradient=False):
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed), np.errstate(all="ignore"):
            result = INTERPRETERS[interpreter](Program(code, of_gradient), options)
    except Unsuitable as e:
        result = {"error": str(e)}
    except Exception as e:
        result = {"error": explain(e)}
    return {**result, "printed": printed.getvalue()[:2000]}
