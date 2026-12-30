"""
The python side of the site: run a program, and apply an interpreter to it. Runs in the
browser (in Pyodide), and in autodidax/tests/test_site.py.

A program defines a function f, and a variable for each parameter of f, with the same name.
"""
import contextlib
import inspect
import io
import re
import traceback

import numpy as np

import autodidax.utils
from autodidax.core.primitives import bind
from autodidax.interpreters.flops import count_flops
from autodidax.interpreters.ito import ito_diff
from autodidax.tools.affine import affine
from autodidax.tools.analysis import convexity, degree, flops_by_primitive, symmetry
from autodidax.tools.chebyshev import Unresolved, chebyshev
from autodidax.tools.dice import Distribution, distribution
from autodidax.tools.error import err
from autodidax.tools.exact import Undecided, exact
from autodidax.tools.incremental import incremental
from autodidax.tools.jaxprog import make_jaxpr
from autodidax.tools.lowrank import lowrank
from autodidax.tools.precision import (
    BFLOAT16, FLOAT8, FLOAT8_E4M3, FLOAT16, FLOAT32, blame, low_precision)
from autodidax.tools.secret import secret
from autodidax.tools.semiring import (
    BOOLEAN, INTEGERS_MOD, MAX_TIMES, MIN_PLUS, POLYNOMIALS, REAL, SOFTMIN, same_polynomial, semiring, variables)
from autodidax.tools.taylor import taylor
from autodidax.tools.units import Quantity, UnitError, m, units
from autodidax.tools.variance import var
from autodidax.tools.vjp import grad, vjp
from autodidax.tools.vmap import vmap
from autodidax.utils.prog import Jaxpr, Lit, eval_jaxpr
from autodidax.utils.tree import tree_flatten

class Unsuitable(Exception):
    """This interpreter has nothing to say about this program, and here is why."""

def has_dice(x): return isinstance(x, Distribution) or np.asarray(x).dtype == object

def roll_once(x):
    """for the interpreters that need a number"""
    if not has_dice(x): return x
    rng, x = np.random.default_rng(0), np.array(x, object)
    for i in np.ndindex(x.shape):
        if isinstance(x[i], Distribution): x[i] = rng.choice(list(x[i].weights), p=[float(p) for p in x[i].probabilities.values()])
    return x.astype(float)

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
        self.random = tuple(self.scope[name] for name in self.names)
        self.is_random = any(map(has_dice, self.random))
        self.args = tuple(self.number(roll_once(x)) for x in self.random)
        self.f, self.label = f, "f"
        if of_gradient:
            if self.evaluate().shape != ():
                raise Unsuitable("grad(f) needs a function f that returns one number. This returns an array.")
            self.f, self.label = grad(f), "grad(f)"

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
        f, xs = f or self.f, self.axis(n)
        try: return np.broadcast_to(vmap(f)(xs), (n,))
        # e.g. `if x > 0` needs one number at a time
        except Exception: return np.array([float(f(x)) for x in xs])

    @property
    def is_graph(self):
        n = len(self.scope.get("places", ()))
        return n > 1 and len(self.args) == 1 and self.args[0].shape == (n, n)

# --- describe results

def finite(x): return [float(v) if np.isfinite(v) else None for v in np.ravel(np.asarray(x, float))]
def number(x): return f"{float(x):.6g}"
def apart(x, y):
    """both of them, with enough digits to see the difference"""
    x, y = float(x), float(y)
    digits = next((n for n in range(6, 17) if f"{x:.{n}g}" != f"{y:.{n}g}"), 6)
    return f"{x:.{digits}g}", f"{y:.{digits}g}"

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

# --- step by step

SYMBOLS = {"add": "+", "mul": "*", "div": "/", "matmul": "@", "pow": "**", "greater": ">", "less": "<"}

class Steps:
    """
    What an interpreter carries through the program. No interpreter needs to know about this:
    it is applied to another program, that returns the results of all of its operations.
    """
    def __init__(self, P):
        self.P = P
        self.jaxpr, consts, _ = make_jaxpr(P.f, *P.args)
        self.consts = consts
        self.names = dict(zip(self.jaxpr.in_binders[len(consts):], P.names))
        for v, c in zip(self.jaxpr.in_binders, consts):
            # a constant is called what it is called in the program
            self.names[v] = next((name for name, x in P.scope.items() if x is c), number(c) if np.shape(c) == () else "(constant)")
        letters = [c for c in "abcdefghijklmnopqrstuvwxyz" if c not in P.scope and c not in P.names]
        self.eqns, self.labels = [], []
        for eqn in self.jaxpr.eqns:
            out, = eqn.out_binders
            if eqn.primitive.name == "broadcast":  # makes copies. that is only distracting
                self.names[out] = self.name(eqn.inputs[0])
                continue
            i = len(self.eqns)
            self.names[out] = letters[i] if i < len(letters) else f"v{i}"
            self.eqns.append(eqn)
            self.labels.append(f"{self.names[out]} = {self.write(eqn)}")
        self.f = self.until(len(self.eqns))

    def until(self, n):
        """The program up to operation n, that returns all of the results so far"""
        eqns = self.jaxpr.eqns
        if n < len(self.eqns): eqns = eqns[:next(i for i, eqn in enumerate(eqns) if eqn is self.eqns[n])]
        jaxpr = Jaxpr(self.jaxpr.in_binders, eqns, [eqn.out_binders[0] for eqn in self.eqns[:n]])
        return lambda *args: eval_jaxpr(jaxpr, [*self.consts, *args])

    def name(self, x):
        if not isinstance(x, Lit): return self.names[x]
        return number(x.val) if np.shape(x.val) == () else "(constant)"

    def write(self, eqn):
        name, inputs = eqn.primitive.name, list(map(self.name, eqn.inputs))
        if name in SYMBOLS: return f" {SYMBOLS[name]} ".join(inputs)
        return f"-{inputs[0]}" if name == "neg" else f"{name}({', '.join(inputs)})"

    @property
    def which(self): return "Of each matrix, this is the entry from start to end." if self.P.is_graph else "Of each array, this is the first number."

    def one(self, x):
        """One number to show, for an array"""
        x = np.asarray(x)
        if self.P.is_graph and x.shape == self.P.args[0].shape: return x[0, -1]
        return x.ravel()[0]

    def table(self, column, shown):
        rows = [[label, *(s if isinstance(s, tuple) else (s,))] for label, s in zip(self.labels, shown)]
        if len(rows) > 24: rows = [*rows[:12], ["…"] + ["…"] * (len(rows[0]) - 1), *rows[-11:]]
        arrays = any(eqn.out_binders[0].aval.shape for eqn in self.eqns)
        caption = self.which if arrays else ""
        columns = ["Operation", *(column if isinstance(column, tuple) else (column,))]
        return {"columns": columns, "rows": rows, "caption": caption} if rows else None

    def gradients(self):
        """of the output, for each step: add a zero to the result, and take the gradient for that"""
        def f(zeros):
            env = dict(zip(self.jaxpr.in_binders, [*self.consts, *self.P.args]))
            for eqn in self.jaxpr.eqns:
                read = [x.val if isinstance(x, Lit) else env[x] for x in eqn.inputs]
                out, = bind(eqn.primitive, *read, **eqn.params)
                i = index.get(eqn.out_binders[0])
                env[eqn.out_binders[0]] = out if i is None else out + zeros[i]
            out, = self.jaxpr.outs
            return out.val if isinstance(out, Lit) else env[out]
        steps = [eqn.out_binders[0] for eqn in self.eqns if np.issubdtype(eqn.out_binders[0].aval.dtype, np.floating)]
        index = {v: i for i, v in enumerate(steps)}
        gs = grad(f)([np.zeros(v.aval.shape) for v in steps])
        return [gs[index[v]] if v in index else 0. for v in (eqn.out_binders[0] for eqn in self.eqns)]

def plus_minus(x, width): return f"{number(x)} ± {float(width):.1e}"

def step_value(P, S, o): return S.table("Value", [describe(S.one(y)) for y in S.f(*P.args)])

def step_gradient(P, S, o):
    return S.table(("Value", "Gradient"), [(describe(S.one(y)), describe(S.one(g))) for y, g in zip(S.f(*P.args), S.gradients())])

def step_taylor(P, S, o):
    return S.table("Coefficients", ["[" + ", ".join(f"{float(S.one(c)):.4g}" for c in cs) + "]" for cs in taylor(S.f, int(o["order"]))(P.args[0])])

def step_lowrank(P, S, o):
    def show(a):
        error = "exact" if a.error == 0 else f"error at most {a.error:.2g}"
        return f"rank {a.rank}, {error}" if a.rank is not None else error
    return {**S.table("Approximation", list(map(show, lowrank(S.f, int(o["rank"]))(*P.args)))), "caption": ""}

def step_rounding(P, S, o):
    ys, bounds = err(S.f)(*P.args)
    return S.table("Value and bound", [plus_minus(S.one(y), (float(S.one(hi)) - float(S.one(lo))) / 2) for y, (lo, hi) in zip(ys, bounds)])

def step_uncertainty(P, S, o):
    ys, vs = var(lambda args: S.f(*args))(P.args, tuple(np.full(np.shape(x), float(o["noise"]) ** 2) for x in P.args))
    return S.table("Value and standard deviation", [f"{number(S.one(y))} ± {float(np.sqrt(S.one(v))):.3g}" for y, v in zip(ys, vs)])

def step_ito(P, S, o):
    outs = [ito_diff(lambda x: S.f(x)[i], (P.args[0],), (0., 1.)) for i in range(len(S.eqns))]
    return S.table(("Value", "Drift", "Diffusion"), [tuple(describe(S.one(v)) for v in (p.val, p.drift, p.diffusion)) for p in outs])

def step_units(P, S, o):
    given = P.scope.get("units", {})
    args, shown = [Quantity(x, given.get(n, m)) for n, x in zip(P.names, P.args)], []
    for i in range(len(S.eqns)):
        try: shown.append(str(units(S.until(i + 1))(*args)[i].unit))
        except UnitError as e:
            shown.append(f"stops here: {str(e).split(': ')[-1]}")
            break
    return S.table("Unit", shown)

def operations(eqn): return sum(count_flops(Jaxpr([], [eqn], [])).values())

def step_cost(P, S, o): return {**S.table("Operations", [f"{operations(eqn):,}" for eqn in S.eqns]), "caption": ""}

def step_degree(P, S, o): return {**S.table("Degree", list(map(str, degree(S.f)(*P.args)))), "caption": ""}

def step_semiring(P, S, o):
    elements = [arrows(P, o["algebra"])[0]] if P.is_graph else name_inputs(P) if o["algebra"] == "POLYNOMIALS" else P.args
    def show(y):
        text = describe(S.one(y))
        return text if len(text) < 90 else text[:88] + "…"
    return S.table(f"Value in {o['algebra']}", list(map(show, semiring(S.f, ALGEBRAS[o["algebra"]][0](o))(*elements))))

def interval(lo, hi): return " to ".join(apart(lo, hi))

def step_affine(P, S, o):
    r = float(o["radius"])
    better, plain = affine(S.f, r)(*P.args)[1], err(S.f, r)(*P.args)[1]
    pair = lambda b: interval(S.one(b[0]), S.one(b[1]))
    return S.table(("Remembering", "Plain interval"), [(pair(a), pair(b)) for a, b in zip(better, plain)])

def blame_once(P, o):
    """it is a lot of work, and used twice"""
    if not hasattr(P, "blame"): P.blame = blame(P.f, FORMATS[o["format"]])(*P.args)
    return P.blame

def step_precision(P, S, o):
    format = FORMATS[o["format"]]
    parts = {id(eqn): b for eqn, b in zip(S.jaxpr.eqns, blame_once(P, o)[2:])}
    return S.table(("Value", "Rounded", "Error if only this rounds"), [
        (*apart(S.one(x), S.one(y)), f"{parts[id(eqn)].alone:.2g}")
        for x, y, eqn in zip(S.f(*P.args), low_precision(S.f, format)(*P.args), S.eqns)])

def step_exact(P, S, o):
    show = lambda y: y.decimals(16) if hasattr(y, "decimals") else str(y)
    full = lambda x: f"{x:.16f}" if isinstance(x, np.floating) else str(x)
    return S.table(("Floating point", "Exact"), [(full(S.one(x)), show(S.one(y))) for x, y in zip(S.f(*P.args), exact(S.f)(*P.args))])

def step_convexity(P, S, o):
    def sign(c): return "zero" if np.all(c.nonneg & c.nonpos) else "≥ 0" if np.all(c.nonneg) else "≤ 0" if np.all(c.nonpos) else "any"
    return {**S.table(("Curvature", "Sign"), [(str(c), sign(c)) for c in convexity(S.f, domain_of(P, o))(*P.args)]), "caption": ""}

def step_symmetry(P, S, o): return {**S.table(f"If {P.names[0]} changes", list(map(str, symmetry(S.f)(*P.args)))), "caption": ""}

def step_incremental(P, S, o):
    run, _ = change_and_rerun(P, o)
    done = {id(eqn): (c, w) for eqn, c, w in zip(S.jaxpr.eqns, run.changed, run.work)}
    def show(eqn):
        changed, work = done[id(eqn)]
        return f"{changed.sum():,} of {changed.size:,}", f"{work:,} of {operations(eqn):,}"
    return {**S.table(("Results that changed", "Operations"), list(map(show, S.eqns))), "caption": ""}

def step_chebyshev(P, S, o): return S.table("Degree", [str(s.degree) for s in chebyshev(S.f, around(P, o))])

def step_dice(P, S, o):
    def show(y):
        d, values = S.one(y), list(S.one(y).weights)
        return f"{number(values[0])} to {number(values[-1])}" if len(values) > 1 else number(values[0]), f"{len(values):,}", number(d.mean())
    return S.table(("Values", "How many", "Average"), list(map(show, distribution(S.f)(*P.random))))

def inside(P, f, o):
    """the tracers that f returns, which `secret` would not show to anyone"""
    seen = []
    def g(*args):
        seen[:] = f(*args)
        return seen
    secret(g, int(o["computers"]))(*P.args)
    return seen

def step_secret(P, S, o):
    def show(t):
        if t.pieces is None: return "everyone knows it", describe(S.one(t.public))
        together = S.one(np.sum(t.pieces, 0, np.uint64)).astype(np.int64)
        return str(S.one(t.pieces[0])), str(bool(together)) if t.bool else number(together / 2 ** 16)
    return S.table(("What computer 1 has", "All pieces together"), list(map(show, inside(P, S.f, o))))

STEPS = {"value": step_value, "gradient": step_gradient, "taylor": step_taylor, "lowrank": step_lowrank, "semiring": step_semiring,
         "rounding": step_rounding, "uncertainty": step_uncertainty, "ito": step_ito, "dice": step_dice, "secret": step_secret, "units": step_units, "cost": step_cost, "degree": step_degree,
         "affine": step_affine, "precision": step_precision, "exact": step_exact, "convexity": step_convexity,
         "symmetry": step_symmetry, "incremental": step_incremental, "chebyshev": step_chebyshev}

# --- what a number turns into

class Carried:
    """
    What an interpreter passes to f instead of a number. These are the real objects: `spy` is
    given to the interpreter instead of f, and keeps what comes in, and what the first operation
    on that returns.
    """
    def __init__(self, P, S):
        self.P, self.S = P, S
        uses = lambda eqn: any(self.S.name(x) == P.names[0] for x in eqn.inputs)
        self.first = next((i for i, eqn in enumerate(S.eqns) if uses(eqn)), None)
        self.seen = []
        self.one, self.which = S.one, S.which  # which number of an array to show
        self.extra = None                      # (name, value) of something else that is interesting

    @property
    def eqn(self): return self.S.eqns[self.first]
    @property
    def columns(self): return [self.P.names[0], *([] if self.first is None else [self.S.labels[self.first]])]

    def pair(self, *args):
        """the input, and the result of the first operation on it"""
        return [args[0], *([] if self.first is None else [self.S.until(self.first + 1)(*args)[-1]])]

    def spy(self, *args):
        self.seen = [args[0]]  # in case the operation fails, e.g. because the units don't fit
        self.seen = self.pair(*args)
        return self.seen

    def usual(self): return [describe(self.one(x)) for x in self.pair(*self.P.args)]

def some(xs, n=5):
    """the first ones of a list"""
    xs = list(xs)
    return "[" + ", ".join(xs[:n]) + (f", … {len(xs) - n} more" if len(xs) > n else "") + "]"

def size_of(x): return f"{' × '.join(map(str, np.shape(x)))} numbers"

def recorded(C, tracer):
    """what is written down about the tangent of a number, as an expression in dx"""
    builder, scope = tracer._trace.builder, C.P.scope
    made = {out: eqn for eqn in builder.eqns for out in eqn.out_binders}
    dx = builder.getvar(C.seen[0].tangent)
    def write(v):
        if v is dx: return f"d{C.P.names[0]}"
        if v in made:
            eqn, inputs = made[v], list(map(write, made[v].inputs))
            name = eqn.primitive.name
            if name in ("broadcast", "neg"): return inputs[0] if name == "broadcast" else f"-{inputs[0]}"
            return f" {SYMBOLS[name]} ".join(f"({i})" if " " in i and i[0] != "(" else i for i in inputs) if name in SYMBOLS else f"{name}({', '.join(inputs)})"
        value = v.val if isinstance(v, Lit) else builder.constvals.get(v)
        if value is None: return "another input"
        return number(value) if np.shape(value) == () else next((n for n, x in scope.items() if x is value), f"({size_of(value)})")
    return write(builder.getvar(tracer))

ORDINALS = ["the value", "the slope", "the curvature, divided by 2", "the third derivative, divided by 6"]

def carry_value(C, o):
    C.seen = C.pair(*C.P.args)
    return [("", "a numpy number, and nothing else", [describe(C.one(x)) for x in C.seen])]

def carry_gradient(C, o):
    vjp(C.spy, *C.P.args)
    # only while it runs, a tangent knows where it is written down. But the lists are still there
    return [(".primal", "the value", [describe(C.one(t.primal)) for t in C.seen]),
            (".tangent", f"how it changes if {C.P.names[0]} changes by d{C.P.names[0]}. This is not a number, but a program: the one to walk back through", [recorded(C, t.tangent) if hasattr(t.tangent, "_trace") else "0" for t in C.seen])]

def carry_taylor(C, o):
    order = int(o["order"])
    taylor(C.spy, order)(C.P.args[0])
    out = [(f".coeffs[{k}]", ORDINALS[k] if k < 4 else f"derivative number {k}, divided by {k}!", [describe(C.one(t.coeffs[k])) for t in C.seen])
           for k in range(min(order, 5) + 1)]
    return out + ([("…", f"and so on, up to order {order}", ["…"] * len(C.seen))] if order > 5 else [])

def carry_chebyshev(C, o):
    chebyshev(C.spy, around(C.P, o))
    return [(".coeffs", "how much there is of each wave: the constant, the straight line, and then ever faster ones", [some(number(C.one(c)) for c in t.coeffs) for t in C.seen]),
            ("domain", "the same for all numbers in the program", [f"{number(a)} to {number(b)}" for a, b in [around(C.P, o)] * len(C.seen)])]

def carry_semiring(C, o):
    make, _ = ALGEBRAS[o["algebra"]]
    elements = [arrows(C.P, o["algebra"])[0]] if C.P.is_graph else name_inputs(C.P) if o["algebra"] == "POLYNOMIALS" else C.P.args
    R = make(o)
    semiring(C.spy, R)(*elements)
    if C.P.is_graph and len(C.seen) > 1 and np.shape(C.seen[1].val) == np.shape(C.P.args[0]):
        # the first place that this operation can get to
        there = [j for j, y in enumerate(C.seen[1].val[0]) if j and y != np.asarray(R.zero)[()]]
        if there:
            C.one, name = lambda x: np.asarray(x)[0, there[0]], "the end" if there[0] == len(C.P.args[0]) - 1 else f"place {there[0]}"
            C.which = f"Of each matrix, this is the entry from the start to {name}."
    text = {"POLYNOMIALS": "a polynomial", "BOOLEAN": "true or false"}.get(o["algebra"], "the value, in this algebra")
    return [(".val", text, [describe(C.one(t.val)) for t in C.seen]), ("._trace.semiring", "what + and × mean", [R.name] * len(C.seen))]

def carry_ito(C, o):
    # it is made for a function with one result, so return the last one
    ito_diff(lambda x: C.spy(x)[-1], (C.P.args[0],), (0., 1.))
    parts = [("val", "the value"), ("drift", "its average direction, per unit of time"), ("diffusion", "how much it shakes")]
    return [(f".process.{name}", text, [describe(C.one(getattr(t.process, name))) for t in C.seen]) for name, text in parts]

def carry_exact(C, o):
    # something like a sine is more interesting than a fraction
    C.first = next((i for i, eqn in enumerate(C.S.eqns) if eqn.primitive.name in ("sin", "cos", "exp", "log")), C.first)
    exact(C.spy)(*C.P.args)
    xs = [C.one(t.val) for t in C.seen]
    fraction = lambda x: "none" if x.fraction is None else str(x.fraction) if len(str(x.fraction)) < 40 else "a long fraction"
    return [(".val.fraction", "if it is one", [fraction(x) for x in xs]),
            (".val.rule", "if not: how to compute an interval with the number in it, for any number of digits", ["none" if x.rule is None else f"a function of {len(x.inputs)} number{'s' if len(x.inputs) != 1 else ''}" for x in xs])]

def carry_rounding(C, o):
    err(C.spy)(*C.P.args)
    full = lambda x: repr(float(C.one(x)))
    return [(".primal", "the value", [full(t.primal) for t in C.seen]),
            (".bounds[0]", "the exact number is not below this", [full(t.bounds[0]) for t in C.seen]),
            (".bounds[1]", "and not above this", [full(t.bounds[1]) for t in C.seen])]

def carry_precision(C, o):
    low_precision(C.spy, FORMATS[o["format"]])(*C.P.args)
    return [(".val", f"the closest number that exists in {FORMATS[o['format']].name.split(' ')[0]}", [repr(float(C.one(t.val))) for t in C.seen])]

def carry_affine(C, o):
    affine(C.spy, float(o["radius"]))(*C.P.args)
    def form(t):
        coeffs = [float(C.one(c)) for c in t.form.coeffs]
        terms = [f"{'+' if c > 0 else '−'} {number(abs(c))}·e{i + 1}" for i, c in enumerate(coeffs) if c]
        return " ".join([number(C.one(t.form.center)), *terms[:4], *(["+ …"] if len(terms) > 4 else [])])
    return [(".primal", "the value", [describe(C.one(t.primal)) for t in C.seen]),
            (".form", "a middle, and errors with a name. Each e is an unknown number between −1 and 1", [form(t) if t.form is not None else "none" for t in C.seen]),
            (".form.rest", "errors without a name", [f"{float(C.one(t.form.rest)):.2g}" if t.form is not None else "none" for t in C.seen]),
            (".bounds", "the exact number is in here", [interval(C.one(t.bounds[0]), C.one(t.bounds[1])) for t in C.seen])]

def carry_uncertainty(C, o):
    args = C.P.args
    var(lambda xs: C.spy(*xs))(args, tuple(np.full(np.shape(x), float(o["noise"]) ** 2) for x in args))
    n = sum(np.size(x) for x in args)
    slopes = lambda t: some([number(C.one(j)) for j in t.jac])
    return [(".mean", "the value", [describe(C.one(t.mean)) for t in C.seen]),
            (".jac", "its slope" if n == 1 else f"its slope for each of the {n} numbers that go in", [slopes(t) for t in C.seen])]

def carry_lowrank(C, o):
    C.one = lambda x: x
    lowrank(C.spy, int(o["rank"]))(*C.P.args)
    approx = [t.approx for t in C.seen]
    if all(a.factors is None for a in approx):
        # the input is not a matrix. Then show what happens to one that is a constant
        name, matrix = next(((n, x) for n, x in C.P.scope.items() if isinstance(x, np.ndarray) and x.ndim == 2 and any(x is c for c in C.S.consts)), (None, None))
        if name is not None:
            approx.append(lowrank(lambda x: x, int(o["rank"]))(matrix))
            C.extra = name, matrix
    dense = lambda a: "none" if a.factors is not None else describe(a.value)
    part = lambda k: [size_of(a.factors[k]) if a.factors is not None else "none" for a in approx]
    return [(".approx.value", "if it is not a matrix, then it stays what it was", [dense(a) for a in approx]),
            (".approx.factors.u", "if it is a matrix: a few columns", part(0)),
            (".approx.factors.s", "how large each of them is", part(1)),
            (".approx.factors.v", "and a row for each column", part(2)),
            (".approx.error", "how far off this can be", [f"{a.error:.2g}" for a in approx])]

def carry_degree(C, o):
    ds = degree(C.pair)(*C.P.args)
    show = lambda x: "∞" if x == np.inf else str(x)
    return [(".hi", "the highest power that it can have", [show(d.hi) for d in ds]), (".lo", "and the lowest one", [show(d.lo) for d in ds])]

def carry_convexity(C, o):
    cs = convexity(C.pair, domain_of(C.P, o))(*C.P.args)
    texts = {"convex": "is it a bowl?", "concave": "is it a hill? Both means a straight line", "nonneg": "is it always 0 or more?", "nonpos": "is it always 0 or less?",
             "logconvex": "is its logarithm a bowl?", "logconcave": "is its logarithm a hill?"}
    return [(f".{k}", text, ["yes" if np.all(getattr(c, k)) else "not known" for c in cs]) for k, text in texts.items()]

def carry_symmetry(C, o):
    ss = symmetry(C.pair)(*C.P.args)
    parity = {1: "1 (even)", -1: "−1 (odd)", None: "not known", "any": "any (it is 0)"}
    name = C.P.names[0]
    out = [(".parity", f"what happens to its sign, if {name} becomes −{name}", [parity[s.parity] for s in ss]),
           (".degree", f"it grows by cᵏ if {name} grows by c, and this is k", ["not known" if s.degree is None else f"{s.degree:g}" if s.degree != "any" else "any" for s in ss])]
    if C.P.args[0].ndim: out.append((".axes", f"what each of its axes does if the rows of {name} are shuffled", ["not known" if s.axes is None else "(" + ", ".join(s.axes) + ")" for s in ss]))
    return out

def carry_same(C, o):
    point = [np.random.default_rng(0).integers(0, PRIME, np.shape(x)) for x in C.P.args]
    semiring(C.spy, INTEGERS_MOD(PRIME))(*point)
    return [(".val", f"a whole number from 0 to {PRIME - 1}. That of {C.P.names[0]} is chosen at random", [str(C.one(t.val)) for t in C.seen])]

def carry_units(C, o):
    given = C.P.scope.get("units", {})
    try: units(C.spy)(*(Quantity(x, given.get(n, m)) for n, x in zip(C.P.names, C.P.args)))
    except UnitError: pass  # then there is only the input
    return [(".val", "the value", [describe(C.one(t.val)) for t in C.seen]), (".unit", "its unit", [str(t.unit) for t in C.seen])]

def carry_program(C, o):
    C.one = lambda x: x
    make_jaxpr(C.spy, *C.P.args)
    return [(".aval", "its type and its shape. There is no value", [t.aval.str_short() for t in C.seen]),
            ("written down", "what this added to the program", ["an input", *([C.S.write(C.eqn)] if len(C.seen) > 1 else [])])]

def carry_cost(C, o):
    C.one = lambda x: x
    make_jaxpr(C.spy, *C.P.args)
    return [(".shape", "its shape. There is no value", [str(t.aval.shape) if t.aval.shape else "() for one number" for t in C.seen]),
            ("operations", "what it takes to compute it", ["0", *([f"{operations(C.eqn):,}"] if len(C.seen) > 1 else [])])]

def carry_incremental(C, o):
    C.one = lambda x: x
    run, (x, _) = change_and_rerun(C.P, o)
    where = [x != C.P.args[0], *([] if C.first is None else [next(c for eqn, c in zip(C.S.jaxpr.eqns, run.changed) if eqn is C.eqn)])]
    values = C.pair(x, *C.P.args[1:])
    tree = None if C.first is None else run.trees.get(next(mine.out_binders[0] for mine, eqn in zip(run.jaxpr.eqns, C.S.jaxpr.eqns) if eqn is C.eqn))
    parts = [] if tree is None else [("parts of sums", "remembered too. So if one term changes, there is no need to add up all of them", ["none", f"{sum(level.size for level in tree.levels):,} numbers"])]
    return [("result", "remembered from the last time, and updated where needed", [describe(v) for v in values]),
            ("changed", "which of its numbers are not what they were", [f"{np.sum(w):,} of {np.size(w):,}" for w in where]), *parts]

def carry_dice(C, o):
    distribution(C.spy)(*C.P.random)
    xs = [C.one(t.val) for t in C.seen]
    made = lambda x: "none, it is a die" if not x.inputs else f"{len({id(y) for y in x.inputs if hasattr(y, 'inputs')})}"
    return [(".val.inputs", "the random numbers that it is made of. So if two numbers share a die, that is not forgotten", [made(x) if hasattr(x, "inputs") else "none" for x in xs]),
            ("the answer", "worked out at the end: each value, and its probability", [repr(d if isinstance(d, Distribution) else C.one(d)) for d in distribution(lambda *args: C.pair(*args))(*C.P.random)])]

def carry_secret(C, o):
    C.seen = inside(C.P, C.pair, o)
    show = lambda t, i: str(C.one(t.pieces[i])) if t.pieces is not None else "everyone knows it"
    return [(f".pieces[{i}]", f"what computer {i + 1} has" + (". Without the others, it means nothing" if i == 0 else ""), [show(t, i) for t in C.seen]) for i in range(int(o["computers"]))]

CARRIES = {"value": carry_value, "gradient": carry_gradient, "taylor": carry_taylor, "chebyshev": carry_chebyshev, "semiring": carry_semiring, "ito": carry_ito, "dice": carry_dice, "secret": carry_secret,
           "exact": carry_exact, "rounding": carry_rounding, "precision": carry_precision, "affine": carry_affine, "uncertainty": carry_uncertainty, "lowrank": carry_lowrank,
           "degree": carry_degree, "convexity": carry_convexity, "symmetry": carry_symmetry, "same": carry_same, "units": carry_units,
           "program": carry_program, "cost": carry_cost, "incremental": carry_incremental}

def carried(P, S, interpreter, o):
    """A table: what the number was, and then each part of what it is now"""
    C = Carried(P, S)
    parts = CARRIES[interpreter](C, o)
    usual, columns = C.usual(), list(C.columns)
    if C.extra:
        columns.append(C.extra[0])
        usual.append(describe(C.extra[1]))
    n = len(parts[0][2])  # of columns. Less than expected if an operation failed
    rows = [["before", *usual[:n], "without an interpreter"], *([field, *shown, text] for field, text, shown in parts)]
    # shorter, because there is not much room
    rows = [[re.sub(r"^an array of shape (.*)$", r"\1 numbers", cell) for cell in row] for row in rows]
    arrays = any(np.shape(x) for x in C.pair(*P.args))
    return {"columns": ["", *columns[:n], ""], "rows": rows if interpreter != "value" else rows[1:],
            "tracer": type(C.seen[0]).__name__ if hasattr(C.seen[0] if C.seen else None, "_trace") else None,
            "caption": C.which if arrays and interpreter not in ("lowrank", "program", "cost", "incremental") else ""}

# --- interpreters: (program, options) -> a dictionary, that main.js knows how to show

def value(P, o):
    y = P.evaluate()
    out = {"call": f"{P.label}({P.inputs})", "answer": describe(y), "pictures": pictures(output=y),
           "note": "This is the usual meaning of a program.", "poor": not np.any(np.isfinite(y))}
    if P.one_number and y.shape == ():
        out["plots"] = [plot(P, P.axis(241), line(P.label, P.curve(n=241), 1), y=y)]
    return out

def program(P, o):
    return {"call": f"make_jaxpr({P.label}, {P.inputs})", "code": repr(make_jaxpr(P.f, *P.args)[0]),
            "answer": f"{P.label} in primitive operations",
            "note": "Each line is one operation, with the type and shape of its result."}

def gradient(P, o):
    y = P.evaluate()
    if y.shape != (): raise Unsuitable(f"The gradient needs a function that returns one number. This returns {describe(y)}.")
    _, pull = vjp(P.f, *P.args)
    gs = pull(np.ones(()))
    out = {"call": f"grad({P.label})({P.inputs})" if len(gs) == 1 else f"vjp({P.label}, {P.inputs})[1](1.0)",
           "answer": describe(gs[0]) if len(gs) == 1 else ", ".join(map(describe, gs)),
           "note": "How much the output changes, per change of each input."}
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
            "note": f"The coefficients of a polynomial that is like {P.label} close to {P.names[0]}.",
            "plots": [plot(P, xs, line(P.label, P.curve(n=241), 1), line(f"polynomial of order {order}", polynomial, 2, fit=False), y=y)]}

def rounding(P, o):
    y, (lower, upper) = err(P.f)(*P.args)
    width = (np.asarray(upper, float) - np.asarray(lower, float)) / 2
    if not np.all(np.isfinite(width)): raise Unsuitable("There is no bound on the error here. Something is infinite or undefined.")
    out = {"call": f"err({P.label})({P.inputs})", "answer": f"{describe(y)} ± {np.max(width):.1e}",
           "note": "Computers round every number. The exact answer is certainly within these bounds.",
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
              "note": f"If {P.names[0]} moves at random (Brownian motion), then {P.label} moves at random too. But it also drifts: up where it curves up, and down where it curves down."}
    if drift.shape == ():
        drifts = lambda x: ito_diff(P.f, (x,), (0., 1.)).drift
        result["plots"] = [plot(P, P.axis(81), line(P.label, P.curve(), 1), line("drift", P.curve(drifts), 2), y=out.val)]
    return result

def check_units(P, o):
    given = P.scope.get("units", {})
    if not isinstance(given, dict): raise Unsuitable('units needs to be a dictionary, for example units = {"x": m}')
    chosen = {name: given.get(name, m) for name in P.names}
    note = "The unit of the answer follows from the units of the inputs."
    if not given:
        note += f' You did not say what the units are, so {P.inputs} is in metres. To change that, add: from autodidax.tools.units import m, kg, s and units = {{"{P.names[0]}": s}}'
    out = {"call": f"units({P.label})({', '.join(f'{n} * ({u})' for n, u in chosen.items())})", "note": note}
    try:
        y = units(P.f)(*(Quantity(x, u) for x, u in zip(P.args, chosen.values())))
        return {**out, "answer": f"{describe(y.value)} {y.unit}"}
    except UnitError as e:
        return {**out, "answer": f"The units don’t fit. {e}", "poor": True}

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
            "note": f"As a polynomial in {P.inputs}.", "poor": str(d[0]) == "not a polynomial"}

def low_rank(P, o):
    rank, exact = int(o["rank"]), P.evaluate()
    out = lowrank(P.f, rank)(*P.args)
    result = {"call": f"lowrank({P.label}, {rank})({P.inputs})", "answer": describe(out.value),
              "note": "Every matrix is replaced by one of a low rank. The bound is computed without knowing the exact answer."}
    if not np.isfinite(out.error):
        return {**result, "answer": f"{describe(out.value)}, and there is no bound on the error", "poor": True}
    norm = np.linalg.norm(np.ravel(exact)) or 1.
    errors, bounds = [], []
    for k in range(1, 33):
        approx = lowrank(P.f, k)(*P.args)
        errors.append(np.linalg.norm(np.ravel(exact - approx.value)))
        bounds.append(approx.error)
        if bounds[-1] < 1e-9 * norm: break
    if len(bounds) == 1:
        return {**result, "note": "There is no matrix of a higher rank in this program, so nothing changes.", "poor": True}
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

def name_inputs(P):
    """e.g. x, or x0, x1 and x2"""
    named = lambda n, x: variables(np.array([n + "".join(map(str, i)) for i in np.ndindex(x.shape)]).reshape(x.shape))
    return list(map(named, P.names, P.args))

def other_algebra(P, o):
    name = o["algebra"]
    make, note = ALGEBRAS[name]
    R = make(o)
    zero = np.asarray(R.zero)[()]
    label = f"SOFTMIN({R.name.split()[-1]})" if name == "SOFTMIN" else name
    out = {"call": f"semiring({P.label}, {label})({P.inputs})"}
    if P.is_graph: return {**out, **paths(P, name, R, zero, note)}

    if name == "POLYNOMIALS":
        y = np.asarray(semiring(P.f, R)(*name_inputs(P)))
        if y.size > 6: raise Unsuitable("That is too many polynomials to show.")
        return {**out, "answer": repr(y[()]) if y.shape == () else "; ".join(map(repr, y.ravel())), "note": note + " So this multiplies out the brackets."}
    y = np.asarray(semiring(P.f, R)(*P.args))
    if y.dtype != bool and np.any(np.isnan(y)):
        return {**out, "answer": "Undefined", "note": note + " Subtraction, exp and sin don’t always mean something in there. ", "poor": True}
    out.update(answer=describe(y), note=note, pictures=[] if y.dtype == bool else pictures(output=y))
    if P.one_number and y.shape == () and y.dtype != bool:
        out["plots"] = [plot(P, P.axis(241), line(f"{P.label} in {R.name}", P.curve(semiring(P.f, R), n=241), 1), y=y)]
    return out

def arrows(P, name):
    """what the arrows are, in this algebra: the matrix, a list of (from, to), their lengths and their labels"""
    W = P.args[0]
    n, there = len(W), np.isfinite(W)
    edges = [(int(i), int(j)) for i, j in zip(*np.nonzero(there))]
    if len(edges) > 60: raise Unsuitable("That is too many arrows to draw.")
    lengths = [float(W[e]) for e in edges]
    if name == "POLYNOMIALS":
        names = np.full((n, n), "", object)
        for e, letter in zip(edges, letters(edges)): names[e] = letter
        elements, labels = variables(names), letters(edges)
    elif name in ("MIN_PLUS", "SOFTMIN"): elements, labels = W, [f"{l:.1f}" for l in lengths]
    elif name == "MAX_TIMES": elements, labels = np.exp(-W / 10), [f"{100 * np.exp(-l / 10):.0f}%" for l in lengths]
    elif name == "REAL": elements, labels = there.astype(float), ["1"] * len(edges)
    else: elements, labels = there, [""] * len(edges)
    return elements, edges, lengths, labels

def paths(P, name, R, zero, note):
    """from the first place to the last one"""
    elements, edges, lengths, labels = arrows(P, name)
    n, use = len(elements), None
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

PRIME = 2**31 - 1

def at_random_point(P, g, p=PRIME):
    if any(x.shape for x in P.args): return {}
    point = [np.int64(v) for v in np.random.default_rng(0).integers(0, p, len(P.args))]
    rows = [[n, str(v)] for n, v in zip(P.names, point)]
    for name, f in [(P.label, P.f), ("g", g)]:
        rows.append([f"{name}({P.inputs})", str(np.asarray(semiring(f, INTEGERS_MOD(p))(*point)))])
    return {"table": {"columns": ["For example", f"modulo {p}"], "rows": rows}}

def same(P, o):
    g = P.scope.get("g")
    if not callable(g): raise Unsuitable("Define a second function, g, to compare f with.")
    if len(inspect.signature(g).parameters) != len(P.args): raise Unsuitable("f and g need the same number of inputs.")
    yes = same_polynomial(P.f, g, seed=0)(*P.args)
    return {"call": f"same_polynomial({P.label}, g)({P.inputs})",
            "answer": f"Yes, {P.label} and g are the same polynomial" if yes else f"No, {P.label} and g are different",
            "note": "Compared at a random point, with exact arithmetic modulo a prime.", **at_random_point(P, g)}

def only_finite(P):
    y = P.evaluate()
    if not np.all(np.isfinite(y)): raise Unsuitable("There are infinite or undefined numbers in the output of this program.")
    return y

def better_intervals(P, o):
    r = float(o["radius"])
    y, (lo, hi) = affine(P.f, r)(*P.args)
    plain_lo, plain_hi = err(P.f, r)(*P.args)[1]
    if not np.all(np.isfinite([lo, hi])): raise Unsuitable(f"There is no bound on the output, if the input can be off by {number(r)}. Something could be infinite or undefined.")
    width, plain = np.max(np.subtract(hi, lo)), np.max(np.subtract(plain_hi, plain_lo))
    one = np.shape(y) == ()
    out = {"call": f"affine({P.label}, radius={number(r)})({P.inputs})",
           "answer": "Between " + " and ".join(apart(lo, hi)) if one else f"Every number is known up to ± {number(width / 2)}",
           "note": f"This is certain, if each number of the input is off by at most {number(r)}. "
                   + (f"A plain interval would be {plain / width:.2g} times as wide." if np.isfinite(plain) and plain > 1.001 * width > 0
                      else "A plain interval would be infinite." if not np.isfinite(plain) else "A plain interval is just as good here."),
           "pictures": pictures(output=y, uncertainty=np.subtract(hi, lo) / 2)}
    if P.one_number and one:
        xs = P.axis(41)
        bounds = [affine(P.f, r)(x)[1] for x in xs]
        widths = np.array([np.subtract(*err(P.f, r)(x)[1][::-1]) for x in xs], float)
        lows, highs = np.array(bounds, float).T
        out["plots"] = [
            plot(P, xs, line(P.label, P.curve(n=41), 1), y=y, band={"name": "certainly in here", "low": finite(lows), "high": finite(highs), "slot": 1}),
            plot(P, xs, line("width, remembering the source", highs - lows, 1), line("width of a plain interval", widths, 2), log=True)]
    return out

FORMATS = {"FLOAT8": FLOAT8, "FLOAT8_E4M3": FLOAT8_E4M3, "FLOAT16": FLOAT16, "BFLOAT16": BFLOAT16, "FLOAT32": FLOAT32}

def precision(P, o):
    y, format = only_finite(P), FORMATS[o["format"]]
    low = np.asarray(low_precision(P.f, format)(*P.args))
    error = np.max(np.abs(low - y))
    parts = blame_once(P, o)
    S = Steps(P)
    labels = {id(eqn): label for eqn, label in zip(S.eqns, S.labels)}
    names = [f"rounding the input{'s' if len(P.args) > 1 else ''}", "rounding the constants", *(labels.get(id(eqn)) for eqn in S.jaxpr.eqns)]
    worst = max(range(len(parts)), key=lambda i: parts[i].alone)
    answer = " instead of ".join(apart(low, y)) if y.shape == () else f"Off by {error:.2g} at most" if np.isfinite(error) else "Some numbers are infinite or undefined"
    note = "Every result is rounded to the nearest number that this format has. "
    if parts[worst].alone > 0: note += f"The worst part is {names[worst]}: if only that rounds, the answer is already off by {parts[worst].alone:.2g}."
    else: note += "That makes no difference here."
    out = {"call": f"low_precision({P.label}, {o['format']})({P.inputs})", "answer": answer, "note": note,
           "pictures": pictures(exact=y, rounded=low, difference=low - y)}
    if P.one_number and y.shape == ():
        ys = P.curve(n=161)
        rounded = np.array([float(low_precision(P.f, format)(x)) for x in P.axis(161)])
        out["plots"] = [plot(P, P.axis(161), line(P.label, ys, 1), line("rounded", rounded, 2, fit=False), y=y),
                        plot(P, P.axis(161), line("error", np.abs(rounded - ys), 1), log=True)]
    return out

def exact_numbers(P, o):
    y, n = only_finite(P), int(o["digits"])
    try: out = exact(P.f)(*P.args)
    except (Undecided, OverflowError, ZeroDivisionError, ValueError) as e: raise Unsuitable(f"This can’t be computed exactly: {e}")
    if y.dtype == bool: return {"call": f"exact({P.label})({P.inputs})", "answer": describe(np.asarray(out)), "note": "Without any rounding."}
    first, approximate = np.asarray(out, object).ravel()[0], float(np.ravel(y)[0])
    try:
        digits = first.decimals(n)
        errors = [abs(float(e - float(v))) for e, v in zip(np.ravel(np.asarray(out, object))[:64], np.ravel(y)[:64])]
    except (Undecided, OverflowError, ValueError) as e: raise Unsuitable(f"This can’t be computed exactly: {e}")
    result = {"call": f"exact({P.label})({P.inputs}){'.ravel()[0]' if y.shape else ''}.decimals({n})", "answer": digits,
              "note": f"{'The first number of the output. ' if y.shape else ''}Every digit is right, and the last one is rounded. Ordinary floating point numbers give {approximate!r}, which is off by {errors[0]:.1e}."}
    if P.one_number and y.shape == ():
        def error(x):
            # far away numbers can have more digits than fit on this page
            v = float(P.f(x))
            if not np.isfinite(v) or abs(v) > 1e100: return np.nan
            try: return abs(float(exact(P.f)(x) - v))
            except (Undecided, OverflowError, ZeroDivisionError, ValueError): return np.nan
        result["plots"] = [plot(P, P.axis(61), line("what floating point gets wrong", [error(x) for x in P.axis(61)], 1), log=True)]
    return result

def domain_of(P, o): return (None if o["domain"] == "any" else o["domain"],) * len(P.args)

def convex(P, o):
    c = convexity(P.f, domain_of(P, o))(*P.args)
    where = {"any": "", "positive": f" for {P.inputs} ≥ 0", "negative": f" for {P.inputs} ≤ 0"}[o["domain"]]
    call = f"convexity({P.label}{'' if o['domain'] == 'any' else ', ' + repr(domain_of(P, o))})({P.inputs})"
    notes = {"convex": "Convex means shaped like a bowl. So walking down always leads to the lowest point, and you can’t get stuck halfway.",
             "concave": "Concave means shaped like a hill. So walking up always leads to the highest point.",
             "affine": "It is a straight line or a flat plane. That is both convex and concave."}
    out = {"call": call, "answer": f"{P.label} is {c}{where}", "note": f"This is a proof, for all inputs{where}. {notes.get(str(c), '')}"}
    if str(c) == "unknown":
        out.update(answer=f"No proof that {P.label} is convex or concave{where}", poor=True,
                   note="It may be neither. Or it is, but these rules are not enough to see it.")
    y = P.evaluate()
    if P.one_number and y.shape == (): out["plots"] = [plot(P, P.axis(241), line(P.label, P.curve(n=241), 1), y=y)]
    return out

def symmetries(P, o):
    y, name = P.evaluate(), P.names[0]
    rows = [[n, str(symmetry(P.f, i)(*P.args))] for i, n in enumerate(P.names)]
    s = symmetry(P.f)(*P.args)
    facts = s.facts()
    out = {"call": f"symmetry({P.label})({P.inputs})", "answer": f"{P.label} " + ", and ".join(("is " if f[:4] in ("even", "odd", "homo", "zero") else "") + f for f in facts) if facts else "No symmetry found",
           "note": f"This is a proof, for all values of {name}. Even means that f(−x) = f(x), and odd that f(−x) = −f(x). Homogeneous of degree k means that an input that is c times as large, gives an output that is cᵏ times as large.",
           "poor": not facts}
    if len(rows) > 1: out["table"] = {"columns": ["If only this changes", "then the output"], "rows": rows}
    if P.args[0].ndim and y.size > 6:
        reversed_input = (P.args[0][::-1], *P.args[1:])
        out["pictures"] = pictures(**{name: P.args[0], "output": y, f"output for {name} upside down": P.f(*reversed_input)})
    elif P.one_number and y.shape == ():
        out["plots"] = [plot(P, P.axis(241), line(P.label, P.curve(n=241), 1), y=y)]
    return out

def change_and_rerun(P, o):
    x = np.array(P.args[0])
    possible = np.flatnonzero(np.isfinite(x))
    where = np.random.default_rng(0).permutation(possible)[:int(o["changes"])]
    run = incremental(P.f)
    run(*P.args)
    x.reshape(-1)[where] += 1.
    y = run(x, *P.args[1:])
    return run, (x, y)

def only_changes(P, o):
    before = P.evaluate()
    run, (x, y) = change_and_rerun(P, o)
    n = int(np.sum(x != P.args[0]))
    changed = np.asarray(before != y) & ~(np.isnan(np.asarray(before, float)) & np.isnan(np.asarray(y, float)))
    share = run.operations / run.total if run.total else 0.
    return {"call": f"run = incremental({P.label}); run({P.inputs}); run(new {P.names[0]}{', …' if len(P.args) > 1 else ''})",
            "answer": f"{run.operations:,} of {run.total:,} operations ({100 * share:.0f}%)",
            "note": f"That is what it takes to run it again, after {'one number' if n == 1 else f'{n} numbers'} of {P.names[0]} changed. The answer is the same as when you start over.",
            "pictures": pictures(**{f"changes in {P.names[0]}": (x != P.args[0]).astype(float), "changes in the output": changed.astype(float)}),
            "poor": share == 1.}

def around(P, o):
    x, r = float(P.args[0]), float(o["reach"])
    return x - r, x + r

def whole_function(P, o):
    y = P.evaluate()
    if not P.one_number or y.shape != (): raise Unsuitable("For this page, that needs one number in and one number out.")
    a, b = around(P, o)
    try: s = chebyshev(P.f, (a, b))
    except Unresolved as e: raise Unsuitable(f"There is no polynomial that is close enough. {str(e)[0].upper()}{str(e)[1:]}")
    (x0, y0), (x1, y1) = s.extremes()
    if not np.any(s.coeffs): roots = "everywhere"
    else:
        found = s.roots()
        roots = ", ".join(map(number, found[:8])) + (f", and {len(found) - 8} more" if len(found) > 8 else "") if len(found) else "none"
    xs = np.linspace(a, b, 241)
    size = np.abs(s.coeffs)
    result = {"call": f"s = chebyshev({P.label}, ({number(a)}, {number(b)}))", "answer": f"One polynomial of degree {s.degree}",
              "note": f"This is {P.label}, for every {P.names[0]} between {number(a)} and {number(b)}, with about 13 correct digits. {P.label} was called only once. The rest follows from the polynomial.",
              "table": {"columns": ["From the polynomial", ""], "rows": [
                  ["s.integral()", number(s.integral())], ["s.roots()", roots],
                  ["lowest point", f"{number(y0)}, at {P.names[0]} = {number(x0)}"], ["highest point", f"{number(y1)}, at {P.names[0]} = {number(x1)}"]]},
              "plots": [plot(P, xs, line("the polynomial", s(xs), 1), line("its derivative", s.derivative()(xs), 2), y=y)]}
    if s.degree > 3:
        result["plots"].append({"xs": list(range(len(size))), "xLabel": "degree of the term", "log": True, "marker": None,
                                "lines": [line("size of the coefficient", size, 1)]})
    return result

def percent(p): return f"{100 * float(p):.3g}%"

def throw_dice(P, o):
    if not P.is_random: raise Unsuitable("Nothing is random in this program. Let an input be a die, for example: from autodidax.tools.dice import die and x = die(6)")
    try: out = distribution(P.f)(*P.random)
    except ValueError as e: raise Unsuitable(f"This has no answer: {e}")
    result = {"call": f"distribution({P.label})({P.inputs})", "note": "This is exact. No dice were rolled, and nothing was left out."}
    if not isinstance(out, Distribution):
        means = np.vectorize(lambda d: d.mean(), otypes=[float])(out)
        if means.size <= 6: return {**result, "answer": f"On average {describe(means)}"}
        return {**result, "answer": f"{describe(means)}, with a distribution for each number", "pictures": pictures(average=means)}
    ps = out.probabilities
    if set(map(type, ps)) == {bool}:
        return {**result, "answer": f"True, with probability {percent(out(True))}", "table": {"columns": ["Answer", "Probability"], "rows": [[str(v), f"{p} = {percent(p)}"] for v, p in ps.items()]}}
    result["answer"] = f"On average {number(out.mean())}, and most often {number(max(ps, key=ps.get))}"
    result["note"] += f" The standard deviation is {number(out.std())}."
    if len(ps) <= 40:
        result["table"] = {"columns": ["Value", "Probability", ""], "rows": [[number(v), str(p) if len(str(p)) < 30 else number(p), percent(p)] for v, p in ps.items()]}
    if len(ps) > 1: result["plots"] = [{"xs": finite(list(ps)), "xLabel": "result", "bars": True, "marker": None, "lines": [line("probability", list(ps.values()), 1)]}]
    return result

REASONS = {"x - a": ("x − a", "to multiply two secrets"), "y - b": ("y − b", "the same, for the other one"), "x + r": ("x + r", "to round, or to compare"), "the answer": ("the answer", "the only one that means something")}

def shared_secrets(P, o):
    y, n = only_finite(P), int(o["computers"])
    run = secret(P.f, n)
    try: out = np.asarray(run(*P.args))
    except (TypeError, ValueError) as e: raise Unsuitable(f"The computers can’t do this: {e}")
    error = float(np.max(np.abs(np.asarray(out, float) - np.asarray(y, float)), initial=0.))
    hidden = [(reason, np.concatenate([np.ravel(x) for r, x in run.published if r == reason])) for reason in REASONS if any(r == reason for r, _ in run.published)]
    rows = [[*REASONS[reason], f"{len(xs):,}", str(xs[0]) if reason != "the answer" else describe(out.ravel()[0])] for reason, xs in hidden]
    result = {"call": f"secret({P.label}, computers={n})({P.inputs})", "answer": describe(out),
              "note": f"No computer has seen {P.inputs}, or any number on the way. Each of them told the others {run.sent:,} number{'s' if run.sent != 1 else ''}, and all of those are random, except for the answer. "
                      + (f"It is off by {error:.1g}, because of rounding." if error else "It is exact."),
              "table": {"columns": ["What everyone sees", "What it is for", "Numbers", "For example"], "rows": rows},
              "poor": error > 0.01 * max(1., float(np.max(np.abs(np.asarray(y, float)), initial=0.)))}
    x = P.args[0]
    if x.size > 6:
        # the pieces have a much larger range, so give them that of x
        scale = np.max(np.abs(x)) / 2. ** 63
        result["pictures"] = pictures(**{P.names[0]: x}, **{f"what computer {i + 1} has": p.astype(np.int64) * scale for i, p in enumerate(run.pieces[0])})
    return result

INTERPRETERS = {
    # something else instead of numbers
    "value": value, "gradient": gradient, "taylor": taylor_series, "chebyshev": whole_function, "semiring": other_algebra, "ito": random_walk, "dice": throw_dice, "secret": shared_secrets,
    # how wrong is the answer?
    "exact": exact_numbers, "rounding": rounding, "precision": precision, "affine": better_intervals, "uncertainty": uncertainty, "lowrank": low_rank,
    # what is true for all inputs?
    "degree": polynomial_degree, "convexity": convex, "symmetry": symmetries, "same": same, "units": check_units,
    # what does it do?
    "program": program, "cost": cost, "incremental": only_changes,
}

def explain(e):
    """e.g. NameError on line 3: name 'y' is not defined"""
    lines = [frame.lineno for frame in traceback.extract_tb(e.__traceback__) if frame.filename == "<program>"]
    line = e.lineno if isinstance(e, SyntaxError) else lines[-1] if lines else None
    message = e.msg if isinstance(e, SyntaxError) else str(e)
    return f"{type(e).__name__}{f' on line {line}' if line else ''}: {message}"

def explained(P, interpreter, options):
    """What the numbers turn into, and what happens to them in each step"""
    # Some programs run but can't be written down as a jaxpr, such as `if x > 0`. Then leave these out.
    try: S = Steps(P)
    except Exception: return {"steps": None, "carried": None}
    def attempt(make):
        try: return make()
        except Exception: return None
    return {"steps": attempt(lambda: STEPS[interpreter](P, S, options)) if interpreter in STEPS else None,
            "carried": attempt(lambda: carried(P, S, interpreter, options))}

def interpret(code, interpreter, options, of_gradient=False):
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed), np.errstate(all="ignore"):
            P = Program(code, of_gradient)
            result = INTERPRETERS[interpreter](P, options)
            result.update(explained(P, interpreter, options))
    except Unsuitable as e:
        result = {"error": str(e)}
    except Exception as e:
        result = {"error": explain(e)}
    return {**result, "printed": printed.getvalue()[:2000]}
