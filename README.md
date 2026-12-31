The core of jax is !?!

The ability to overload functions.
To trace a series of function applications and carry through extra info?
About grads.

What else might we want to propagate / alter.
- Computational complexity info? Memory / time useage?
- Integral info?
- Confidence intervals? Or tolerances? Numerical error?
- Probability chain rule?
- Determinant?
- Variance?
- for linalg ops. a low rank / sketch / _streaming_ option?!
- tensornetworks!
- convert jaxpr to symbolic expression?
- convert jaxpr into picture?
- add support for quaterions?
- pruning

What's something silly we could do with this tool?
- 


## Usage

| | |
|---|---|
| `tools.vjp` | `grad(f)`, `vjp(f, *primals)`, `linearize`, `value_and_grad`, `jacrev`, `hessian`: reverse mode |
| `tools.jvp` | `jvp(f, primals, tangents)`, `jacfwd(f)`: forward mode |
| `tools.vmap` | `vmap(f, in_axes)` |
| `tools.jaxprog` | `make_jaxpr(f, *example_args)` |
| `tools.taylor` | `taylor(f, order)`, `derivatives(f, order)`, `jet(f, *series)`: truncated power series |
| `tools.analysis` | `flops(f)`: count operations. `degree(f)`: is it linear, quadratic, ...? Without running it |
| | `convexity(f)`: prove that `f` is convex or concave. `symmetry(f)`: even, odd, homogeneous, or unchanged when you reorder the input? |
| `tools.units` | `units(f)(3. * m, 2. * s)`: check units of measurement |
| `tools.error` | `err(f)`: bounds on the numerical error (interval arithmetic) |
| `tools.affine` | `affine(f, radius)`: the same, but it remembers where each error came from. So `x - x` is exactly 0 |
| `tools.precision` | `low_precision(f, FLOAT16)`: round after every operation. `blame(f, FLOAT16)`: which operation ruins the answer? |
| `tools.exact` | `exact(f)`: real numbers without rounding errors, with as many digits as you ask for |
| `tools.chebyshev` | `chebyshev(f, (a, b))`: run `f` for every `x` at once. Then integrate it, or find its roots |
| `tools.incremental` | `incremental(f)`: call it again, and only what depends on the changes is computed. For one of n terms in a sum, that is log₂(n) additions |
| `tools.variance` | `var(f)`: first order propagation of variance |
| `tools.semiring` | `semiring(f, R)`: evaluate with another + and ×. `tropical(f)` is `semiring(f, MIN_PLUS)` |
| | `same_polynomial(f, g)(*args)`: do two programs compute the same polynomial? |
| `tools.dice` | `distribution(f)(roll(4))`: the exact distribution of the output, if the inputs are random |
| `tools.secret` | `secret(f, computers=3)`: compute with numbers that are cut into random pieces, so that no computer knows them. A simulation, not for real secrets |
| `tools.lowrank` | `lowrank(f, rank)`: replace every matrix by a low rank approximation, and bound the error |
| `tools.inverse` | `inverse(f)`: run a jaxpr backwards |
| `interpreters.ito` | `ito_diff(f, (x,), (drift, diffusion))`: Ito's lemma |
| `interpreters.xla` | `jit(f)`. Needs jax |

Use the functions in `core.primitives`, not numpy, inside of `f`. `grad`, `jvp`, `vmap`, `make_jaxpr` and `jit` compose with each other.
(`jit` does not work inside of the others, except for `tools.analysis`.)

A favourite: in tropical algebra a matrix power gives the lengths of shortest paths, and its gradient is the path.

```python
import numpy as np
from autodidax.tools.semiring import tropical
from autodidax.tools.vjp import grad

inf = np.inf
W = np.array([[0., 1., 5., inf],   # W[i, j] is the length of the edge from i to j
              [inf, 0., 1., 7.],
              [inf, inf, 0., 2.],
              [inf, inf, inf, 0.]])
start, end = np.array([0., inf, inf, inf]), np.array([inf, inf, inf, 0.])

length = tropical(lambda W: start @ (W @ W @ W) @ end)
length(W)        # 4.0
grad(length)(W)  # 1 for the edges 0 -> 1 -> 2 -> 3, and 0 for the others
```

Other semirings answer other questions about the same program:

| | the program above, with `W` and `start`, `end` in the semiring, gives |
|---|---|
| `REAL` | the number of paths (if the edges are 1) |
| `MIN_PLUS` | the length of the shortest path |
| `SOFTMIN(temperature)` | in between those two. Its gradient is the probability of each edge |
| `MAX_TIMES` | the probability of the most likely path |
| `BOOLEAN` | whether there is a path |
| `POLYNOMIALS` | a polynomial with a term for every path (see `variables`) |
| `INTEGERS_MOD(p)` | exact arithmetic. This is what `same_polynomial` uses |

`lowrank` returns the approximation together with a bound on how wrong it is:

```python
from autodidax.core.primitives import sin
from autodidax.tools.lowrank import lowrank

A = np.exp(-np.subtract.outer(np.linspace(0, 3, 200), np.linspace(0, 3, 200)) ** 2)
out = lowrank(lambda A: sin(A @ A / 50.), 5)(A)
out          # Approx(float64[200,200], rank 5, error <= 2.5). It is really 0.31
out.value    # the matrix
```

To add a primitive: define it in `core/primitives.py`, add an example to `tests/cases.py`, and run the tests.
They fail until every interpreter has a rule for it.

    pip install -e .[test]
    pytest

## What can you know about a program?

```python
import numpy as np
from autodidax.core.primitives import cos, exp, log, reduce_sum, sin
from autodidax.tools.affine import affine
from autodidax.tools.analysis import convexity, symmetry
from autodidax.tools.chebyshev import chebyshev
from autodidax.tools.exact import exact
from autodidax.tools.incremental import incremental
from autodidax.tools.precision import FLOAT16, blame, low_precision

# proofs, that hold for all inputs
X = np.random.default_rng(0).normal(size=(20, 3))
str(convexity(lambda w: reduce_sum(log(1. + exp(X @ w))))(np.zeros(3)))   # 'convex'
str(symmetry(lambda x: sin(x) * x ** 2)(1.))                              # 'odd'

# (1 - cos(x)) / x^2 is close to 0.5
f = lambda x: (1. - cos(x)) / x ** 2
f(1e-8)                             # 0.0
exact(f)(1e-8).decimals(30)         # '0.499999999999999995833333333333'
low_precision(f, FLOAT16)(0.05)     # 0.586
max(blame(f, FLOAT16)(0.05), key=lambda b: b.alone).operation   # 'cos'

# Newton's method ends up at the square root of 2, for every start between 1.2 and 1.8
def newton(x):
    for _ in range(4): x = x / 2. + 1. / x
    return x
affine(newton, radius=0.3)(1.5)[1]  # (1.4142135623729402, 1.4142135623735468)

# one run, for every x between 0 and 10
s = chebyshev(lambda x: sin(x) * exp(-x / 5.), (0, 10))
s.integral(), s.roots()             # 1.0849, and [0, 3.1416, 6.2832, 9.4248]

run = incremental(lambda x: reduce_sum(sin(x @ X.T), 1))
x = np.ones((100, 3))
run(x)
x[7] = 0.
run(x)
run.operations, run.total           # 139, instead of 13900
```

These can also be applied to `grad(f)`. The other way around does not work for those that compute with something
other than numpy (`exact`, `affine`, `low_precision`, `chebyshev`, `lowrank` and `err`). They have to be the innermost.

## Experiments

`experiments/integrals` trains networks through their integrals, with `tools.chebyshev`, an adaptive rule and fixed quadrature.
For example `python -m experiments.integrals.density 0`. The results are in `experiments/integrals/results`.

## Site

A page where you can play with the interpreters. It runs this package in the browser, with [Pyodide](https://pyodide.org).

    python site/build.py
    python -m http.server -d _site

The examples are the files in `site/examples`, and `tests/test_site.py` applies every interpreter to all of them. To publish it on GitHub Pages: set
Settings > Pages > Source to "GitHub Actions", and run the `site` workflow by hand.

questions;

- why implement jit as a higher order primitive instead of an interpreter?
- what alternatives are there to using tracers to build jaxprs?


## TODOs

- support capture of control flow
- try implementing [RANDOMIZED AUTOMATIC DIFFERENTIATION](https://arxiv.org/abs/2007.10412)
- implement some implicit differentiation fns
- implement AD for some linalg ops
- https://github.com/dfm/extending-jax
- Automatic Differentiation: Inverse Accumulation Mode https://arxiv.org/pdf/2411.18786
- comparisons other than < and >. (`tracer == x` compares identity, so is silently False)
- could be nice to explore alternatives to jaxpr?

## numerical error and uncertainty

Can use np.nextafter to calculate upper and lower bounds on numerical error. Can then propagate these through the computation graph.

> uncertainty regularly arises solely from the lack of information inherent in the
solution of an “intractable” problem: A quadrature method, for example, has access only to finitely
many function values of the integrand; an exact answer would, in principle, require infinitely many
such numbers

refs

- 


***

http://theoryandpractice.org/intro-exp-phys-book/error-propagation/error_propagation_with_jax.html

Propagating variances through the computation graph.

## probability chain rule

Trace the log det of the jacobian of the transformation.

Can just take log det of jac(f). But this is more expensive?

(can we also trace changes to entropy?)



## variance

https://en.wikipedia.org/wiki/Propagation_of_uncertainty

main q. can we just take grads and work out later?

$$
z = f(x, y) \\
\sigma_z \approx \mid \nabla f \mid^2 \sigma_x^2 + \mid \nabla f \mid^2 \sigma_y^2 + 2 \frac{\partial f}{\partial x} \frac{\partial f}{\partial y} \sigma_{xy}
$$