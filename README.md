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
| `tools.units` | `units(f)(3. * m, 2. * s)`: check units of measurement |
| `tools.error` | `err(f)`: bounds on the numerical error (interval arithmetic) |
| `tools.variance` | `var(f)`: first order propagation of variance |
| `tools.semiring` | `semiring(f, R)`: evaluate with another + and ×. `tropical(f)` is `semiring(f, MIN_PLUS)` |
| | `same_polynomial(f, g)(*args)`: do two programs compute the same polynomial? |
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