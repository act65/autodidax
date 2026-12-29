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
- classifier on jaxprs? - is linear, is quadratic program, 
- add support for quaterions?
- pruning
- units! type checking!
- flop counter tracer

What's something silly we could do with this tool?
- 


## Usage

| | |
|---|---|
| `tools.jvp` | `jvp(f, primals, tangents)`, `grad(f)` |
| `tools.vmap` | `vmap(f, in_axes)` |
| `tools.jaxprog` | `make_jaxpr(f, *example_args)` |
| `tools.error` | `err(f)`: bounds on the numerical error (interval arithmetic) |
| `tools.variance` | `var(f)`: first order propagation of variance |
| `tools.tropical` | `tropical(f)`: evaluate in the (min, +) semiring |
| `tools.inverse` | `inverse(f)`: run a jaxpr backwards |
| `interpreters.ito` | `ito_diff(f, (x,), (drift, diffusion))`: Ito's lemma |
| `interpreters.xla` | `jit(f)`. Needs jax |

Use the functions in `core.primitives`, not numpy, inside of `f`. The first three and `jit` compose with each other.

To add a primitive: define it in `core/primitives.py`, add an example to `tests/cases.py`, and run the tests.
They fail until every interpreter has a rule for it.

    pip install -e .[test]
    pytest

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
- reverse mode. (`grad` is forward mode: one jvp per input element, vmapped)
- comparisons other than < and >. (`tracer == x` compares identity, so is silently False)
- `interpreters/fsum.py` (integrals) does not run. What should it compute?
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