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
- 

What's something silly we could do with this tool?
- 



questions;

- why implement jit as a higher order primitive instead of an interpreter?
- what alternatives are there to using tracers to build jaxprs?


## TODOs

- support capture of control flow
- try implementing [RANDOMIZED AUTOMATIC DIFFERENTIATION](https://arxiv.org/abs/2007.10412)
- mess around w tropical algebra
- implement some implicit differentiation fns
- implement AD for some linalg ops
- test higher order diff
- https://github.com/dfm/extending-jax
- Automatic Differentiation: Inverse Accumulation Mode https://arxiv.org/pdf/2411.18786
- add support for;
    - -, __sub__, __rsub__,
    - /, __truediv__, __rtruediv__,
    - **, __pow__, __rpow__, 
    - @, __matmul__, __rmatmul__, 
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