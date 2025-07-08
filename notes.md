https://okmij.org/ftp/tagless-final/index.html
https://colab.research.google.com/github/jax-ml/jax/blob/main/docs/autodidax.ipynb#scrollTo=3xJK2zJhD4IF

- aval is the core value that tracer wraps



so if we are using two interpreters (say, vmap and eval) then we send two separate tracers through the computation graph?

if one tracer doesnt have a 


other bits of jax to look at:

- https://github.com/jax-ml/jax/blob/main/docs/notebooks/autodiff_remat.ipynb
- pallas https://jax.readthedocs.io/en/latest/pallas/index.html
- Custom PyTrees



When we eval the jaxpr, we are binding the Primitivies to the evaluation rules. (even though we have binded them elsewhere in the code)