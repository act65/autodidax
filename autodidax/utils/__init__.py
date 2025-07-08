from autodidax.interpreters.jaxprs import Jaxpr
from autodidax.utils.pp import pp_jaxpr

Jaxpr.__repr__ = lambda self: str(pp_jaxpr(self))