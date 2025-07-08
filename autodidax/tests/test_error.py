import unittest
import numpy as np

from autodidax.core.primitives import sin, cos, mul
from autodidax.utils.prog import typecheck_jaxpr, eval_jaxpr
from autodidax.core.array import ConcreteArray

from autodidax.tools.vmap import vmap
from autodidax.tools.jvp import jvp
from autodidax.tools.jaxprog import make_jaxpr, make_jaxpr_v1
from autodidax.interpreters.xla import jit
from autodidax.tools.error import err_v1, err

class TestError(unittest.TestCase):
    def test_err(self):
        t = np.float32
        k = np.array(20, dtype=t)
        pi = np.array(np.pi, dtype=t)
        @err
        def f(x):
            y = x * k
            for _ in range(20):
                y += k * pi
            return y / k

        x = np.array(1, dtype=t)
        (y,), ((lb, ub),) = f(x)
        print(y)
        print(lb, ub, ub-lb)
