import unittest
import numpy as np

from autodidax.core.primitives import sin, cos, mul
from autodidax.utils.prog import typecheck_jaxpr, eval_jaxpr
from autodidax.core.array import ConcreteArray

from autodidax.tools.eval import evalf

class TestEval(unittest.TestCase):
    def test_eval(self):
        @evalf
        def f(x):
            y = sin(x) * 2.0
            z = - y + x
            return z

        print(f(3.0))

    def test_matmul(self):
        # @evalf
        x = sin(np.array([1., 2.]))
        y = np.array([[1., 2.], [3., 4.]])

        z = x @ y

        print(z)