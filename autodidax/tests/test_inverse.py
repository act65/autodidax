import numpy as np
import pytest

from autodidax.core.primitives import exp, log, sin
from autodidax.tools.inverse import inverse

c = np.array([2., 3.])

@pytest.mark.parametrize("f", [
    exp, log, lambda x: -x,
    lambda x: x + c, lambda x: c + x, lambda x: x - c, lambda x: c - x,
    lambda x: x * c, lambda x: c * x, lambda x: x / c, lambda x: c / x,
    lambda x: log(exp(x * 2. + 1.) / (c * sin(1.))) - c,
])
def test_round_trip(f):
    x = np.array([0.7, 1.9])
    np.testing.assert_allclose(inverse(f)(f(x)), x)

def test_not_invertible():
    with pytest.raises(NotImplementedError, match="registered"):
        inverse(sin)(0.5)
    with pytest.raises(NotImplementedError, match="more than once"):
        inverse(lambda x: x + x)(1.)
    with pytest.raises(ValueError, match="constant"):
        inverse(lambda x: 1.)(1.)
