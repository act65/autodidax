import itertools as it

import numpy as np

from autodidax.interpreters.exterior import KForm, add, dx, dy, dz, wedge

def coeffs(form): return {k: v for k, v in form.coeffs.items() if v != 0}
def one_form(v): return KForm(dict(zip('xyz', v)))

def test_basis():
    assert coeffs(wedge(dx, dy)) == {'xy': 1.}
    assert coeffs(wedge(dy, dx)) == {'xy': -1.}
    assert wedge(dx, dx).coeffs == {}

def test_sign_of_all_permutations():
    basis = {'x': dx, 'y': dy, 'z': dz}
    for i, j, k in it.permutations(range(3)):
        form = wedge(wedge(basis['xyz'[i]], basis['xyz'[j]]), basis['xyz'[k]])
        assert coeffs(form) == {'xyz': round(np.linalg.det(np.eye(3)[[i, j, k]]))}

def test_wedge_is_cross_product_and_determinant():
    a, b, c = np.random.default_rng(0).normal(size=(3, 3))
    ab = wedge(one_form(a), one_form(b))
    cross = np.cross(a, b)
    np.testing.assert_allclose([ab.coeffs['yz'], -ab.coeffs['xz'], ab.coeffs['xy']], cross)
    np.testing.assert_allclose(wedge(ab, one_form(c)).coeffs['xyz'], np.linalg.det([a, b, c]))

def test_print():
    assert str(add(KForm({'x': 2.}), wedge(dz, dy))) == "2.00 dx - 1.00 dy∧dz"
    assert str(wedge(dx, dx)) == str(add(dx, KForm({'x': -1.}))) == "0"
