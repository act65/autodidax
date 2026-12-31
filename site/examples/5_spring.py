# Energy of a spring | units degree value gradient rounding uncertainty cost program exact precision affine incremental secret
from autodidax.tools.units import m, s, kg, N

def f(height, spring, mass, g):
    return 0.5 * spring * height**2 + mass * g * height

height, spring, mass, g = 2.0, 5.0, 3.0, 9.8

units = {"height": m, "spring": N / m,
         "mass": kg, "g": m / s**2}
