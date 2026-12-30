# Newton’s method | affine exact precision value gradient rounding taylor uncertainty cost program symmetry ito
# x goes to the square root of 2, wherever it starts
def f(x):
    for _ in range(4):
        x = x / 2 + 1 / x
    return x

x = 1.5
