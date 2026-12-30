# Chaos | exact value precision cost program gradient taylor degree
# Each step makes an error about twice as large
def f(x):
    for _ in range(60):
        x = 4 * x * (1 - x)
    return x

x = 0.3
