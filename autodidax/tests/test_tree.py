
    # def test_tree_grad(self):
    #     def f(x):
    #         y = sin(x) * 2.
    #         z = - y + x
    #         return {'hi': z, 'there': [x, y]}

    #     x, xdot = 3., 1.
    #     y, ydot = jvp(f, (x,), (xdot,))
    #     print(y)
    #     print(ydot)

    #     def f(inputs):
    #         x = inputs['x']
    #         y = sin(x) * 2.
    #         z = - y + x
    #         return z
        
    #     x = {'x': 3.0}
    #     dx = {'x': 1.0}
    #     y, sin_deriv_at_3 = jvp(f, (x,), (dx,))
    #     print(sin_deriv_at_3)
    #     print(cos(3.0))

   