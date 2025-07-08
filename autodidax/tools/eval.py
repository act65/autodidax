from autodidax.core.tracer import MainTrace, trace_stack, new_main
from autodidax.interpreters.eval import EvalTrace

def evalf(fun):
    def evalf_wrapper(*args):
        with new_main(EvalTrace, None):
            return fun(*args)
    return evalf_wrapper