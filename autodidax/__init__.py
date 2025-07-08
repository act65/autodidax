from autodidax.core.tracer import MainTrace, trace_stack
from autodidax.interpreters.eval import EvalTrace

trace_stack.append(MainTrace(0, EvalTrace, None))  # special bottom of the stack