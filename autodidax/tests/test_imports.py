import subprocess
import sys

IMPORT_EACH_MODULE_FIRST = """
import importlib, pkgutil, sys, autodidax
has_jax = importlib.util.find_spec("jax") is not None
for module in list(pkgutil.walk_packages(autodidax.__path__, "autodidax.")):
    if ".tests" in module.name or (module.name.endswith(".xla") and not has_jax): continue
    for name in [n for n in sys.modules if n.split(".")[0] == "autodidax"]: del sys.modules[name]
    try: importlib.import_module(module.name)
    except Exception as e: print(module.name, repr(e))
"""

def test_every_module_can_be_imported_first():
    """A circular import only fails for some orders. The other tests happen to use one that works."""
    out = subprocess.run([sys.executable, "-c", IMPORT_EACH_MODULE_FIRST], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout == "", out.stdout + out.stderr
