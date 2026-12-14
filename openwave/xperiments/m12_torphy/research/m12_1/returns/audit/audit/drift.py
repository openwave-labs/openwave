"""Per-step norm/constraint drift of the other implementation's stepper vs own, 200 steps, same preparation.
Imports solver/solve.py without running its main (module level only defines constants and functions)."""
import importlib.util
import os
import sys
import numpy as np

here = os.getcwd()
spec = importlib.util.spec_from_file_location("other", os.path.join(here, "solver", "solve.py"))
other = importlib.util.module_from_spec(spec)
spec.loader.exec_module(other)
spec2 = importlib.util.spec_from_file_location("mine", os.path.join(here, "solve.py"))
mine = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(mine)

NS = 200
f, z, A, E = other.prepare()
rb = other.rho_of(z).mean(); n0 = other.rho_of(z).sum()
for n in range(1, NS + 1):
    other.step(z, A, E)
    if n in (1, 10, 50, 100, 200):
        print("other n=%d norm %.3e G %.3e" % (n, other.rho_of(z).sum() / n0 - 1,
                                               np.abs(other.gauss(E, z, rb)).max()))
z, A, E, f = mine.initial()
rb = mine.rho_of(z).mean(); n0 = mine.rho_of(z).sum()
for n in range(1, NS + 1):
    z, A, E = mine.step(z, A, E)
    if n in (1, 10, 50, 100, 200):
        print("mine  n=%d norm %.3e G %.3e" % (n, mine.rho_of(z).sum() / n0 - 1,
                                               np.abs(mine.constraint(E, z, rb)).max()))
