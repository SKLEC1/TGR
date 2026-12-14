"""Runtime compatibility aliases for the pinned official YOLOv5 v7.0 code.

NumPy versions that no longer expose ``numpy.trapz`` provide the same
trapezoidal integration operation as ``numpy.trapezoid``. YOLOv5 v7.0 calls
the former while calculating AP after validation. Restoring only this alias
keeps the vendored repository byte-for-byte unchanged and does not alter the
model, data, optimisation, or metric definition.
"""

import numpy as np


if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
