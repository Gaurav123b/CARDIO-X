"""
Pytest configuration for CARDIO-X test suite.
Ensures headless matplotlib Agg backend and limits BLAS/OpenMP threading
to prevent macOS Cocoa WindowServer and threading deadlocks.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
