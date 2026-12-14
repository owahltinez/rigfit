"""Rigfit: MuJoCo musculoskeletal forward-dynamics weightlifting simulator and studio renderer."""

import os

# Pin BLAS/OpenMP threads to 1 so parallel solver and pytest workers do not oversubscribe CPU cores
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
