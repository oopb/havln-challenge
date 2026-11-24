"""Episode-scoped mapping from calibrated RGB and depth only."""


def configure_worker_threads():
    """Set defaults before importing NumPy, OpenCV or Open3D in a mapper process."""
    import os
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "OPENCV_FOR_THREADS_NUM"):
        os.environ.setdefault(name, "1")
