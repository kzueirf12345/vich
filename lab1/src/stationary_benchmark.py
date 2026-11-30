from collections.abc import Callable
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from .test_system import MAX_ITERATIONS, RESIDUAL_TOLERANCE


def benchmark_stationary(
    solve: Callable[..., tuple[np.ndarray, list[float]]],
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
) -> tuple[np.ndarray, list[float], float]:
    parameters = {
        "matrix": matrix,
        "b": b,
        "initial_solution": initial_solution,
        "tolerance": RESIDUAL_TOLERANCE,
        "max_iterations": MAX_ITERATIONS,
    }
    solve(**parameters)
    elapsed_times: list[float] = []
    for _ in range(3):
        start = perf_counter()
        solution, residuals = solve(**parameters)
        elapsed_times.append(perf_counter() - start)
    return solution, residuals, median(elapsed_times)
