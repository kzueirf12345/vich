from collections.abc import Callable
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from .cg import cg
from .pcg import pcg
from .test_system import MAX_ITERATIONS, RESIDUAL_TOLERANCE


Preconditioner = Callable[[np.ndarray], np.ndarray]


def benchmark_cg(
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
    prepare: Callable[[csr_matrix], Preconditioner] | None,
) -> tuple[np.ndarray, list[float], float, float]:
    setup_times: list[float] = []
    iteration_times: list[float] = []
    for attempt in range(4):
        start = perf_counter()
        preconditioner = prepare(matrix) if prepare is not None else None
        setup_time = perf_counter() - start if preconditioner is not None else 0.0

        start = perf_counter()
        if preconditioner is None:
            solution, residuals = cg(
                matrix, b, initial_solution, RESIDUAL_TOLERANCE, MAX_ITERATIONS
            )
        else:
            solution, residuals = pcg(
                matrix, b, initial_solution, preconditioner,
                RESIDUAL_TOLERANCE, MAX_ITERATIONS
            )
        iteration_time = perf_counter() - start
        if attempt > 0:
            setup_times.append(setup_time)
            iteration_times.append(iteration_time)

    return solution, residuals, median(setup_times), median(iteration_times)
