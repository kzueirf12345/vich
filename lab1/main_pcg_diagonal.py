from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from src.CreateSLAE import Grid, GetSLAE
from src.cg import cg
from src.pcg import pcg
from src.preconditioners import diagonal_preconditioner
from src.test_system import GRID_SIZE, MAX_ITERATIONS, RESIDUAL_TOLERANCE, prepare_test_system


def show_metrics(
    method: str,
    residuals: list[float],
    elapsed: float,
    setup_time: float,
) -> None:
    iterations = len(residuals) - 1
    residual = residuals[-1]
    converged = "да" if residual <= RESIDUAL_TOLERANCE else "нет"
    print(f"{method}: итерации {iterations}, умножения на A {1 + 2 * iterations}")
    print(f"  Подготовка {setup_time:.8f} с, решение {elapsed:.6f} с")
    print(f"  Конечная невязка {residual:.8e}, порог достигнут: {converged}")


def compare_methods(
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
    exact_solution: np.ndarray | None = None,
) -> None:
    preconditioner = diagonal_preconditioner(matrix)
    pcg(matrix, b, initial_solution, preconditioner, RESIDUAL_TOLERANCE, MAX_ITERATIONS)
    cg(matrix, b, initial_solution, RESIDUAL_TOLERANCE, MAX_ITERATIONS)

    setup_times: list[float] = []
    pcg_times: list[float] = []
    cg_times: list[float] = []
    for _ in range(3):
        start = perf_counter()
        preconditioner = diagonal_preconditioner(matrix)
        setup_times.append(perf_counter() - start)

        start = perf_counter()
        pcg_solution, pcg_residuals = pcg(
            matrix, b, initial_solution, preconditioner, RESIDUAL_TOLERANCE, MAX_ITERATIONS
        )
        pcg_times.append(perf_counter() - start)

        start = perf_counter()
        cg_solution, cg_residuals = cg(
            matrix, b, initial_solution, RESIDUAL_TOLERANCE, MAX_ITERATIONS
        )
        cg_times.append(perf_counter() - start)

    memory_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    print(f"Размер: {matrix.shape[0]} × {matrix.shape[1]}, ненулевых: {matrix.nnz}")
    print(f"Память CSR: {memory_bytes} байт")
    show_metrics("CG", cg_residuals, median(cg_times), 0.0)
    show_metrics("PCG, P=D", pcg_residuals, median(pcg_times), median(setup_times))

    if exact_solution is not None:
        exact_norm = np.linalg.norm(exact_solution)
        cg_error = np.linalg.norm(cg_solution - exact_solution) / exact_norm
        pcg_error = np.linalg.norm(pcg_solution - exact_solution) / exact_norm
        print(f"Фактическая относительная погрешность CG: {cg_error:.8e}")
        print(f"Фактическая относительная погрешность PCG: {pcg_error:.8e}")


def main() -> None:
    matrix, b, exact_solution, initial_solution = prepare_test_system()
    print(f"Тестовая система, N={GRID_SIZE}")
    compare_methods(matrix, b, initial_solution, exact_solution)

    for size in (32, 64, 128):
        matrix, b = GetSLAE(Grid(size, size))
        print(f"\nH1, N={size}")
        compare_methods(matrix, b, np.zeros_like(b))


if __name__ == "__main__":
    main()
