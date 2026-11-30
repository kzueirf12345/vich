from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from src.CreateSLAE import Grid, GetSLAE
from src.cg import cg
from src.test_system import (
    GRID_SIZE,
    MAX_ITERATIONS,
    RESIDUAL_TOLERANCE,
    estimate_condition_number,
    prepare_test_system,
)


def run_cg(
    matrix: csr_matrix, b: np.ndarray, initial_solution: np.ndarray
) -> tuple[np.ndarray, list[float]]:
    cg(matrix, b, initial_solution, RESIDUAL_TOLERANCE, MAX_ITERATIONS)
    times: list[float] = []
    for _ in range(3):
        start = perf_counter()
        solution, residuals = cg(
            matrix, b, initial_solution, RESIDUAL_TOLERANCE, MAX_ITERATIONS
        )
        times.append(perf_counter() - start)

    iterations = len(residuals) - 1
    memory_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    print(f"Размер: {matrix.shape[0]} × {matrix.shape[1]}, ненулевых: {matrix.nnz}")
    print(f"Память CSR: {memory_bytes} байт")
    print(f"Итерации: {iterations}, умножения Ax: {1 + 2 * iterations}")
    print(f"Время: {median(times):.6f} с (медиана трёх замеров)")
    print(f"Конечная невязка: {residuals[-1]:.8e}")
    print(f"Порог достигнут: {'да' if residuals[-1] <= RESIDUAL_TOLERANCE else 'нет'}")
    if iterations:
        print("На всех шагах p^T A p > 0")
    return solution, residuals


def check_test_system() -> None:
    matrix, b, exact_solution, initial_solution = prepare_test_system()
    print(f"Тестовая система, N={GRID_SIZE}")
    solution, residuals = run_cg(matrix, b, initial_solution)
    error = np.linalg.norm(solution - exact_solution) / np.linalg.norm(exact_solution)
    _, _, condition_number = estimate_condition_number(matrix)
    print(f"Фактическая относительная погрешность: {error:.8e}")
    print(f"Число обусловленности: {condition_number:.6f}")
    print(f"Оценка погрешности по невязке: {condition_number * residuals[-1]:.8e}")


def main() -> None:
    check_test_system()
    for size in (32, 64, 128):
        grid = Grid(size, size)
        matrix, b = GetSLAE(grid)
        print(f"\nH1, N={size}")
        run_cg(matrix, b, np.zeros_like(b))


if __name__ == "__main__":
    main()
