from functools import partial
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from src.CreateSLAE import Grid, GetSLAE
from src.gauss_seidel import gauss_seidel, gauss_seidel_triangular
from src.jacobi import jacobi
from src.test_system import GRID_SIZE, MAX_ITERATIONS, RESIDUAL_TOLERANCE, prepare_test_system


def show_metrics(method: str, residuals: list[float], elapsed: float) -> None:
    print(f"  {method}:")
    print(f"    Итерации: {len(residuals) - 1}")
    print(f"    Полные умножения A на вектор: {len(residuals)}")
    print(f"    Время: {elapsed:.6f} с")
    print(f"    Конечная невязка: {residuals[-1]:.8e}")
    print(f"    Порог достигнут: {residuals[-1] <= RESIDUAL_TOLERANCE}")


def compare_methods(
    label: str,
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
    exact_solution: np.ndarray | None = None,
) -> None:
    methods = (
        ("Якоби", jacobi),
        ("Зейдель, Python", gauss_seidel),
        ("Зейдель, Numba", partial(gauss_seidel, compiled=True)),
        ("Зейдель, SciPy", gauss_seidel_triangular),
    )
    print(label)
    for name, solve in methods:
        start = perf_counter()
        solution, residuals = solve(
            matrix, b, initial_solution, RESIDUAL_TOLERANCE, MAX_ITERATIONS
        )
        elapsed = perf_counter() - start
        show_metrics(name, residuals, elapsed)
        if solve is gauss_seidel_triangular:
            print(f"    Умножения U на вектор: {len(residuals) - 1}")
        if exact_solution is not None:
            show_error(name, solution, exact_solution, residuals[-1])


def show_error(
    method: str, solution: np.ndarray, exact_solution: np.ndarray, residual: float
) -> None:
    error = np.linalg.norm(solution - exact_solution) / np.linalg.norm(exact_solution)
    print(f"  {method}: относительная погрешность {error:.8e}")
    if residual > 0:
        print(f"    Отношение погрешности к невязке: {error / residual:.2f}")


def main() -> None:
    matrix, b, exact_solution, initial_solution = prepare_test_system()
    start = perf_counter()
    gauss_seidel(
        matrix, b, initial_solution, RESIDUAL_TOLERANCE, MAX_ITERATIONS, compiled=True
    )
    cold_time = perf_counter() - start
    print(f"Первый запуск Numba на тестовой системе с компиляцией: {cold_time:.6f} с")

    compare_methods(
        f"Тестовая система, N={GRID_SIZE}", matrix, b, initial_solution, exact_solution
    )

    for size in (32, 64):
        grid = Grid(size, size)
        matrix, b = GetSLAE(grid)
        compare_methods(f"H1, N={size}", matrix, b, np.zeros(grid.size))


if __name__ == "__main__":
    main()
