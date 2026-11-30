import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from src.CreateSLAE import Grid, GetSLAE
from src.jacobi import jacobi
from src.test_system import (
    GRID_SIZE,
    MAX_ITERATIONS,
    RESIDUAL_TOLERANCE,
    prepare_test_system,
)


def run_jacobi(
    label: str, matrix: csr_matrix, b: np.ndarray, initial_solution: np.ndarray
) -> tuple[np.ndarray, list[float]]:
    start = perf_counter()
    solution, residuals = jacobi(
        matrix, b, initial_solution, RESIDUAL_TOLERANCE, MAX_ITERATIONS
    )
    elapsed = perf_counter() - start

    print(label)
    print(f"  Итерации: {len(residuals) - 1}")
    print(f"  Умножения A на вектор: {len(residuals)}")
    print(f"  Время: {elapsed:.6f} с")
    print(f"  Конечная невязка: {residuals[-1]:.8e}")
    print(f"  Порог достигнут: {residuals[-1] <= RESIDUAL_TOLERANCE}")
    return solution, residuals


def save_residuals(histories: dict[str, list[float]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["system", "iteration", "relative_residual"])
        for system, residuals in histories.items():
            writer.writerows(
                (system, iteration, residual)
                for iteration, residual in enumerate(residuals)
            )


def main() -> None:
    matrix, b, exact_solution, initial_solution = prepare_test_system()
    solution, residuals = run_jacobi(f"Тестовая система, N={GRID_SIZE}", matrix, b, initial_solution)
    relative_error = np.linalg.norm(solution - exact_solution) / np.linalg.norm(exact_solution)
    print(f"  Фактическая относительная погрешность: {relative_error:.8e}")
    print(f"  Отношение погрешности к невязке: {relative_error / residuals[-1]:.2f}")

    for size in (32, 64):
        grid = Grid(size, size)
        matrix, b = GetSLAE(grid)
        _, residuals = run_jacobi(f"H1, N={size}", matrix, b, np.zeros(grid.size))


if __name__ == "__main__":
    main()
