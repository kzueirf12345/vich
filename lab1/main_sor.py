import csv
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
from scipy.sparse import csr_matrix

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.CreateSLAE import Grid, GetSLAE
from src.gauss_seidel import gauss_seidel
from src.sor import sor
from src.test_system import GRID_SIZE, MAX_ITERATIONS, RESIDUAL_TOLERANCE, prepare_test_system


def check_omega_one(
    matrix: csr_matrix, b: np.ndarray, initial_solution: np.ndarray
) -> None:
    solution, residuals = sor(
        matrix, b, initial_solution, 1.0, RESIDUAL_TOLERANCE, MAX_ITERATIONS
    )
    seidel_solution, seidel_residuals = gauss_seidel(
        matrix, b, initial_solution, RESIDUAL_TOLERANCE, MAX_ITERATIONS, compiled=True
    )
    np.testing.assert_allclose(solution, seidel_solution, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(residuals, seidel_residuals, rtol=1e-12, atol=1e-14)
    difference = np.max(np.abs(solution - seidel_solution))
    print(f"Проверка ω=1: {len(residuals) - 1} итераций, "
          f"максимальное отличие от Зейделя {difference:.3e}")


def timed_sor(
    matrix: csr_matrix, b: np.ndarray, initial_solution: np.ndarray, omega: float
) -> tuple[np.ndarray, list[float], float]:
    start = perf_counter()
    solution, residuals = sor(
        matrix, b, initial_solution, omega, RESIDUAL_TOLERANCE, MAX_ITERATIONS
    )
    return solution, residuals, perf_counter() - start


def show_run(omega: float, iterations: int, elapsed: float, residual: float) -> None:
    converged = "да" if residual <= RESIDUAL_TOLERANCE else "нет"
    print(f"ω={omega:.3f}: итерации {iterations}, умножения Ax {iterations + 1}, "
          f"время {elapsed:.6f} с, невязка {residual:.8e}, порог достигнут: {converged}")


def check_test_system() -> None:
    matrix, b, exact_solution, initial_solution = prepare_test_system()
    print(f"Тестовая система, N={GRID_SIZE}")
    check_omega_one(matrix, b, initial_solution)

    omega = 1.5
    solution, residuals, elapsed = timed_sor(matrix, b, initial_solution, omega)
    residual = residuals[-1]
    show_run(omega, len(residuals) - 1, elapsed, residual)
    relative_error = np.linalg.norm(solution - exact_solution) / np.linalg.norm(exact_solution)
    print(f"Относительная погрешность: {relative_error:.8e}")
    if residual > 0:
        print(f"Отношение погрешности к невязке: {relative_error / residual:.2f}")


def scan_parameters(
    matrix: csr_matrix, b: np.ndarray, parameters: list[float]
) -> dict[float, tuple[int, float, float]]:
    initial_solution = np.zeros_like(b)
    results: dict[float, tuple[int, float, float]] = {}
    for omega in parameters:
        _, residuals, elapsed = timed_sor(matrix, b, initial_solution, omega)
        iterations = len(residuals) - 1
        residual = residuals[-1]
        results[omega] = (iterations, elapsed, residual)
        show_run(omega, iterations, elapsed, residual)
    return results


def best_parameter(results: dict[float, tuple[int, float, float]]) -> float:
    candidates = [
        (iterations, omega)
        for omega, (iterations, _, residual) in results.items()
        if residual <= RESIDUAL_TOLERANCE
    ]
    if not candidates:
        raise RuntimeError("Ни одно значение ω не достигло порога невязки")
    return min(candidates)[1]


def save_scan(
    results: dict[float, tuple[int, float, float]], directory: Path
) -> None:
    rows = sorted(results.items())
    with (directory / "sor_scan.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["omega", "iterations", "time_s", "relative_residual", "converged"])
        for omega, (iterations, elapsed, residual) in rows:
            writer.writerow([omega, iterations, elapsed, residual, residual <= RESIDUAL_TOLERANCE])

    figure, axes = plt.subplots(figsize=(7, 4))
    converged = [(omega, row[0]) for omega, row in rows if row[2] <= RESIDUAL_TOLERANCE]
    failed = [(omega, row[0]) for omega, row in rows if row[2] > RESIDUAL_TOLERANCE]
    axes.semilogy(*zip(*converged), marker="o", markersize=3, label="Порог достигнут")
    if failed:
        axes.semilogy(*zip(*failed), "x", label="Порог не достигнут")
    axes.set_xlabel(r"Параметр релаксации $\omega$")
    axes.set_ylabel("Число итераций")
    axes.set_title("ПВР, N=64")
    axes.grid(True, which="both", alpha=0.4)
    axes.legend()
    figure.savefig(directory / "sor_iterations.pdf", bbox_inches="tight")
    plt.close(figure)


def scan_h1_parameters() -> float:
    matrix, b = GetSLAE(Grid(64, 64))
    coarse_parameters = [tick / 1000 for tick in range(1000, 2000, 100)] + [1.95]
    print("\nH1, N=64: грубый поиск")
    coarse_results = scan_parameters(matrix, b, coarse_parameters)
    coarse_best = best_parameter(coarse_results)
    print(f"Лучший параметр грубого поиска: ω={coarse_best:.3f}")

    center = round(1000 * coarse_best)
    fine_ticks = range(max(1000, center - 50), min(1950, center + 50) + 1, 5)
    fine_parameters = [tick / 1000 for tick in fine_ticks if tick / 1000 not in coarse_results]
    print("\nH1, N=64: уточнение с шагом 0.005")
    results = coarse_results | scan_parameters(matrix, b, fine_parameters)
    omega = best_parameter(results)
    print(f"Наилучший среди проверенных: ω={omega:.3f}, итераций: {results[omega][0]}")
    save_scan(results, Path(__file__).resolve().parent)
    return omega


def main() -> None:
    check_test_system()
    omega = scan_h1_parameters()
    for size in (32, 64):
        matrix, b = GetSLAE(Grid(size, size))
        _, residuals, elapsed = timed_sor(matrix, b, np.zeros_like(b), omega)
        print(f"\nH1, N={size}, выбранное ω")
        show_run(omega, len(residuals) - 1, elapsed, residuals[-1])


if __name__ == "__main__":
    main()
