from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib
import numpy as np
from scipy.sparse import csr_matrix

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.CreateSLAE import Grid, GetSLAE
from src.gauss_seidel import gauss_seidel
from src.jacobi import jacobi
from src.sor import sor
from src.test_system import GRID_SIZE, MAX_ITERATIONS, RESIDUAL_TOLERANCE, prepare_test_system


def compare_methods(
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
    omega: float,
    exact_solution: np.ndarray | None = None,
) -> dict[str, list[float]]:
    methods = (
        ("Якоби", jacobi),
        ("Зейдель (njit)", partial(gauss_seidel, compiled=True)),
        (f"ПВР (ω={omega:g})", partial(sor, omega=omega)),
    )
    parameters = {
        "matrix": matrix,
        "b": b,
        "initial_solution": initial_solution,
        "tolerance": RESIDUAL_TOLERANCE,
        "max_iterations": MAX_ITERATIONS,
    }
    histories: dict[str, list[float]] = {}
    for name, solve in methods:
        solve(**parameters)
        elapsed_times: list[float] = []
        for _ in range(3):
            start = perf_counter()
            solution, residuals = solve(**parameters)
            elapsed_times.append(perf_counter() - start)

        histories[name] = residuals
        iterations = len(residuals) - 1
        residual = residuals[-1]
        converged = "да" if residual <= RESIDUAL_TOLERANCE else "нет"
        print(f"{name}: итерации {iterations}, умножения Ax {iterations + 1}, "
              f"время {median(elapsed_times):.6f} с, невязка {residual:.8e}, "
              f"порог достигнут: {converged}")
        if exact_solution is not None:
            error = np.linalg.norm(solution - exact_solution) / np.linalg.norm(exact_solution)
            print(f"  Фактическая относительная погрешность: {error:.8e}")
    return histories


def plot_residuals(histories: dict[str, list[float]], size: int, directory: Path) -> None:
    figure, axes = plt.subplots(figsize=(6, 4))
    for name, residuals in histories.items():
        axes.semilogy(range(len(residuals)), residuals, label=name)
    axes.axhline(RESIDUAL_TOLERANCE, color="gray", linestyle="--", label="Порог")
    axes.set_title(f"N={size}")
    axes.set_xlabel("Номер итерации")
    axes.set_ylabel("Относительная невязка")
    axes.grid(True, which="both", alpha=0.35)
    axes.legend()
    figure.savefig(directory / f"stationary_methods_check_N{size}.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    matrix, b, exact_solution, initial_solution = prepare_test_system()
    print(f"Тестовая система, N={GRID_SIZE}")
    compare_methods(matrix, b, initial_solution, omega=1.5, exact_solution=exact_solution)

    directory = Path(__file__).resolve().parent
    for size in (32, 64):
        matrix, b = GetSLAE(Grid(size, size))
        print(f"\nH1, N={size}")
        histories = compare_methods(matrix, b, np.zeros_like(b), omega=1.905)
        plot_residuals(histories, size, directory)


if __name__ == "__main__":
    main()
