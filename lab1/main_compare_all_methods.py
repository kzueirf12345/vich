import csv
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
from scipy.sparse import csr_matrix

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.CreateSLAE import Grid, GetSLAE
from src.cg_benchmark import benchmark_cg
from src.gauss_seidel import gauss_seidel
from src.jacobi import jacobi
from src.preconditioners import diagonal_preconditioner, ssor_preconditioner
from src.sor import sor
from src.stationary_benchmark import benchmark_stationary
from src.test_system import RESIDUAL_TOLERANCE, estimate_condition_number


def measure_methods(
    matrix: csr_matrix, b: np.ndarray, include_stationary: bool
) -> dict[str, tuple[list[float], int, float, float]]:
    initial_solution = np.zeros_like(b)
    results: dict[str, tuple[list[float], int, float, float]] = {}
    if include_stationary:
        stationary_methods = (
            ("Якоби", jacobi),
            ("Зейдель", partial(gauss_seidel, compiled=True)),
            ("ПВР", partial(sor, omega=1.905)),
        )
        for name, solve in stationary_methods:
            _, residuals, elapsed = benchmark_stationary(solve, matrix, b, initial_solution)
            results[name] = (residuals, len(residuals), 0.0, elapsed)

    cg_methods = (
        ("CG", None),
        ("PCG, D", diagonal_preconditioner),
        ("PCG, SSOR", partial(ssor_preconditioner, omega=1.8)),
    )
    for name, prepare in cg_methods:
        _, residuals, setup_time, elapsed = benchmark_cg(matrix, b, initial_solution, prepare)
        matvecs = 2 * len(residuals) - 1
        results[name] = (residuals, matvecs, setup_time, elapsed)
    return results


def has_stagnation(residuals: list[float]) -> bool:
    window = 100
    best_residuals = np.minimum.accumulate(residuals)
    before = best_residuals[:-window]
    after = best_residuals[window:]
    return bool(np.any((after > RESIDUAL_TOLERANCE) & (after >= 0.99 * before)))


def plot_residuals(
    histories: dict[str, list[float]], size: int, colors: dict[str, str], path: Path
) -> None:
    figure, axes = plt.subplots(figsize=(6, 4))
    for name, residuals in histories.items():
        axes.semilogy(range(len(residuals)), residuals, label=name, color=colors[name])
    axes.set_xscale("symlog", linthresh=10)
    axes.axhline(RESIDUAL_TOLERANCE, color="gray", linestyle="--", label="Порог")
    axes.set_title(f"H1, N={size}")
    axes.set_xlabel("Номер итерации")
    axes.set_ylabel("Истинная относительная невязка")
    axes.grid(True, which="both", alpha=0.35)
    axes.legend()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_iteration_counts(counts: dict[str, dict[int, int]], colors: dict[str, str], path: Path) -> None:
    figure, axes = plt.subplots(figsize=(6, 4))
    for method, grid_counts in counts.items():
        axes.semilogy(list(grid_counts), list(grid_counts.values()), marker="o",
                      label=method, color=colors[method])
    axes.set_xticks((32, 64, 128))
    axes.set_xlabel("Размер сетки N")
    axes.set_ylabel("Число итераций до порога")
    axes.grid(True, which="both", alpha=0.35)
    axes.legend()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    directory = Path(__file__).resolve().parent
    rows: list[dict[str, int | float | str | bool]] = []
    counts: dict[str, dict[int, int]] = {}
    colors: dict[str, str] = {}
    for size in (32, 64, 128):
        matrix, b = GetSLAE(Grid(size, size))
        _, _, condition_number = estimate_condition_number(matrix)
        results = measure_methods(matrix, b, include_stationary=size <= 64)
        csr_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        print(f"H1, N={size}: κ₂(A) ≈ {condition_number:.2f}")

        histories: dict[str, list[float]] = {}
        for method, (residuals, matvecs, setup_time, iteration_time) in results.items():
            histories[method] = residuals
            if method not in colors:
                colors[method] = f"C{len(colors)}"
            iterations = len(residuals) - 1
            residual = residuals[-1]
            converged = residual <= RESIDUAL_TOLERANCE
            stagnated = has_stagnation(residuals)
            total_time = setup_time + iteration_time
            if converged:
                counts.setdefault(method, {})[size] = iterations
            rows.append({
                "grid_size": size,
                "system_size": matrix.shape[0],
                "nnz": matrix.nnz,
                "csr_bytes": csr_bytes,
                "condition_number": condition_number,
                "method": method,
                "iterations": iterations,
                "matvecs": matvecs,
                "setup_time_s": setup_time,
                "iteration_time_s": iteration_time,
                "total_time_s": total_time,
                "residual_tolerance": RESIDUAL_TOLERANCE,
                "true_relative_residual": residual,
                "converged": converged,
                "stagnated": stagnated,
            })
            print(f"  {method}: {iterations} ит., {matvecs} умножений Ax, "
                  f"{total_time:.6f} с, невязка {residual:.8e}, "
                  f"порог: {'да' if converged else 'нет'}, стагнация: {'да' if stagnated else 'нет'}")
        plot_residuals(histories, size, colors, directory / f"all_methods_residuals_N{size}.pdf")

    plot_iteration_counts(counts, colors, directory / "all_methods_iterations.pdf")
    with (directory / "all_methods_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
