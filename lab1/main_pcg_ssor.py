from functools import partial
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from src.CreateSLAE import Grid, GetSLAE
from src.cg import cg
from src.pcg import pcg
from src.preconditioners import diagonal_preconditioner, ssor_preconditioner
from src.test_system import GRID_SIZE, MAX_ITERATIONS, RESIDUAL_TOLERANCE, prepare_test_system


def choose_omega() -> float:
    matrix, b = GetSLAE(Grid(64, 64))
    initial_solution = np.zeros_like(b)
    candidates: list[tuple[int, float]] = []
    print("Подбор параметра SSOR: H1, N=64")
    for omega in (1.0, 1.2, 1.4, 1.6, 1.8, 1.9):
        preconditioner = ssor_preconditioner(matrix, omega)
        _, residuals = pcg(
            matrix, b, initial_solution, preconditioner, RESIDUAL_TOLERANCE, MAX_ITERATIONS
        )
        iterations = len(residuals) - 1
        print(f"  ω={omega:g}: итерации {iterations}, невязка {residuals[-1]:.8e}")
        if residuals[-1] <= RESIDUAL_TOLERANCE:
            candidates.append((iterations, omega))
    if not candidates:
        raise RuntimeError("При подборе SSOR ни один запуск не достиг порога невязки")

    iterations, omega = min(candidates)
    print(f"Выбрано ω={omega:g}: минимум {iterations} итераций среди проверенных")
    return omega


def compare_methods(
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
    omega: float,
    exact_solution: np.ndarray | None = None,
) -> None:
    methods = (
        ("CG", None),
        ("PCG, P=D", diagonal_preconditioner),
        ("PCG, SSOR", partial(ssor_preconditioner, omega=omega)),
    )
    memory_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    print(f"Размер: {matrix.shape[0]} × {matrix.shape[1]}, ненулевых: {matrix.nnz}")
    print(f"Память CSR: {memory_bytes} байт")

    for name, prepare in methods:
        setup_times: list[float] = []
        solve_times: list[float] = []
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
            solve_time = perf_counter() - start
            if attempt > 0:
                setup_times.append(setup_time)
                solve_times.append(solve_time)

        iterations = len(residuals) - 1
        converged = "да" if residuals[-1] <= RESIDUAL_TOLERANCE else "нет"
        print(f"{name}: итерации {iterations}, умножения на A {1 + 2 * iterations}")
        print(f"  Подготовка {median(setup_times):.8f} с, решение {median(solve_times):.6f} с")
        print(f"  Конечная невязка {residuals[-1]:.8e}, порог достигнут: {converged}")
        if exact_solution is not None:
            error = np.linalg.norm(solution - exact_solution) / np.linalg.norm(exact_solution)
            print(f"  Фактическая относительная погрешность: {error:.8e}")


def main() -> None:
    omega = choose_omega()
    matrix, b, exact_solution, initial_solution = prepare_test_system()
    print(f"\nТестовая система, N={GRID_SIZE}")
    compare_methods(matrix, b, initial_solution, omega, exact_solution)

    for size in (32, 64, 128):
        matrix, b = GetSLAE(Grid(size, size))
        print(f"\nH1, N={size}")
        compare_methods(matrix, b, np.zeros_like(b), omega)


if __name__ == "__main__":
    main()
