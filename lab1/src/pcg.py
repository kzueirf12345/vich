from collections.abc import Callable

import numpy as np
from scipy.sparse import csr_matrix


def pcg(
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
    apply_preconditioner: Callable[[np.ndarray], np.ndarray],
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, list[float]]:
    if max_iterations < 0:
        raise ValueError("Лимит итераций не может быть отрицательным")

    b_norm = np.linalg.norm(b)
    if b_norm == 0:
        raise ValueError("Правая часть должна быть ненулевой")

    solution = initial_solution.astype(float, copy=True)
    residual = b - matrix @ solution
    relative_residuals = [float(np.linalg.norm(residual) / b_norm)]
    if relative_residuals[-1] <= tolerance or max_iterations == 0:
        return solution, relative_residuals

    preconditioned_residual = apply_preconditioner(residual)
    residual_product = residual @ preconditioned_residual
    direction = preconditioned_residual.copy()

    for iteration in range(1, max_iterations + 1):
        if not np.isfinite(residual_product) or residual_product <= 0:
            raise np.linalg.LinAlgError(f"Итерация {iteration}: r^T z = {residual_product}")

        matrix_direction = matrix @ direction
        curvature = direction @ matrix_direction
        if not np.isfinite(curvature) or curvature <= 0:
            raise np.linalg.LinAlgError(f"Итерация {iteration}: p^T A p = {curvature}")

        step = residual_product / curvature
        solution += step * direction
        residual -= step * matrix_direction

        true_residual = b - matrix @ solution
        relative_residuals.append(float(np.linalg.norm(true_residual) / b_norm))
        if relative_residuals[-1] <= tolerance or iteration == max_iterations:
            break

        preconditioned_residual = apply_preconditioner(residual)
        next_residual_product = residual @ preconditioned_residual
        direction = preconditioned_residual + (next_residual_product / residual_product) * direction
        residual_product = next_residual_product

    return solution, relative_residuals
