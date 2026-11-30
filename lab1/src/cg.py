import numpy as np
from scipy.sparse import csr_matrix


def cg(
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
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
    if relative_residuals[-1] <= tolerance:
        return solution, relative_residuals

    direction = residual.copy()
    residual_squared = residual @ residual
    for iteration in range(1, max_iterations + 1):
        matrix_direction = matrix @ direction
        curvature = direction @ matrix_direction
        if not np.isfinite(curvature) or curvature <= 0:
            raise np.linalg.LinAlgError(f"Итерация {iteration}: p^T A p = {curvature}")

        step = residual_squared / curvature
        solution += step * direction
        residual -= step * matrix_direction

        true_residual = b - matrix @ solution
        relative_residuals.append(float(np.linalg.norm(true_residual) / b_norm))
        if relative_residuals[-1] <= tolerance or iteration == max_iterations:
            break

        next_residual_squared = residual @ residual
        direction = residual + (next_residual_squared / residual_squared) * direction
        residual_squared = next_residual_squared

    return solution, relative_residuals
