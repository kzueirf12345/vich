import numpy as np

from task.models import design_matrix


def linear_system(x, y, sigma, theta, variant, weighted):
    matrix = design_matrix(x, theta, variant)
    if weighted:
        return matrix / sigma[:, None], y / sigma
    return matrix, y


def solve_linear(x, y, sigma, theta, variant, weighted):
    matrix, target = linear_system(x, y, sigma, theta, variant, weighted)
    beta, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    if rank != matrix.shape[1]:
        raise ValueError(f"Неполный ранг {rank} при Es = {theta:g}")
    return beta
