import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from .CreateSLAE import Grid, GetSLAE


GRID_SIZE = 32
RESIDUAL_TOLERANCE = 1e-8
MAX_ITERATIONS = 20_000


def prepare_test_system() -> tuple[csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    matrix, _ = GetSLAE(Grid(GRID_SIZE, GRID_SIZE))
    size = matrix.shape[0]
    
    indices = np.arange(size)
    angles = 2 * np.pi * indices / size
    exact_solution = 1 + np.sin(angles) + 0.1 * np.cos(3 * angles)
    
    b = matrix @ exact_solution
    initial_solution = np.zeros(size)
    return matrix, b, exact_solution, initial_solution


def estimate_condition_number(matrix: csr_matrix) -> tuple[float, float, float]:
    smallest = float(eigsh(matrix, k=1, which="SA", return_eigenvectors=False)[0])
    largest = float(eigsh(matrix, k=1, which="LA", return_eigenvectors=False)[0])
    return smallest, largest, largest / smallest
