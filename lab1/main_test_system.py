import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from src.test_system import (
    GRID_SIZE,
    MAX_ITERATIONS,
    RESIDUAL_TOLERANCE,
    prepare_test_system,
)


def estimate_condition_number(matrix: csr_matrix) -> tuple[float, float, float]:
    smallest = float(eigsh(matrix, k=1, which="SA", return_eigenvectors=False)[0])
    largest = float(eigsh(matrix, k=1, which="LA", return_eigenvectors=False)[0])
    return smallest, largest, largest / smallest


def main() -> None:
    matrix, b, exact_solution, initial_solution = prepare_test_system()
    
    smallest, largest, condition_number = estimate_condition_number(matrix)
    b_norm = np.linalg.norm(b)
    exact_residual = np.linalg.norm(b - matrix @ exact_solution) / b_norm

    print(f"Сетка H1: {GRID_SIZE} × {GRID_SIZE}")
    print(f"Размер матрицы: {matrix.shape[0]} × {matrix.shape[1]}")
    print(f"Норма тестовой правой части: {b_norm:.6f}")
    print(f"Относительная невязка точного решения: {exact_residual:.6e}")
    print(f"Норма начального приближения: {np.linalg.norm(initial_solution):.0f}")
    print(f"Порог относительной невязки: {RESIDUAL_TOLERANCE:.0e}")
    print(f"Лимит итераций: {MAX_ITERATIONS}")
    print(f"Минимальное собственное значение: {smallest:.6f}")
    print(f"Максимальное собственное значение: {largest:.6f}")
    print(f"Оценка числа обусловленности: {condition_number:.6f}")


if __name__ == "__main__":
    main()
