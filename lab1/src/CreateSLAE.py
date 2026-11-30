from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


def a(x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
    return 1.0 + 0.35 * np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)


def c(x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
    return np.zeros(np.broadcast(x, y).shape)


def f(x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
    return 30.0 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2.0 * 0.12**2))


def g(x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
    return np.zeros(np.broadcast(x, y).shape)


@dataclass(frozen=True)
class Grid:
    nx: int
    ny: int

    @property
    def hx(self) -> float:
        return 1.0 / (self.nx - 1)

    @property
    def hy(self) -> float:
        return 1.0 / (self.ny - 1)

    @property
    def size(self) -> int:
        return (self.nx - 2) * (self.ny - 2)

    def index(self, i: int, j: int) -> int:
        if not (1 <= i < self.nx - 1 and 1 <= j < self.ny - 1):
            raise ValueError("Incorrect inds")
        return (i - 1) + (j - 1) * (self.nx - 2)


def GetSLAE(grid: Grid) -> tuple[csr_matrix, np.ndarray]:
    x_nodes = np.linspace(0.0, 1.0, grid.nx)
    y_nodes = np.linspace(0.0, 1.0, grid.ny)
    x, y = np.meshgrid(x_nodes, y_nodes)
    a_values = a(x, y)
    x_weights = (a_values[:, :-1] + a_values[:, 1:]) / 2.0 / grid.hx**2
    y_weights = (a_values[:-1, :] + a_values[1:, :]) / 2.0 / grid.hy**2

    rows: list[int] = []
    columns: list[int] = []
    coefficients: list[float | np.ndarray] = []
    b = np.zeros(grid.size)
    for j in range(1, grid.ny - 1):
        for i in range(1, grid.nx - 1):
            row = grid.index(i, j)
            neighbors = (
                (i - 1, j, x_weights[j, i - 1]),
                (i + 1, j, x_weights[j, i]),
                (i, j - 1, y_weights[j - 1, i]),
                (i, j + 1, y_weights[j, i]),
            )

            rows.append(row)
            columns.append(row)
            diagonal = sum(weight for _, _, weight in neighbors) + c(x_nodes[i], y_nodes[j])
            coefficients.append(diagonal)
            b[row] = f(x_nodes[i], y_nodes[j])

            for neighbor_i, neighbor_j, weight in neighbors:
                if 0 < neighbor_i < grid.nx - 1 and 0 < neighbor_j < grid.ny - 1:
                    rows.append(row)
                    columns.append(grid.index(neighbor_i, neighbor_j))
                    coefficients.append(-weight)
                else:
                    b[row] += weight * g(x_nodes[neighbor_i], y_nodes[neighbor_j])

    shape = (grid.size, grid.size)
    matrix = coo_matrix((coefficients, (rows, columns)), shape=shape).tocsr()
    return matrix, b
