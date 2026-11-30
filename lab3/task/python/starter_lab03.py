"""Заготовка программы для лабораторной работы № 3.
Два метода решения скалярного уравнения необходимо реализовать самостоятельно.

Примеры запуска:
    python starter_lab03.py --check-data
    python starter_lab03.py --variant 1 --system-demo
    python starter_lab03.py --variant 1 --output results_01
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from models import Model, load_models
from diode_checks import check_scalar_model


@dataclass
class ScalarResult:
    root: float
    converged: bool
    reason: str
    iterations: int
    function_calls: int
    history: list[dict] = field(default_factory=list)


def bisection(f, left, right, *, xtol, maxiter=80):
    """TODO: implement bisection without calling a library root solver.

    Return ScalarResult.  Each history row contains:
      iteration, x, fx, bound
    Here x is the midpoint of the CURRENT interval and bound is its half-width.
    Handle an endpoint root, a non-bracketing interval, nonfinite values and
    the iteration limit.  Count all evaluations of f in function_calls.
    Success requires bound <= xtol (or an exactly zero computed residual).
    """
    raise NotImplementedError("Реализуйте функцию bisection по заданию.")


def newton_scalar(f, df, x0, *, bracket, m1, M2, xtol,
                  admissible, maxiter=60):
    """TODO: implement full-step scalar Newton without a library solver.

    Return ScalarResult.  Each history row contains:
      iteration, x, fx, step, b_res, b_newton, e_asymptotic
    Use np.nan when an estimate is not applicable.  b_res=abs(f(x))/m1 is
    valid when x is inside bracket.  b_newton=M2*step**2/(2*m1) additionally
    requires both endpoints of this FULL Newton step to be inside bracket.
    e_asymptotic uses three iterates and is not a guaranteed bound.
    Stop successfully when an applicable GUARANTEED bound <= xtol and the
    point is admissible.  A small step alone is not a success criterion.
    Reject nonfinite values, zero derivative and inadmissible trial points
    with a clear diagnostic.  Do not silently turn this into bisection.
    """
    raise NotImplementedError("Реализуйте функцию newton_scalar по заданию.")


@dataclass
class SystemResult:
    x: np.ndarray
    converged: bool
    reason: str
    iterations: int
    function_calls: int
    history: list[dict] = field(default_factory=list)


def newton_system(model: Model, x0, *, damping=True,
                  residual_tol=1e-10, correction_tol=1e-10,
                  maxiter=60, armijo=1e-4, alpha_min=2.0**-20):
    """Provided template: scaled Newton, optional backtracking, diagnostics.

    F and J are supplied by models.py.  x uses the model's native units.
    Convergence checks the residual AND the full scaled Newton correction.
    An arbitrarily short accepted step cannot by itself imply convergence.
    """
    x = np.asarray(x0, dtype=float).copy()
    sx, sr = model.variable_scale, model.residual_scale
    history = []
    calls = 0
    accepted = 0

    def evaluate(point):
        nonlocal calls
        calls += 1
        value = model.F(point)/sr
        if not np.all(np.isfinite(value)):
            raise FloatingPointError("Nonfinite residual")
        return value

    def finish(success, reason):
        return SystemResult(x.copy(), success, reason, accepted, calls, history)

    if not model.admissible(x):
        return finish(False, "Начальное приближение вне области допустимых значений")
    try:
        residual = evaluate(x)
    except (FloatingPointError, OverflowError, ValueError) as error:
        return finish(False, f"Ошибка начальной невязки: {error}")

    for iteration in range(maxiter+1):
        residual_norm = float(np.linalg.norm(residual, ord=np.inf))
        row = dict(iteration=iteration, x1=x[0], x2=x[1],
                   residual=residual_norm, correction=np.nan,
                   condition=np.nan, alpha=0.0, accepted_step=0.0,
                   function_calls=calls)
        history.append(row)
        try:
            # J_scaled = diag(sr)^(-1) J diag(sx).
            matrix = model.J(x)*sx[None, :]/sr[:, None]
            if not np.all(np.isfinite(matrix)):
                return finish(False, "Неконечные элементы матрицы Якоби")
            # Solve the linear system.  Do not form the inverse matrix.
            correction = np.linalg.solve(matrix, -residual)
            row["condition"] = float(np.linalg.cond(matrix))
        except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as error:
            return finish(False, f"Невозможно вычислить поправку: {error}")

        correction_norm = float(np.linalg.norm(correction, ord=np.inf))
        row["correction"] = correction_norm
        if not np.all(np.isfinite(correction)):
            return finish(False, "Неконечная поправка метода Ньютона")
        if residual_norm <= residual_tol and correction_norm <= correction_tol:
            return finish(True, "Невязка и полная поправка удовлетворяют критериям")
        if iteration == maxiter:
            return finish(False, "Достигнуто максимальное число итераций")

        alpha = 1.0
        merit = 0.5*float(residual @ residual)
        trial_residual = None
        while True:
            trial = x+alpha*sx*correction
            finite_trial = model.admissible(trial)
            if finite_trial:
                try:
                    trial_residual = evaluate(trial)
                    trial_merit = 0.5*float(trial_residual @ trial_residual)
                    finite_trial = np.isfinite(trial_merit)
                except (FloatingPointError, OverflowError, ValueError):
                    finite_trial = False

            if not damping:
                if not finite_trial:
                    row["alpha"] = 1.0
                    row["function_calls"] = calls
                    return finish(False, "Полный шаг недопустим или содержит неконечные значения")
                break
            # The exact Newton direction has directional derivative -||F_scaled||^2.
            if finite_trial and trial_merit <= (1-2*armijo*alpha)*merit:
                break
            alpha *= 0.5
            if alpha < alpha_min:
                row["function_calls"] = calls
                return finish(False, "Уменьшение коэффициента шага не обеспечило уменьшение невязки")

        row["alpha"] = alpha
        row["accepted_step"] = alpha*correction_norm
        row["function_calls"] = calls
        x, residual = trial, trial_residual
        accepted += 1

    return finish(False, "Непредусмотренное завершение")


def write_rows(filename, rows):
    """Write heterogeneous diagnostic rows using the union of their keys."""
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_data(models):
    """Check all variants using library solvers; do not print their answers."""
    counts = {}
    max_jacobian_error = 0.0
    for model in models.values():
        left, right = model.bracket
        assert left < right and model.scalar(left)*model.scalar(right) <= 0
        m1, M2 = model.derivative_bounds
        assert m1 > 0 and M2 > 0
        scalar_root = model.scalar_reference()
        assert left <= scalar_root <= right
        grid = np.linspace(left, right, 101)
        assert min(abs(model.scalar_derivative(t)) for t in grid) >= m1*(1-1e-12)
        x = model.reference()
        assert model.admissible(x)
        numerical = np.zeros((2, 2))
        for j in range(2):
            step = 1e-6*model.variable_scale[j]
            delta = np.zeros(2)
            delta[j] = step
            numerical[:, j] = (model.F(x+delta)-model.F(x-delta))/(2*step)
        exact = model.J(x)
        relative = np.linalg.norm(numerical-exact)/np.linalg.norm(exact)
        assert relative < 1e-6, (model.variant, relative)
        max_jacobian_error = max(max_jacobian_error, relative)
        assert all(np.isfinite(value) for value in model.physical(x).values())
        counts[model.family] = counts.get(model.family, 0)+1
    assert len(models) == 32 and all(value == 8 for value in counts.values())
    print("Проверка данных завершена: 32 из 32 наборов корректны.")
    for family, count in counts.items():
        print(f"  {family}: {count} из 8")
    print(f"Максимальное относительное расхождение матриц Якоби: {max_jacobian_error:.2e}")
    print("Численные решения вариантов не выводятся.")


def system_runs(model):
    return {
        "good_damped": newton_system(model, model.good_start, damping=True),
        "bad_full": newton_system(model, model.bad_start, damping=False),
        "bad_damped": newton_system(model, model.bad_start, damping=True),
    }


def system_table(model, runs, reference):
    rows = []
    for name, result in runs.items():
        last = result.history[-1] if result.history else {}
        start = model.good_start if name == "good_damped" else model.bad_start
        error = float(np.linalg.norm((result.x-reference)/model.variable_scale, ord=np.inf))
        rows.append(dict(run=name, initial_x1=start[0], initial_x2=start[1],
                         damping=(name != "bad_full"),
                         converged=result.converged, iterations=result.iterations,
                         function_calls=result.function_calls, x1=result.x[0], x2=result.x[1],
                         residual=last.get("residual", np.nan),
                         full_correction=last.get("correction", np.nan),
                         error_to_reference=error, reason=result.reason))
    return rows


def plot_localization(model, scalar_reference, output):
    import matplotlib.pyplot as plt

    left, right = model.bracket
    points = np.linspace(left, right, 400)
    values = np.array([model.scalar(point) for point in points])
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    ax.plot(points, values, color="black", label="f(x)")
    ax.axhline(0.0, color="0.65", linewidth=0.8)
    ax.plot([scalar_reference], [0.0], "o", color="black", label="Контрольное решение")
    xlabel, ylabel = {
        "actuator": ("u, безразмерное перемещение", "f(u), безразмерная величина"),
        "diode": ("V, В", "f(V), А"),
        "hydraulic": ("q, безразмерный расход", "f(q), безразмерная величина"),
        "thermal": ("T, К", "f(T), Вт"),
    }[model.family]
    ax.set(xlabel=xlabel, ylabel=ylabel, title="Локализация корня")
    ax.legend(); ax.grid(alpha=0.25)
    fig.savefig(output/"figure1_localization.png", dpi=180)
    plt.close(fig)


def make_plots(model, scalar_results, scalar_reference, runs, output):
    import matplotlib.pyplot as plt

    plot_localization(model, scalar_reference, output)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for name, result in scalar_results.items():
        iterations = [row["iteration"] for row in result.history]
        errors = [abs(row["x"]-scalar_reference)/model.scalar_scale for row in result.history]
        errors = np.asarray(errors)
        ax.semilogy(iterations, np.where(errors > 0, errors, np.nan), "o-", label={"bisection": "Метод дихотомии", "Newton": "Метод Ньютона"}[name])
    # Add guaranteed and asymptotic estimates from the student's history.
    newton = scalar_results["Newton"].history
    for key, label, style in (("b_res", "Оценка по невязке", "--"),
                              ("b_newton", "Гарантированная оценка погрешности метода Ньютона", ":"),
                              ("e_asymptotic", "Асимптотическая оценка", "-.")):
        chosen = [(row["iteration"], row.get(key, np.nan)/model.scalar_scale) for row in newton]
        chosen = [(i, value) for i, value in chosen if np.isfinite(value) and value > 0]
        if chosen:
            ax.semilogy(*zip(*chosen), style, label=label)
    ax.set(xlabel="Номер итерации", ylabel="Нормированное расхождение\nи оценки погрешности")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.savefig(output/"figure2_scalar_error.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for name, result in runs.items():
        for ax, key in zip(axes, ("residual", "correction")):
            points = [(row["iteration"], row.get(key, np.nan)) for row in result.history]
            points = [(i, value) for i, value in points if np.isfinite(value)]
            if points:
                indices, values = zip(*points)
                values = np.asarray(values)
                ax.semilogy(indices, np.where(values > 0, values, np.nan), ".-", label={"good_damped": "Основное приближение, α ≤ 1",
                    "bad_full": "Неблагоприятное приближение, α = 1",
                    "bad_damped": "Неблагоприятное приближение, α ≤ 1"}[name])
    axes[0].set_ylabel("Норма нормированной невязки")
    axes[1].set_ylabel("Норма полной нормированной поправки")
    for ax in axes:
        ax.set_xlabel("Номер итерации"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.savefig(output/"figure3_system.png", dpi=180)
    plt.close(fig)


def run_variant(model, output):
    output.mkdir(parents=True, exist_ok=True)
    if model.family == "diode":
        check_scalar_model(model)
    m1, M2 = model.derivative_bounds
    left, right = model.bracket
    scalar_results = {
        "bisection": bisection(model.scalar, left, right, xtol=model.scalar_tolerance),
        "Newton": newton_scalar(model.scalar, model.scalar_derivative, model.scalar_start,
                                 bracket=model.bracket, m1=m1, M2=M2,
                                 xtol=model.scalar_tolerance,
                                 admissible=model.scalar_admissible),
    }
    reference_scalar = model.scalar_reference()
    scalar_rows = []
    for name, result in scalar_results.items():
        last = result.history[-1] if result.history else {}
        candidates = [last.get(key, np.nan) for key in ("bound", "b_res", "b_newton")]
        candidates = [value for value in candidates if np.isfinite(value)]
        guaranteed = min(candidates) if candidates else np.nan
        scalar_rows.append(dict(method=name, root=result.root,
                                error_to_reference=abs(result.root-reference_scalar),
                                guaranteed_bound=guaranteed,
                                iterations=result.iterations, function_calls=result.function_calls,
                                converged=result.converged, reason=result.reason))
        write_rows(output/f"history_{name}.csv", result.history)
    write_rows(output/"table1_scalar.csv", scalar_rows)

    runs = system_runs(model)
    reference_system = model.reference()
    write_rows(output/"table2_system.csv", system_table(model, runs, reference_system))
    for name, result in runs.items():
        write_rows(output/f"history_{name}.csv", result.history)
    make_plots(model, scalar_results, reference_scalar, runs, output)
    print(f"Вариант {model.variant}: две таблицы и три рисунка сохранены в {output}.")
    for name, result in runs.items():
        print(name, "критерии остановки выполнены" if result.converged else "критерии остановки не выполнены", result.reason)
    print("Физические величины при основном начальном приближении:")
    for name, value in model.physical(runs["good_damped"].x).items():
        print(f"  {name}: {value:.10g}")


def main():
    parser = argparse.ArgumentParser(description="Лабораторная работа 3: нелинейные уравнения")
    parser.add_argument("--check-data", action="store_true", help="Проверить все 32 набора библиотечными методами")
    parser.add_argument("--variant", type=int, choices=range(1, 33), default=1)
    parser.add_argument("--system-demo", action="store_true", help="Запустить только предоставленный шаблон системы")
    parser.add_argument("--output", type=Path, default=Path("results_lab03"))
    args = parser.parse_args()
    models = load_models()
    if args.check_data:
        check_data(models)
        return
    model = models[args.variant]
    if args.system_demo:
        for name, result in system_runs(model).items():
            print(name, result.converged, result.iterations, result.reason)
        return
    try:
        run_variant(model, args.output)
    except NotImplementedError as error:
        print(error)
        print("Формат результата и диагностических записей указан в строках документации функций.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
