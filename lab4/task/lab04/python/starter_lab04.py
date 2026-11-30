"""Шаблон лабораторной работы 4.

Заполните только step_euler и step_rk4, затем объясните полученные результаты.
Проверка данных: python starter_lab04.py --check-data
Работа с вариантом: python starter_lab04.py --variant 1
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import (adaptive_run, build_model, check_data, physical_diagnostic,
                    scaled_error, stiff_test)


def step_euler(fun, t, y, h):
    """Один шаг явного метода Эйлера. y — одномерный NumPy-массив.

    TODO: вернуть новое приближение по формуле раздела 2.
    Не изменять входной массив y на месте.
    """
    raise NotImplementedError("Реализуйте step_euler по расчётной формуле")


def step_rk4(fun, t, y, h):
    """Один шаг классического метода Рунге—Кутты четвёртого порядка.

    TODO: вычислить четыре векторные стадии и новое приближение.
    Времена стадий: t, t+h/2, t+h/2, t+h. Не изменять y на месте.
    """
    raise NotImplementedError("Реализуйте step_rk4 по четырём стадиям")


def integrate_fixed(step, fun, y0, final_time, n_steps):
    """Готовый цикл: n_steps — число шагов, узлов на единицу больше."""
    grid = np.linspace(0.0, final_time, n_steps + 1)
    h = final_time / n_steps
    values = np.empty((len(y0), n_steps + 1), dtype=float)
    values[:, 0] = y0
    for n in range(n_steps):
        new = np.asarray(step(fun, grid[n], values[:, n].copy(), h), dtype=float)
        if new.shape != np.shape(y0):
            raise ValueError("Шаг должен возвращать одномерный вектор размера y0")
        if not np.all(np.isfinite(new)):
            raise FloatingPointError(f"Нечисловые значения на шаге {n + 1}")
        values[:, n + 1] = new
    return grid, values


def check_one_step():
    fun = lambda t, y: -y
    y = np.array([1.0])
    for step, answer in ((step_euler, .9), (step_rk4, .9048375)):
        actual = np.asarray(step(fun, 0., y.copy(), .1))
        if actual.shape != y.shape or np.max(abs(actual - answer)) > 1e-14:
            raise AssertionError(f"Не пройдена проверка одного шага: {step.__name__}")
    # Этот пример отдельно проверяет времена промежуточных стадий.
    fun = lambda t, y: np.full_like(y, t)
    for step, answer in ((step_euler, 1.1), (step_rk4, 1.105)):
        actual = np.asarray(step(fun, 1., y.copy(), .1))
        if actual.shape != y.shape or np.max(abs(actual - answer)) > 1e-14:
            raise AssertionError(f"Неверные времена стадий: {step.__name__}")


def convergence_study(model, linear_test=False):
    fun = model.linear_fun if linear_test else model.fun
    reference = model.linear_reference if linear_test else model.reference
    grid = np.linspace(0, model.final_time, model.base_steps + 1)
    exact = reference(grid)
    records, curves = [], {}
    for name, step, order in (("Euler", step_euler, 1), ("RK4", step_rk4, 4)):
        sampled = []
        for level in range(3):
            n_steps = model.base_steps * 2**level
            _, values = integrate_fixed(step, fun, model.y0, model.final_time, n_steps)
            common_values = values[:, ::2**level]
            sampled.append(common_values)
            records.append({"method": name, "level": level, "n_steps": n_steps,
                            "h": model.final_time / n_steps,
                            "error": scaled_error(common_values, exact, model.scales),
                            "runge_estimate": np.nan, "p_observed": np.nan})
        d1 = scaled_error(sampled[0], sampled[1], model.scales)
        d2 = scaled_error(sampled[1], sampled[2], model.scales)
        p_observed = np.log2(d1 / d2) if d1 > 0 and d2 > 0 else np.nan
        records[-2]["runge_estimate"] = d1 / (2**order - 1)
        records[-1]["runge_estimate"] = d2 / (2**order - 1)
        for row in records[-3:]:
            row["p_observed"] = p_observed
        curves[name] = sampled[-1]
        print(f"{name}: p={p_observed:.4f}, E_fine={records[-1]['error']:.3e}, "
              f"Runge_fine={records[-1]['runge_estimate']:.3e}")
    return grid, exact, curves, records


def write_rows(path, records):
    if not records:
        return
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_figures(output, model, grid, exact, curves, records, adaptive, stiff):
    colors = {"Euler": "#555555", "RK4": "#126782"}
    method_labels = {"Euler": "Явный метод Эйлера",
                     "RK4": "Метод Рунге—Кутты четвёртого порядка"}
    count = len(model.y0)
    fig, axes = plt.subplots(count + 1, 1, figsize=(8, 2.4 * (count + 1)), sharex=True)
    for component in range(count):
        axes[component].plot(grid, exact[component], "k-", label="Контрольное решение", linewidth=1.5)
        for name, values in curves.items():
            axes[component].plot(grid, values[component], "--", color=colors[name], label=method_labels[name])
        axes[component].set_ylabel(model.labels[component])
        axes[component].grid(alpha=.3)
    quantity, label, _ = physical_diagnostic(model, exact)
    axes[-1].plot(grid, quantity, "k-", label="Контрольное решение")
    for name, values in curves.items():
        quantity, _, _ = physical_diagnostic(model, values)
        axes[-1].plot(grid, quantity, "--", color=colors[name], label=method_labels[name])
    axes[-1].set_ylabel(label)
    axes[-1].set_xlabel("t, с")
    axes[-1].grid(alpha=.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output / "01_trajectory_and_physics.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in colors:
        rows = [r for r in records if r["method"] == name]
        ax.loglog([r["h"] for r in rows], [r["error"] for r in rows],
                  "o-", color=colors[name], label=f"{method_labels[name]}: расхождение")
        ax.loglog([r["h"] for r in rows[1:]], [r["runge_estimate"] for r in rows[1:]],
                  "x--", color=colors[name], label=f"{method_labels[name]}: оценка по правилу Рунге")
    ax.set(xlabel="h, с", ylabel="Нормированное расхождение\nи оценка погрешности")
    ax.grid(which="both", alpha=.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "02_convergence.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for rtol, sol in adaptive:
        point_errors = np.max(abs(sol.sol(grid) - exact) / model.scales[:, None], axis=0)
        axes[0].semilogy(grid, np.where(point_errors > 0, point_errors, np.nan), label=f"rtol={rtol:g}")
        axes[1].step(sol.t[:-1], np.diff(sol.t), where="post", label=f"rtol={rtol:g}")
    axes[0].set_ylabel("Нормированное расхождение")
    axes[1].set(xlabel="t, с", ylabel="Шаг интегрирования h, с")
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "03_adaptive_steps.png", dpi=160)
    plt.close(fig)

    test_grid, test_exact, results = stiff
    fig, axes = plt.subplots(2, 1, figsize=(8, 7))
    fast = test_grid <= .2
    axes[0].plot(test_grid[fast], test_exact[1, fast], "k-", label="Аналитическое решение z(t)")
    for method, result in results.items():
        sol = result["solution"]
        axes[0].plot(test_grid[fast], sol.sol(test_grid[fast])[1], "--", label={"RK45": "Метод RK45", "Radau": "Метод Радау"}[method])
        axes[1].semilogy(sol.t[:-1], np.diff(sol.t), label={"RK45": "Метод RK45", "Radau": "Метод Радау"}[method])
    axes[0].set(xlabel="t", ylabel="z(t) в начале переходного процесса")
    axes[1].set(xlabel="t", ylabel="Шаг интегрирования h")
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "04_stiffness.png", dpi=160)
    plt.close(fig)


def run_variant(number, output):
    check_one_step()
    model = build_model(number)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Вариант {number}, модель {model.family}, N0={model.base_steps}, "
          f"T={model.final_time:.8g} с")
    if model.linear_fun is not None:
        print("Линейный проверочный маятник:")
        _, _, _, linear_records = convergence_study(model, linear_test=True)
        write_rows(output / "linear_pendulum_check.csv", linear_records)
        print(f"Расхождение двух контрольных решений нелинейной системы: {model.reference_gap:.3e}")
    print("Назначенная физическая модель:")
    grid, exact, curves, records = convergence_study(model)
    write_rows(output / "convergence.csv", records)
    columns = [grid]
    headers = ["time_s"]
    for name, values in (("reference", exact), *curves.items()):
        for component in range(len(model.y0)):
            columns.append(values[component])
            headers.append(f"{name}_{component}")
    np.savetxt(output / "trajectory.csv", np.column_stack(columns), delimiter=",",
               header=",".join(headers), comments="")
    adaptive, adaptive_records = [], []
    for rtol in (1e-5, 1e-7):
        sol = adaptive_run(model, rtol)
        error = scaled_error(sol.sol(grid), exact, model.scales)
        adaptive.append((rtol, sol))
        adaptive_records.append({"method": "RK45", "rtol": rtol,
                                 "n_steps": len(sol.t) - 1, "nfev": sol.nfev,
                                 "njev": sol.njev, "nlu": sol.nlu, "error": error})
        print(f"RK45 rtol={rtol:g}: error={error:.3e}, "
              f"steps={len(sol.t)-1}, nfev={sol.nfev}")
    write_rows(output / "adaptive.csv", adaptive_records)
    physics = []
    for name, values in (("reference", exact), *curves.items()):
        _, label, violation = physical_diagnostic(model, values)
        physics.append({"method": name, "diagnostic": label, "violation": violation})
    write_rows(output / "physics.csv", physics)
    if model.event is not None:
        sol = adaptive_run(model, with_event=True)
        actual = sol.t_events[0][0]
        event_error = abs(actual / model.event_time - 1)
        write_rows(output / "impact.csv", [{"exact_time_s": model.event_time,
                    "numerical_time_s": actual, "relative_error": event_error}])
        print(f"Время удара: {actual:.10g} с, относительная погрешность {event_error:.3e}")
    stiff = stiff_test()
    stiff_rows = []
    for method, result in stiff[2].items():
        row = {key: value for key, value in result.items() if key != "solution"}
        row = {"method": method, **row}
        stiff_rows.append(row)
    write_rows(output / "stiffness.csv", stiff_rows)
    save_figures(output, model, grid, exact, curves, records, adaptive, stiff)
    print(f"Таблицы и четыре рисунка сохранены в {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true",
                        help="проверить все 32 набора без вызова собственных методов")
    parser.add_argument("--variant", type=int, choices=range(1, 33))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.check_data:
        check_data()
    elif args.variant is not None:
        output = args.output or Path("results") / f"variant_{args.variant:02d}"
        try:
            run_variant(args.variant, output)
        except NotImplementedError as error:
            parser.exit(2, f"{error}. Затем повторите запуск с --variant.\n")
    else:
        parser.error("Укажите --check-data или --variant N")


if __name__ == "__main__":
    main()
