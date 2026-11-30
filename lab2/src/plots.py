import matplotlib.pyplot as plt
import numpy as np

from task.models import model_values
from .data import LAB, VARIANT


def measurements(energy, signal, sigma):
    fig, ax = plt.subplots(layout="constrained")
    ax.errorbar(energy, signal, yerr=2 * sigma, fmt=".", color="0.5",
                capsize=2, label=r"Измерения $\pm 2\sigma_i$")
    ax.set(xlabel=VARIANT.x_label, ylabel=VARIANT.y_label)
    return fig, ax


def save(fig, filename):
    folder = LAB.parent / "lab2_report"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / filename, metadata={"CreationDate": None})
    plt.close(fig)


def profiles(results):
    fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
    labels = [r"$\Phi$, каналы$^2$", r"$\Phi_w$, безразм."]
    for ax, (name, result), label in zip(axes, results.items(), labels):
        grid, values, index, _ = result
        ax.semilogy(grid, values, label=name + " МНК")
        ax.plot(grid[index], values[index], "o", label="Минимум")
        ax.set_ylabel(label)
        ax.legend()
    axes[-1].set_xlabel(r"Энергия насыщения $E_s$, МэВ")
    save(fig, "profiles.pdf")


def calibration(energy, signal, sigma, results):
    fig, ax = measurements(energy, signal, sigma)
    curve_energy = np.linspace(energy.min(), energy.max(), 400)
    for (name, (grid, _, index, beta)), style in zip(results.items(), ["-", "--"]):
        curve = model_values(curve_energy, grid[index], beta, VARIANT)
        ax.plot(curve_energy, curve, style, label=name + " МНК")
    ax.legend()
    save(fig, "calibration.pdf")


def residuals(energy, z):
    fig, ax = plt.subplots(layout="constrained")
    ax.axhline(0, color="0.5")
    ax.plot(energy, z, "o", markersize=4, label="Взвешенный МНК")
    ax.set(xlabel=VARIANT.x_label, ylabel=r"$z_i = r_i/\sigma_i$, безразм.")
    ax.legend()
    save(fig, "residuals.pdf")
