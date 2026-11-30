import matplotlib.pyplot as plt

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
